"""A small, lossless byte-pair tokenizer with a portable JSON model."""
import argparse
from collections import Counter
from pathlib import Path
import json


def replace_pair(ids, pair, merged):
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(merged)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


class BPE:
    def __init__(self, merges=()):
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.ranks = {}
        for left, right in merges:
            pair = (left, right)
            if any(type(t) is not int or t not in self.vocab for t in pair):
                raise ValueError("merge references an unknown token")
            if pair in self.ranks:
                raise ValueError("duplicate merge")
            idx = len(self.vocab)
            self.ranks[pair] = idx
            self.vocab[idx] = self.vocab[left] + self.vocab[right]
            self.merges.append(pair)

    @classmethod
    def train(cls, samples, vocab_size=512, min_count=2):
        if type(vocab_size) is not int or not 256 <= vocab_size <= 65536:
            raise ValueError("vocab_size must be between 256 and 65536")
        if type(min_count) is not int or min_count < 1:
            raise ValueError("min_count must be a positive integer")
        rows = []
        for sample in samples:
            if not isinstance(sample, bytes):
                raise TypeError("training samples must be bytes")
            rows.append(list(sample))
        merges = []
        for idx in range(256, vocab_size):
            counts = Counter(pair for row in rows for pair in zip(row, row[1:]))
            if not counts:
                break
            pair, count = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if count < min_count:
                break
            merges.append(pair)
            rows = [replace_pair(row, pair, idx) for row in rows]
        return cls(merges)

    def encode(self, data):
        if not isinstance(data, bytes):
            raise TypeError("encode expects bytes")
        ids = list(data)
        while len(ids) > 1:
            candidates = [(self.ranks[pair], pair)
                          for pair in zip(ids, ids[1:])
                          if pair in self.ranks]
            if not candidates:
                break
            idx, pair = min(candidates)
            ids = replace_pair(ids, pair, idx)
        return ids

    def decode(self, ids):
        try:
            ids = list(ids)
            if any(type(i) is not int for i in ids):
                raise ValueError("token IDs must be integers")
            return b"".join(self.vocab[i] for i in ids)
        except KeyError as exc:
            raise ValueError(f"unknown token ID: {exc.args[0]}") from None

    def save(self, path):
        Path(path).write_text(
            json.dumps({"format": "byte-bpe-v1", "merges": self.merges},
                       separators=(",", ":")) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != "byte-bpe-v1":
            raise ValueError("unsupported model format")
        merges = data.get("merges")
        if not isinstance(merges, list) or not all(
            isinstance(m, list) and len(m) == 2 for m in merges
        ):
            raise ValueError("invalid merges")
        return cls(merges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    train = subs.add_parser("train")
    train.add_argument("input", type=Path)
    train.add_argument("model", type=Path)
    train.add_argument("--vocab-size", type=int, default=512)
    enc = subs.add_parser("encode")
    enc.add_argument("model", type=Path)
    enc.add_argument("input", type=Path)
    enc.add_argument("output", type=Path)
    dec = subs.add_parser("decode")
    dec.add_argument("model", type=Path)
    dec.add_argument("input", type=Path)
    dec.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        model = BPE.train(args.input.read_bytes().splitlines(keepends=True),
                          args.vocab_size)
        model.save(args.model)
        print(f"{len(model.vocab)} tokens")
    elif args.command == "encode":
        ids = BPE.load(args.model).encode(args.input.read_bytes())
        args.output.write_text(json.dumps(ids) + "\n", encoding="utf-8")
    else:
        ids = json.loads(args.input.read_text(encoding="utf-8"))
        args.output.write_bytes(BPE.load(args.model).decode(ids))


if __name__ == "__main__":
    main()
