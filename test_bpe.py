import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from bpe import BPE, replace_pair


class TestBPE(unittest.TestCase):
    def test_overlapping_pairs(self):
        self.assertEqual(replace_pair([97] * 5, (97, 97), 256), [256, 256, 97])

    def test_tie_break_is_deterministic(self):
        self.assertEqual(BPE.train([b"bc", b"ab"], 257, 1).merges, [(97, 98)])
        self.assertEqual(BPE.train([b"ab", b"bc"], 257, 1).merges, [(97, 98)])

    def test_rank_order(self):
        model = BPE([(97, 98), (98, 99), (256, 99)])
        self.assertEqual(model.encode(b"abc"), [258])
        self.assertEqual(model.decode([258]), b"abc")

    def test_roundtrip_unseen_and_binary(self):
        model = BPE.train([b"hello world " * 20, "İstanbul".encode() * 10], 300)
        rng = random.Random(17)
        for data in [b"", b"hello world", "çağrı 世界 😀".encode(),
                     bytes(range(256)), bytes(rng.randrange(256) for _ in range(1000))]:
            self.assertEqual(model.decode(model.encode(data)), data)

    def test_training_respects_sample_boundaries(self):
        self.assertEqual(BPE.train([b"a", b"b"] * 3).merges, [])

    def test_compression_on_unseen_text(self):
        model = BPE.train([b"hello world " * 10], 300)
        sample = b"hello world again"
        self.assertLess(len(model.encode(sample)), len(sample))
        self.assertEqual(model.decode(model.encode(sample)), sample)

    def test_limits(self):
        self.assertEqual(len(BPE.train([b"abc"], 256).vocab), 256)
        self.assertEqual(len(BPE.train([b"abc"], 300).vocab), 256)
        with self.assertRaises(ValueError):
            BPE.train([b"abc"], 255)
        with self.assertRaises(ValueError):
            BPE.train([b"abc"], min_count=0)

    def test_invalid_ids_and_merges(self):
        for merges in [[(999, 1)], [(1, 2), (1, 2)], [(True, 1)]]:
            with self.assertRaises(ValueError):
                BPE(merges)
        for ids in [[-1], [999], [True], [1.1]]:
            with self.assertRaises(ValueError):
                BPE().decode(ids)

    def test_randomized_rank_equivalence(self):
        rng = random.Random(101)
        for _ in range(12):
            rows = [bytes(rng.randrange(97, 101) for _ in range(20)) for _ in range(8)]
            model = BPE.train(rows, 280)
            for _ in range(20):
                row = bytes(rng.randrange(97, 101) for _ in range(35))
                expected = list(row)
                for idx, pair in enumerate(model.merges, 256):
                    expected = replace_pair(expected, pair, idx)
                self.assertEqual(model.encode(row), expected)
                self.assertEqual(model.decode(expected), row)

    def test_bytes_only(self):
        with self.assertRaises(TypeError):
            BPE.train(["not bytes"])
        with self.assertRaises(TypeError):
            BPE().encode([1, 2])

    def test_model_disk_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.json"
            model = BPE.train([b"neural networks " * 10], 300)
            model.save(path)
            loaded = BPE.load(path)
            self.assertEqual(loaded.merges, model.merges)
            self.assertEqual(loaded.encode(b"neural networks"), model.encode(b"neural networks"))
            path.write_text(json.dumps({"format": "byte-bpe-v1", "merges": [[-1, 2]]}))
            with self.assertRaises(ValueError):
                BPE.load(path)

    def test_cli(self):
        script = Path(__file__).with_name("bpe.py")
        with tempfile.TemporaryDirectory() as d:
            src, mod, enc, dec = [str(Path(d) / s) for s in ["source", "model", "tokens", "decoded"]]
            Path(src).write_bytes(b"test bytes " * 100 + bytes(range(256)))
            for args in [("train", src, mod), ("encode", mod, src, enc),
                         ("decode", mod, enc, dec)]:
                subprocess.run([sys.executable, str(script), *args], check=True, capture_output=True)
            self.assertEqual(Path(src).read_bytes(), Path(dec).read_bytes())


if __name__ == "__main__":
    unittest.main()
