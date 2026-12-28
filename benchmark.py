import json
import time
from bpe import BPE


def run():
    train = [f"the {actor} {verb} the {obj}.\n".encode()
             for actor in ["engineer", "researcher", "student", "builder"]
             for verb in ["tests", "writes", "reads", "checks"]
             for obj in ["model", "code", "system", "data"]]
    held_out = [f"the {actor} {verb} the {obj} today.\n".encode()
                for actor in ["engineer", "researcher"]
                for verb in ["tests", "writes"]
                for obj in ["model", "code"]] + [
                    "Türkçe: güzel bir gün. 🌍\n".encode(),
                    b"unseen tokens: websocket, profiling, bytecode\n"]
    assert not set(train) & set(held_out)
    output = []
    for size in [256, 288, 320, 384, 512]:
        t0 = time.perf_counter()
        model = BPE.train(train, size)
        train_ms = round((time.perf_counter() - t0) * 1000, 2)
        tokens = [model.encode(row) for row in held_out]
        assert all(model.decode(ids) == row for ids, row in zip(tokens, held_out))
        raw = sum(map(len, held_out))
        n = sum(map(len, tokens))
        output.append({"requested_vocab": size, "actual_vocab": len(model.vocab),
                       "held_out_bytes": raw, "held_out_tokens": n,
                       "bytes_per_token": round(raw / n, 3), "training_ms": train_ms,
                       "exact_roundtrip": True})
    return output


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
