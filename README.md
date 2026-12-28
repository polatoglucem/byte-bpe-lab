# byte-bpe-lab

A byte-pair tokenizer from scratch in Python. No dependencies, no pretrained
vocabulary. The model learns frequent adjacent byte pairs and saves their
ordered merges as JSON. Every input is losslessly recoverable, including
non-English text and arbitrary binary data.

## Try it

```sh
python -m unittest -v
python benchmark.py
printf 'hello world\nhello again\n' > sample.txt
python bpe.py train sample.txt model.json --vocab-size 300
python bpe.py encode model.json sample.txt tokens.json
python bpe.py decode model.json tokens.json recovered.txt
cmp sample.txt recovered.txt
```

As a library:

```python
from bpe import BPE
model = BPE.train([b"hello world " * 10], vocab_size=300)
ids = model.encode("hello Dünya".encode())
assert model.decode(ids).decode() == "hello Dünya"
```

## Experiment

A synthetic corpus of 64 distinct training lines and ten held-out lines, including
unseen words, Turkish text and an emoji. On 374 held-out bytes:

| Vocabulary | Held-out tokens | Bytes/token |
|---|---:|---:|
| 256 | 374 | 1.00 |
| 288 | 209 | 1.79 |
| 320 | 161 | 2.32 |
| 338 | 153 | 2.44 |

59% fewer tokens than a raw byte baseline on this toy task; exact roundtrip in
every case. These are token counts, not compressed file sizes. JSON token
IDs and the model itself take space; the example is designed to explain
tokenization rather than replace general-purpose compression.

Training counts pairs within each input sample, chooses frequency ties
lexicographically, and applies non-overlapping merges left to right.
Encoding applies learned merge ranks in ascending order. A vocabulary may
stop growing before the requested size when no pair meets the minimum count.

The simple repeated scans are intended for small datasets. Production tokenizers
need faster pair updates, input segmentation, bounded model loading and more
diverse evaluation data. Only load models from trusted sources.
