# Gibber Ma

A small language model that reads and writes an invented alien alphabet, built
from scratch in this folder.  English text is transliterated into the custom
glyph set from `Language/`, so the model's vocabulary *is* the alien script.
The web UI renders generated glyphs with the real `AlienAlphabet.woff2` font.

It is a clean rebuild of the ideas in `D:\LocalAI\Kmoon AI`, with every failure
found there fixed and guarded by tests and hashes.

## Pipeline

```
corpus.py ──► train_tokenizer.py ──► artifacts/tokenizer.json
                    │
Language/*.otf ──► alien.py (codec) ─┘
                    │
      prepare_data.py ──► data/*.bin + data/manifest.json
                    │
            train.py ──► runs/pretrain/best.pt
                    │
              sft.py ──► runs/sft/sft_best.pt
                    │
        chat.py / serve.py / evaluate.py
```

| File | Role |
| --- | --- |
| `alien.py` | Canonical glyph map, English→PUA codec, codec hash |
| `text_tokenizer.py` | BPE over raw glyph stream, specials, hash metadata |
| `corpus.py` | Streaming dataset readers, mixed document shuffle, SFT loaders |
| `train_tokenizer.py` | Trains the one canonical tokenizer |
| `prepare_data.py` | uint16 shards + manifest with SHA-256 per shard |
| `data.py` | Memmap loader, val windows, manifest/hash validation |
| `model.py` | GPT: RMSNorm, RoPE, SwiGLU, GQA, SDPA, KV cache |
| `train.py` | Pretraining: fp16/bf16 autocast, grad accum, cosine, resume |
| `conversation.py` | Shared chat template for SFT and inference |
| `sft.py` | Instruction tuning with response-only loss |
| `chat.py` | Terminal chat, English transliteration or raw glyphs |
| `serve.py` | Local web chat, streaming glyphs in the alien font |
| `evaluate.py` | Validation loss/perplexity + samples |
| `check_assets.py` | Verifies font, codec, tokenizer, data all agree |
| `benchmark.py` | Measures dtype/step throughput to pick batch size |
| `selftest.py` | Fast invariant tests (codec, tokenizer, cache, template) |

## Why this avoids the old bugs

| Kmoon failure | Fix here |
| --- | --- |
| Token stream shuffled during shard merge | Only documents are shuffled; tokens are **never** shuffled |
| Tokenizer swapped between stages (4096 vs 8192) | One tokenizer file; SHA-256 recorded in data and checkpoints |
| No vocab validation | Manifest, data loader, trainers and chat all check vocab + hash |
| Config not saved | `config.json` written before step 1 and embedded in checkpoints |
| No checkpoint hygiene | Atomic writes, separate `best.pt` / `last.pt`, resume state |
| No KV cache | Real cache validated against full-pass logits |
| Whitespace tokenizer dropped spaces | BPE runs on the raw glyph stream; roundtrip is enforced |

## Quick start (ROCm environment)

All commands use the same interpreter:

```powershell
$py = "D:\LocalAI\Generator\ComfyUI_TheRock\venv\Scripts\python.exe"
$env:HSA_OVERRIDE_GFX_VERSION = "10.3.0"
```

1. Build the tokenizer (already done; re-run only if the corpus changes):

```powershell
& $py train_tokenizer.py --docs 40000 --vocab-size 4096
```

2. Build the shards (~220M tokens from TinyStories/SimpleStories/wikitext103):

```powershell
& $py prepare_data.py --out data
```

3. Pretrain:

```powershell
& $py train.py --preset medium --batch-size 4 --grad-accum 5 --max-tokens 220000000
```

4. Instruction-tune:

```powershell
& $py sft.py --ckpt runs/pretrain/best.pt --out runs/sft
```

5. Chat:

```powershell
& $py serve.py --ckpt runs/sft/sft_best.pt          # browser UI with the font
& $py chat.py  --ckpt runs/sft/sft_best.pt          # terminal, English output
& $py chat.py  --ckpt runs/sft/sft_best.pt --alien  # terminal, raw glyphs
```

6. Check everything:

```powershell
& $py check_assets.py
& $py evaluate.py --ckpt runs/pretrain/best.pt
& $py selftest.py
```

## Model

Preset `medium`: 12 layers, 8 heads / 2 KV heads (GQA), 512 embedding,
block 1024, vocab 4096 — about **35.9M** parameters, embeddings tied.
Architecture: pre-RMSNorm, RoPE, SwiGLU MLP, causal SDPA, real incremental
KV cache, no biases.

## Hardware notes (AMD RX 6650 XT, 8 GiB)

Measured with this ROCm build:

| dtype | matmul | medium model |
| --- | --- | --- |
| fp32 | 8.5 TFLOPS | 12k tok/s |
| fp16 | 16.1 TFLOPS | **14k tok/s** |
| bf16 | 3.0 TFLOPS (emulated) | 3.4k tok/s |

So the default is **fp16 autocast with a GradScaler**; pass `--dtype bf16` only
on GPUs with native bf16.  At ~14k tok/s, 220M tokens is roughly 4.5 hours.

There is also a sharp ROCm kernel cliff on this card: micro-batch 4 gives about
14k tok/s and 3.8 GiB peak, but micro-batch 6 falls to ~3k tok/s.  The defaults
are therefore batch 4 with gradient accumulation 5 (20 sequences per step); at
that size 220M tokens takes about 4.5 hours.  If you hit OOM, lower the block size
to 768 rather than raising the batch.

## Correctness guarantees

* The codec hash (`alien.CODEC_HASH`) and tokenizer SHA-256 are stored in the
  tokenizer metadata, data manifest and every checkpoint; a mismatch refuses to
  run instead of silently producing garbage.
* Data shards are hashed at preparation and verified on load.
* Validation windows are fixed, so val loss is comparable across runs.
* Loss starts near `ln(vocab) ≈ 8.32` for a fresh model — a quick sanity check.
* SFT loss is masked to response tokens only; the shared `conversation.py`
  template is used by both training and inference.

## Chat format

Token ids only, `alien()` means English→PUA→tokens:

```
<bos> <|user|> alien(prompt) <|assistant|> alien(response) <|end|>
```

Special ids: `<pad> <bos> <eos> <unk> <|system|> <|user|> <|assistant|> <|end|>`.

## Requirements

`numpy`, `pyarrow`, `tokenizers`, and a PyTorch build (the ROCm venv already
provides them).  `fonttools` is optional and only used by `check_assets.py`.
