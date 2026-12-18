"""Convert local text corpora into alien-glyph token shards.

Pipeline: raw text -> normalize -> PUA glyphs -> frozen BPE -> uint16 shard.

The tokenizer is never retrained here.  Documents are shuffled (by ``corpus``)
*before* tokenization; tokens are stored in reading order and are never
permuted.  Each shard records its token count, max token id and SHA-256 in the
manifest, so training can refuse corrupt or mismatched data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from array import array
from datetime import datetime, timezone

import numpy as np

import alien
import corpus
from text_tokenizer import load_tokenizer


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_shard(out_dir: str, split: str, index: int, tokens: array) -> dict:
    name = f"{split}-{index:05d}.bin"
    path = os.path.join(out_dir, name)
    array_copy = np.frombuffer(tokens, dtype=np.uint16)
    array_copy.tofile(path)
    entry = {
        "file": name,
        "tokens": int(array_copy.size),
        "max_id": int(array_copy.max()) if array_copy.size else -1,
        "sha256": sha256_file(path),
    }
    print(f"  wrote {name}: {entry['tokens']:,} tokens ({os.path.getsize(path) / 2**20:.1f} MiB)")
    return entry


def encode_corpus(
    docs,
    tokenizer,
    out_dir: str,
    split: str,
    shard_tokens: int,
    max_tokens: int | None,
    counts: dict[str, int],
    progress_every: int = 5000,
) -> tuple[list[dict], int]:
    eos_id = tokenizer.eos_id
    shards: list[dict] = []
    buffer = array("H")
    total = 0
    docs_done = 0
    started = time.time()
    last_report = started
    done = False

    for source_name, text in docs:
        if done:
            break
        docs_done += 1
        counts[source_name] = counts.get(source_name, 0) + 1
        pua = alien.text_to_pua(text)
        if len(pua) < 2:
            continue
        ids = tokenizer.encode(pua)
        ids.append(eos_id)
        if max_tokens is not None and total + len(ids) > max_tokens:
            ids = ids[: max_tokens - total]
            done = True
        if not ids:
            break
        buffer.extend(ids)
        total += len(ids)

        if len(buffer) >= shard_tokens:
            shards.append(write_shard(out_dir, split, len(shards), buffer))
            buffer = array("H")
        if done:
            break

        now = time.time()
        if progress_every and now - last_report >= 15:
            elapsed = now - started
            print(
                f"  {docs_done:,} docs | {total:,} tokens | "
                f"{total / elapsed:,.0f} tok/s | {docs_done / elapsed:,.0f} docs/s",
                flush=True,
            )
            last_report = now

    if buffer:
        shards.append(write_shard(out_dir, split, len(shards), buffer))
    return shards, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default=os.path.join("artifacts", "tokenizer.json"))
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--shard-tokens", type=int, default=20_000_000)
    parser.add_argument("--max-tokens", type=int, default=240_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument(
        "--quotas",
        default="tinystories=1200000,simplestories=600000,wikitext103=250000",
        help="comma separated source=document quotas for the pretraining mix",
    )
    parser.add_argument("--smoke", action="store_true", help="tiny corpus for pipeline testing")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tokenizer = load_tokenizer(args.tokenizer)
    ok, failures = tokenizer.roundtrip_ok()
    if not ok:
        raise SystemExit(f"Tokenizer roundtrip failed on: {failures}")

    quotas = {}
    for item in args.quotas.split(","):
        if item.strip():
            name, value = item.split("=")
            quotas[name.strip()] = int(value)
    sources = corpus.default_pretrain_sources(quotas)
    val_sources = corpus.default_val_sources()
    if not sources:
        raise SystemExit("No pretraining sources found. Check GIBBER_DATA_ROOT.")

    if args.smoke:
        args.max_tokens = min(args.max_tokens, 150_000)
        args.val_tokens = min(args.val_tokens, 60_000)
        args.shard_tokens = min(args.shard_tokens, 100_000)
        for source in sources:
            source.limit_docs = min(source.limit_docs or 500, 500)
        for source in val_sources:
            source.limit_docs = min(source.limit_docs or 200, 200)

    print(alien.describe())
    print(f"tokenizer: {tokenizer.path} | vocab {tokenizer.vocab_size:,} | sha {tokenizer.hash[:12]}")
    for source in sources:
        print(f"  train source {source.name}: quota {source.limit_docs:,} docs")
    for source in val_sources:
        print(f"  val source   {source.name}: quota {source.limit_docs:,} docs")

    started = time.time()
    train_counts: dict[str, int] = {}
    train_docs = corpus.mixed_documents(
        sources, seed=args.seed, buffer_docs=10_000, max_docs=None
    )
    train_shards, train_tokens = encode_corpus(
        train_docs,
        tokenizer,
        args.out,
        "train",
        args.shard_tokens,
        None if args.smoke else args.max_tokens,
        train_counts,
    )

    print("Preparing validation shards ...")
    val_counts: dict[str, int] = {}
    val_docs = corpus.mixed_documents(
        val_sources, seed=args.seed + 1, buffer_docs=2_000, max_docs=None
    )
    val_shards, val_tokens = encode_corpus(
        val_docs,
        tokenizer,
        args.out,
        "val",
        max(args.val_tokens, 1),
        args.val_tokens,
        val_counts,
        progress_every=0,
    )

    if not train_shards or not val_shards:
        raise SystemExit("No shards were produced; check the corpus paths.")

    manifest = {
        "format": "gibber-shards-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "codec_version": alien.CODEC_VERSION,
        "codec_hash": alien.CODEC_HASH,
        "tokenizer_file": os.path.basename(tokenizer.path),
        "tokenizer_sha256": tokenizer.hash,
        "vocab_size": tokenizer.vocab_size,
        "eos_id": tokenizer.eos_id,
        "bos_id": tokenizer.bos_id,
        "dtype": "uint16",
        "seed": args.seed,
        "sources": {
            name: {"documents": train_counts.get(name, 0)} for name in train_counts
        },
        "val_sources": {name: {"documents": val_counts.get(name, 0)} for name in val_counts},
        "train": {"tokens": train_tokens, "shards": train_shards},
        "val": {"tokens": val_tokens, "shards": val_shards},
    }
    manifest_path = os.path.join(args.out, "manifest.json")
    tmp_path = manifest_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    os.replace(tmp_path, manifest_path)

    elapsed = time.time() - started
    print(
        f"Done in {elapsed / 60:.1f} min | train {train_tokens:,} tokens in "
        f"{len(train_shards)} shards | val {val_tokens:,} tokens in {len(val_shards)} shards"
    )
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
