"""Train the one canonical alien-glyph BPE tokenizer.

Run this once, before ``prepare_data.py``.  The tokenizer is trained only on
the PUA glyph stream produced by ``alien.text_to_pua``.  Its metadata records
both the codec hash and the tokenizer file hash, and every later stage
refuses to run if they disagree.
"""

from __future__ import annotations

import argparse
import os
import time

import alien
import corpus
from text_tokenizer import train_bpe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.path.join("artifacts", "tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--docs", type=int, default=40_000, help="documents used to train BPE")
    parser.add_argument("--doc-chars", type=int, default=1200, help="max PUA chars per training document")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--quotas",
        default="tinystories=2000000,simplestories=1000000,wikitext103=400000",
        help="comma separated source=document quotas; tokenizer samples from the same mix",
    )
    args = parser.parse_args()

    quotas = {}
    for item in args.quotas.split(","):
        if not item.strip():
            continue
        name, value = item.split("=")
        quotas[name.strip()] = int(value)
    sources = corpus.default_pretrain_sources(quotas)
    print("Tokenizer corpus sources:")
    for source in sources:
        print(f"  {source.name}: {len(source.paths)} files, quota {source.limit_docs:,} docs")

    def pua_documents():
        for _, text in corpus.mixed_documents(
            sources, seed=args.seed, buffer_docs=2000, max_docs=args.docs
        ):
            pua = alien.text_to_pua(text)
            if pua:
                yield pua[: args.doc_chars]

    started = time.time()
    print(alien.describe())
    meta = train_bpe(
        pua_documents(),
        args.out,
        vocab_size=args.vocab_size,
        min_frequency=2,
        sample_limit=args.docs,
    )
    print(f"Tokenizer trained in {time.time() - started:.1f}s")
    print(f"metadata: {os.path.splitext(args.out)[0]}.meta.json")
    print(f"codec hash: {meta['codec_hash']}")


if __name__ == "__main__":
    main()
