"""Glyph-aware BPE tokenizer for Gibber Ma.

The tokenizer is trained only on the alien PUA glyph stream produced by
``alien.text_to_pua``.  It is never trained on ordinary English and it is
never swapped between stages.  Its codec hash and file hash are recorded
next to the tokenizer and inside every prepared corpus, so a checkpoint
can refuse to run with the wrong tokenizer.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import alien


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_bpe(
    pua_documents: Iterable[str],
    out_path: str,
    vocab_size: int = 1024,
    min_frequency: int = 2,
    sample_limit: int | None = None,
) -> dict:
    """Train a BPE tokenizer on alien glyph strings and save it."""
    from tokenizers import Tokenizer, decoders, models, trainers

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    # No whitespace pre-tokenizer: it would silently delete spaces, breaking
    # exact glyph roundtrips.  BPE runs on the raw glyph stream, which also
    # lets it learn space+word merges.
    tokenizer.decoder = decoders.Fuse()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=alien.SPECIALS,
        initial_alphabet=alien.TOKENIZER_ALPHABET,
        min_frequency=min_frequency,
        show_progress=True,
    )

    docs = 0
    chars = 0
    glyphs = 0
    sample: list[str] = []
    for text in pua_documents:
        if not text:
            continue
        sample.append(text)
        docs += 1
        chars += len(text)
        glyphs += alien.count_glyphs(text)
        if sample_limit is not None and docs >= sample_limit:
            break

    if len(sample) < 20:
        raise SystemExit(f"Not enough tokenizer training documents: {len(sample)}")

    print(
        f"Training alien BPE on {docs:,} documents / {chars:,} PUA chars "
        f"({glyphs:,} glyphs), target vocab {vocab_size:,}"
    )
    tokenizer.train_from_iterator(sample, trainer=trainer)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    tokenizer.save(out_path)

    meta = {
        "codec_version": alien.CODEC_VERSION,
        "codec_hash": alien.CODEC_HASH,
        "file_sha256": _sha256_file(out_path),
        "vocab_size": tokenizer.get_vocab_size(),
        "target_vocab_size": vocab_size,
        "special_tokens": alien.SPECIALS,
        "trained_documents": docs,
        "trained_chars": chars,
        "trained_glyphs": glyphs,
        "sample_limit": sample_limit,
        "min_frequency": min_frequency,
    }
    with open(os.path.splitext(out_path)[0] + ".meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    print(f"Saved {out_path} | vocab {meta['vocab_size']:,} | sha256 {meta['file_sha256'][:12]}")
    return meta


def load_tokenizer(path: str):
    from tokenizers import Tokenizer

    path = str(Path(path))
    if not os.path.exists(path):
        raise SystemExit(f"Tokenizer not found: {path}")
    tokenizer = Tokenizer.from_file(path)

    meta_path = os.path.splitext(path)[0] + ".meta.json"
    meta = None
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        if meta.get("codec_hash") != alien.CODEC_HASH:
            raise SystemExit(
                f"Tokenizer codec mismatch: tokenizer has {meta.get('codec_hash')}, "
                f"current codec is {alien.CODEC_HASH}. Rebuild the tokenizer."
            )
        actual_hash = _sha256_file(path)
        if meta.get("file_sha256") != actual_hash:
            raise SystemExit(
                f"Tokenizer file hash mismatch: expected {meta.get('file_sha256')}, "
                f"found {actual_hash}. The tokenizer was modified after training."
            )
    return TokenizerBundle(tokenizer, path, meta)


class TokenizerBundle:
    def __init__(self, tokenizer, path: str, meta: dict | None):
        self.tokenizer = tokenizer
        self.path = path
        self.meta = meta or {}
        self.hash = _sha256_file(path)
        self.vocab_size = tokenizer.get_vocab_size()
        self.special_ids = {
            name: tokenizer.token_to_id(name) for name in alien.SPECIALS
        }
        # BPE fallback can still emit UNK for unusual input; fail loudly.
        self.unk_id = self.special_ids.get("<unk>", -1)
        self.eos_id = self.special_ids["<eos>"]
        self.bos_id = self.special_ids["<bos>"]

    def encode(self, pua_text: str) -> list[int]:
        return self.tokenizer.encode(pua_text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def id(self, special: str) -> int:
        return self.special_ids[special]

    def roundtrip_ok(self, samples: Iterable[str] | None = None) -> tuple[bool, list[str]]:
        failures: list[str] = []
        if samples is None:
            samples = [
                "Once upon a time, there was a little robot.",
                "The quick brown fox jumps over the lazy dog.",
                "Information, education, and communication!",
                "0123456789",
                "th ing tion igh ous qu sh ch er ee oo ou ng ck ar or ea ai ay ow oi oy ie au aw ew ph wh gh kn ir ur ed ly",
            ]
        for text in samples:
            pua = alien.text_to_pua(text)
            ids = self.encode(pua)
            back = self.decode(ids)
            if back != pua:
                failures.append(text)
        return (not failures, failures)
