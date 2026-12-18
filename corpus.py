"""Corpus readers for Gibber Ma.

Everything the model ever sees is ordinary text from local datasets.  The
``prepare_data`` script converts it to alien glyphs and tokenizes it; this
module only streams the raw text.

Document-level shuffling happens here, *before* tokenization.  Token-level
shuffling (the bug that destroyed the old Kmoon pretraining data) is never
performed anywhere in this project.
"""

from __future__ import annotations

import glob
import json
import os
import random
from dataclasses import dataclass, field
from typing import Iterator

import pyarrow.parquet as pq

DEFAULT_DATA_ROOT = r"D:\LocalAI\training"


def data_root() -> str:
    return os.environ.get("GIBBER_DATA_ROOT", DEFAULT_DATA_ROOT)


@dataclass
class Source:
    name: str
    kind: str  # "parquet" | "jsonl"
    paths: list[str]
    column: str = "text"
    jsonl_fields: dict[str, str] = field(default_factory=dict)
    limit_docs: int | None = None

    def exists(self) -> bool:
        return bool(self.paths) and all(os.path.exists(p) for p in self.paths)


def default_pretrain_sources(quotas: dict[str, int] | None = None) -> list[Source]:
    root = data_root()
    quotas = quotas or {}
    ts = sorted(glob.glob(os.path.join(root, "TinyStories", "data", "train-*.parquet")))
    ss = sorted(glob.glob(os.path.join(root, "SimpleStories", "data", "train-*.parquet")))
    wx = [os.path.join(root, "wikitext103", "train.parquet")]
    sources = [
        Source("tinystories", "parquet", ts, "text", limit_docs=quotas.get("tinystories")),
        Source("simplestories", "parquet", ss, "story", limit_docs=quotas.get("simplestories")),
        Source("wikitext103", "parquet", wx, "text", limit_docs=quotas.get("wikitext103")),
    ]
    return [s for s in sources if s.exists()]


def default_val_sources() -> list[Source]:
    root = data_root()
    ts = sorted(glob.glob(os.path.join(root, "TinyStories", "data", "validation-*.parquet")))
    ss = sorted(glob.glob(os.path.join(root, "SimpleStories", "data", "test-*.parquet")))
    wx = [os.path.join(root, "wikitext103", "validation.parquet")]
    sources = [
        Source("tinystories_val", "parquet", ts, "text", limit_docs=12000),
        Source("simplestories_val", "parquet", ss, "story", limit_docs=12000),
        Source("wikitext103_val", "parquet", wx, "text", limit_docs=3760),
    ]
    return [s for s in sources if s.exists()]


def _iter_parquet(source: Source) -> Iterator[str]:
    for path in source.paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=2048, columns=[source.column]):
            for value in batch.column(source.column).to_pylist():
                if value:
                    yield value


def _iter_jsonl(source: Source) -> Iterator[str]:
    field_name = source.jsonl_fields.get("text", source.column)
    for path in source.paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                value = json.loads(line).get(field_name)
                if value:
                    yield value


def iter_source(source: Source) -> Iterator[str]:
    iterator = _iter_parquet(source) if source.kind == "parquet" else _iter_jsonl(source)
    if source.limit_docs is None:
        yield from iterator
        return
    for index, text in enumerate(iterator):
        if index >= source.limit_docs:
            break
        yield text


def mixed_documents(
    sources: list[Source],
    seed: int = 1337,
    buffer_docs: int = 10_000,
    max_docs: int | None = None,
) -> Iterator[tuple[str, str]]:
    """Yield ``(source_name, text)`` mixed by source and shuffled by document.

    Sources are sampled roughly in proportion to their requested document
    quota, so a small high-quality corpus still gets a meaningful share.
    """
    rng = random.Random(seed)
    states = []
    for source in sources:
        if not source.exists():
            continue
        remaining = source.limit_docs
        if remaining is None:
            remaining = 10**12
        states.append(
            {
                "source": source,
                "iterator": iter_source(source),
                "remaining": remaining,
                "exhausted": False,
            }
        )
    if not states:
        raise SystemExit("No corpus sources found. Check GIBBER_DATA_ROOT.")

    buffer: list[tuple[str, str]] = []
    emitted = 0
    while states:
        total = sum(s["remaining"] for s in states if not s["exhausted"])
        if total <= 0:
            break
        pick = rng.random() * total
        chosen = None
        for state in states:
            if state["exhausted"]:
                continue
            pick -= state["remaining"]
            if pick <= 0:
                chosen = state
                break
        if chosen is None:
            chosen = next(s for s in states if not s["exhausted"])
        try:
            text = next(chosen["iterator"])
        except StopIteration:
            chosen["exhausted"] = True
            states = [s for s in states if not s["exhausted"]]
            continue
        chosen["remaining"] -= 1
        buffer.append((chosen["source"].name, text))
        if len(buffer) >= buffer_docs:
            rng.shuffle(buffer)
            for item in buffer:
                yield item
                emitted += 1
                if max_docs is not None and emitted >= max_docs:
                    return
            buffer.clear()
    rng.shuffle(buffer)
    for item in buffer:
        yield item
        emitted += 1
        if max_docs is not None and emitted >= max_docs:
            return


# --- Instruction-tuning readers -------------------------------------------------


@dataclass
class Example:
    instruction: str
    response: str
    source: str


def _read_parquet_rows(paths: list[str], columns: list[str]) -> Iterator[dict]:
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=2048, columns=columns):
            data = batch.to_pydict()
            for row in zip(*[data[c] for c in columns]):
                yield dict(zip(columns, row))


def _clean_gsm8k(answer: str) -> str:
    import re

    answer = re.sub(r"<<[^>]*>>", "", answer)
    answer = answer.replace("####", "\nthe answer is")
    return answer.strip()


def load_sft_examples() -> tuple[list[Example], list[Example]]:
    """Load instruction data and a deterministic held-out validation split."""
    root = data_root()
    examples: list[Example] = []

    alpaca_paths = sorted(glob.glob(os.path.join(root, "alpaca", "data", "*.parquet")))
    for row in _read_parquet_rows(alpaca_paths, ["instruction", "input", "output"]):
        instruction = (row["instruction"] or "").strip()
        extra = (row["input"] or "").strip()
        output = (row["output"] or "").strip()
        if not instruction or not output:
            continue
        if extra:
            instruction = f"{instruction}\n\n{extra}"
        examples.append(Example(instruction, output, "alpaca"))

    dolly_path = os.path.join(root, "databricks-dolly-15k", "databricks-dolly-15k.jsonl")
    if os.path.exists(dolly_path):
        with open(dolly_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                instruction = (row.get("instruction") or "").strip()
                context = (row.get("context") or "").strip()
                response = (row.get("response") or "").strip()
                if not instruction or not response:
                    continue
                if context:
                    instruction = f"{instruction}\n\n{context}"
                examples.append(Example(instruction, response, "dolly"))

    gsm_paths = sorted(glob.glob(os.path.join(root, "gsm8k", "main", "train-*.parquet")))
    for row in _read_parquet_rows(gsm_paths, ["question", "answer"]):
        question = (row["question"] or "").strip()
        answer = _clean_gsm8k(row["answer"] or "")
        if not question or not answer:
            continue
        examples.append(Example(f"{question}\n\nSolve step by step.", answer, "gsm8k"))

    chitchat_path = os.path.join(root, "kmoon_chitchat", "chitchat.jsonl")
    if os.path.exists(chitchat_path):
        with open(chitchat_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                instruction = (row.get("instruction") or "").strip()
                output = (row.get("output") or "").strip()
                if instruction and output:
                    examples.extend(Example(instruction, output, "chitchat") for _ in range(6))

    for instruction, response in IDENTITY_EXAMPLES:
        examples.extend(Example(instruction, response, "identity") for _ in range(4))

    # Deterministic split by hash so the same examples are held out every run.
    import hashlib

    train: list[Example] = []
    val: list[Example] = []
    for example in examples:
        key = f"{example.source}|{example.instruction}|{example.response}".encode("utf-8")
        bucket = int.from_bytes(hashlib.sha256(key).digest()[:4], "little") % 100
        if bucket < 2 and example.source in {"alpaca", "dolly", "gsm8k"}:
            val.append(example)
        else:
            train.append(example)
    return train, val


IDENTITY_EXAMPLES = [
    (
        "who are you?",
        "i am gibber, a small language model trained from scratch on the alien alphabet. i think in glyphs and answer in english.",
    ),
    (
        "what is the alien alphabet?",
        "it is a written language of seventy glyphs: twenty six letters, thirty four letter groups like th and ing, ten digits, and a few punctuation marks.",
    ),
    (
        "hello!",
        "hello! i am gibber. what would you like to talk about?",
    ),
    (
        "how do you speak?",
        "i write with alien glyphs. every glyph stands for an english letter or a common letter group, so my words can be read as english too.",
    ),
    (
        "what can you do?",
        "i can tell short stories, answer simple questions, explain ideas in plain words, and write everything in the alien alphabet.",
    ),
    (
        "tell me about yourself.",
        "i am a tiny transformer built for one purpose: to learn and write the alien alphabet. i am not a copy of any other model.",
    ),
    (
        "are you a real alien?",
        "no. i am a language model that learned an alien-looking alphabet made for english words.",
    ),
    (
        "good night",
        "good night! sleep well, and may your dreams be written in glyphs.",
    ),
]
