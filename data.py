"""Memory-mapped token shard loading and validation."""

from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path

import numpy as np
import torch

import alien


def _sha256_file(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ShardSet:
    def __init__(self, manifest: dict, split: str, root: str, verify_hashes: bool = True):
        self.manifest = manifest
        self.split = split
        self.root = root
        self.dtype = np.dtype(manifest["dtype"])
        info = manifest[split]
        self.shards: list[np.memmap] = []
        self.lengths: list[int] = []
        for entry in info["shards"]:
            path = os.path.join(root, entry["file"])
            if verify_hashes and entry.get("sha256"):
                actual = _sha256_file(path)
                if actual != entry["sha256"]:
                    raise SystemExit(
                        f"Shard {path} is corrupt: expected sha256 {entry['sha256']}, found {actual}."
                    )
            array = np.memmap(path, dtype=self.dtype, mode="r")
            if array.size != entry["tokens"]:
                raise SystemExit(
                    f"Shard {path} has {array.size:,} tokens but manifest says {entry['tokens']:,}."
                )
            self.shards.append(array)
            self.lengths.append(int(array.size))
        self.total_tokens = sum(self.lengths)
        self.weights = torch.tensor(self.lengths, dtype=torch.float64)

    def sample_batch(self, batch_size: int, block_size: int, generator: torch.Generator):
        x = torch.empty((batch_size, block_size), dtype=torch.long)
        y = torch.empty((batch_size, block_size), dtype=torch.long)
        for row in range(batch_size):
            shard_index = int(
                torch.multinomial(self.weights, 1, replacement=True, generator=generator).item()
            )
            shard = self.shards[shard_index]
            limit = self.lengths[shard_index] - block_size - 1
            if limit <= 0:
                raise SystemExit("A training shard is smaller than block_size; rebuild data.")
            offset = int(torch.randint(0, limit, (1,), generator=generator).item())
            window = np.asarray(shard[offset:offset + block_size + 1], dtype=np.int64)
            x[row] = torch.from_numpy(window[:-1])
            y[row] = torch.from_numpy(window[1:])
        return x, y

    def iter_val_batches(
        self,
        batch_size: int,
        block_size: int,
        max_batches: int,
        seed: int = 12345,
    ):
        """Yield a fixed, deterministic set of evaluation windows."""
        wanted = batch_size * max_batches
        per_shard = max(1, wanted // max(1, len(self.shards)))
        starts: list[tuple[int, int]] = []
        for index, length in enumerate(self.lengths):
            limit = length - block_size - 1
            if limit <= 0:
                continue
            count = min(per_shard, limit)
            positions = np.unique(np.linspace(0, limit - 1, num=count, dtype=np.int64))
            starts.extend((index, int(pos)) for pos in positions)
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(starts))
        starts = [starts[i] for i in order]

        for batch in range(0, min(len(starts), wanted), batch_size):
            chunk = starts[batch:batch + batch_size]
            x = torch.empty((len(chunk), block_size), dtype=torch.long)
            y = torch.empty((len(chunk), block_size), dtype=torch.long)
            for row, (shard_index, offset) in enumerate(chunk):
                window = np.asarray(
                    self.shards[shard_index][offset:offset + block_size + 1], dtype=np.int64
                )
                x[row] = torch.from_numpy(window[:-1])
                y[row] = torch.from_numpy(window[1:])
            yield x, y

    def start_prefetch(
        self,
        batch_size: int,
        block_size: int,
        generator: torch.Generator,
        ahead: int = 3,
    ) -> "PrefetchLoader":
        """Return a PrefetchLoader that pre-builds batches on a background thread."""
        return PrefetchLoader(self, batch_size, block_size, generator, ahead)


class PrefetchLoader:
    """Wraps ShardSet.sample_batch with a background thread and a small queue.

    Usage::

        loader = shard_set.start_prefetch(batch_size, block_size, generator, ahead=3)
        for step in range(total_steps):
            xb, yb = loader.next()
    """

    def __init__(
        self,
        shard_set: ShardSet,
        batch_size: int,
        block_size: int,
        generator: torch.Generator,
        ahead: int = 3,
    ):
        self._shard_set = shard_set
        self._batch_size = batch_size
        self._block_size = block_size
        self._generator = generator
        self._queue: queue.Queue = queue.Queue(maxsize=ahead)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while not self._stop.is_set():
            try:
                batch = self._shard_set.sample_batch(
                    self._batch_size, self._block_size, self._generator
                )
                self._queue.put(batch)
            except Exception as exc:  # propagate to main thread on next .next()
                self._queue.put(exc)
                break

    def next(self):
        item = self._queue.get()
        if isinstance(item, Exception):
            raise item
        return item

    def stop(self):
        self._stop.set()
        # Drain so the worker can exit if it is blocked on put().
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break


def load_manifest(path: str) -> dict:
    path = str(Path(path))
    if not os.path.exists(path):
        raise SystemExit(f"Data manifest not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_manifest(manifest: dict, tokenizer, vocab_size: int) -> None:
    """Fail loudly if data, tokenizer and model disagree about the alphabet."""
    if manifest.get("format") != "gibber-shards-v1":
        raise SystemExit(f"Unknown data format: {manifest.get('format')}")
    if manifest.get("codec_hash") != alien.CODEC_HASH:
        raise SystemExit(
            "Data codec hash does not match the current codec. Rebuild the data."
        )
    if manifest.get("tokenizer_sha256") != tokenizer.hash:
        raise SystemExit(
            "Data was tokenized with a different tokenizer file. "
            f"data={manifest.get('tokenizer_sha256')} tokenizer={tokenizer.hash}"
        )
    if manifest.get("vocab_size") != tokenizer.vocab_size:
        raise SystemExit(
            f"Manifest vocab {manifest.get('vocab_size')} != tokenizer vocab {tokenizer.vocab_size}"
        )
    if vocab_size != tokenizer.vocab_size:
        raise SystemExit(
            f"Model vocab {vocab_size} != tokenizer vocab {tokenizer.vocab_size}"
        )
    # The summary token counts must equal what the shard entries describe,
    # otherwise a partial final shard could vanish without anyone noticing.
    for split in ("train", "val"):
        info = manifest.get(split) or {}
        declared = int(info.get("tokens", -1))
        actual = sum(int(entry.get("tokens", 0)) for entry in info.get("shards", []))
        if declared != actual:
            raise SystemExit(
                f"Manifest {split} token count is {declared:,} but its shards hold "
                f"{actual:,}. Rebuild the data."
            )
    max_seen = max(
        (entry.get("max_id", -1) for split in ("train", "val") for entry in manifest[split]["shards"]),
        default=-1,
    )
    if max_seen >= vocab_size:
        raise SystemExit(f"Data contains token id {max_seen}, outside vocab {vocab_size}.")


def open_shards(manifest_path: str, split: str, tokenizer, vocab_size: int) -> ShardSet:
    manifest = load_manifest(manifest_path)
    validate_manifest(manifest, tokenizer, vocab_size)
    root = os.path.dirname(os.path.abspath(manifest_path))
    return ShardSet(manifest, split, root)
