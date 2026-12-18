"""Fast invariant tests.  Runs on CPU in a few seconds.

  python selftest.py

Covers the things that silently broke the old project: codec roundtrip,
tokenizer roundtrip and special ids, KV-cache equivalence, checkpoint
save/load, and the shared chat template.
"""

from __future__ import annotations

import os
import tempfile

import torch

import alien
import conversation
from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))
TOKENIZER = os.path.join(HERE, "artifacts", "tokenizer.json")
MANIFEST = os.path.join(HERE, "data", "manifest.json")

passed = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed
    if not condition:
        raise SystemExit(f"FAIL: {name}" + (f"\n  {detail}" if detail else ""))
    passed += 1
    print(f"ok  {name}")


def test_codec() -> None:
    samples = [
        "Once upon a time, there was a little robot.",
        "The quick brown fox jumps over the lazy dog.",
        "Information, education, and communication!",
        "0123456789 -- don't stop? yes.",
        " hello   world\n\nnew line ",
    ]
    for text in samples:
        pua = alien.text_to_pua(text)
        back = alien.pua_to_text(pua)
        check(
            f"codec roundtrip: {text[:24]!r}",
            back == alien.normalize_text(text),
            f"back={back!r}",
        )
    check("codec hash present", len(alien.CODEC_HASH) == 64)
    check("glyph count > 60", len(alien.GLYPHS) > 60)


def test_tokenizer():
    if not os.path.exists(TOKENIZER):
        print("skip tokenizer (not built)")
        return None
    from text_tokenizer import load_tokenizer

    tokenizer = load_tokenizer(TOKENIZER)
    ok, failures = tokenizer.roundtrip_ok()
    check("tokenizer roundtrip", ok, str(failures))
    check("tokenizer vocab 4096", tokenizer.vocab_size == 4096, str(tokenizer.vocab_size))
    for name, expected in alien.SPECIAL_IDS.items():
        check(f"special id {name}", tokenizer.id(name) == expected,
              f"{tokenizer.id(name)} != {expected}")
    pua = alien.text_to_pua("hello alien world, this is a test.")
    ids = tokenizer.encode(pua)
    check("tokenizer preserves spaces", tokenizer.decode(ids) == pua)
    return tokenizer


def test_model() -> None:
    torch.manual_seed(0)
    config = GPTConfig(
        block_size=32, vocab_size=64, n_layer=2, n_head=4, n_kv_head=2, n_embd=64
    )
    model = GPT(config)
    model.eval()
    ids = torch.randint(0, config.vocab_size, (1, 8))

    with torch.no_grad():
        full_logits, _, _ = model(ids)

    # Compare a full pass against a prefix pass + one cached step.
    _, _, cache = model(ids[:, :-1], use_cache=True)
    with torch.no_grad():
        logits_last, _, _ = model(ids[:, -1:], past=cache, use_cache=True)
    diff = (logits_last[:, -1, :] - full_logits[:, -1, :]).abs().max().item()
    check("KV cache matches full pass", diff < 1e-5, f"max diff {diff:.3e}")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.pt")
        torch.save({"model": model.state_dict()}, path)
        other = GPT(config)
        other.load_state_dict(torch.load(path, weights_only=False)["model"])
        other.eval()
        with torch.no_grad():
            again, _, _ = other(ids)
        diff = (again - full_logits).abs().max().item()
        check("checkpoint save/load exact", diff == 0.0, f"max diff {diff:.3e}")

    # Greedy-ish generation extends the sequence by the requested amount.
    torch.manual_seed(0)
    start = torch.tensor([[1, 5, 9]])
    out = model.generate(start, 6, temperature=0.8, top_k=10)
    check("generate extends sequence", out.shape[1] == start.shape[1] + 6)


def test_conversation(tokenizer) -> None:
    if tokenizer is None:
        print("skip conversation (no tokenizer)")
        return
    ids, prompt_len = conversation.encode_example(
        tokenizer, "hello there", "general kenobi, you are a bold one", 64
    )
    check("template starts with bos", ids[0] == tokenizer.bos_id)
    check("template has assistant marker",
          ids[prompt_len - 1] == tokenizer.id("<|assistant|>"),
          f"ids[{prompt_len - 1}]={ids[prompt_len - 1]}")
    check("template ends with end marker", ids[-1] == tokenizer.id("<|end|>"))
    check("template respects max len", len(ids) <= 64, str(len(ids)))
    response = tokenizer.decode(ids[prompt_len:-1])
    check("response decodes", response == alien.text_to_pua("general kenobi, you are a bold one"),
          repr(response))

    chat = conversation.build_chat_ids(
        tokenizer, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], 64
    )
    check("chat prompt ends with assistant", chat[-1] == tokenizer.id("<|assistant|>"))
    check("chat prompt starts with bos", chat[0] == tokenizer.bos_id)


def main() -> None:
    global passed
    print(f"codec: {alien.describe()}")
    test_codec()
    tokenizer = test_tokenizer()
    test_model()
    test_conversation(tokenizer)
    if tokenizer is not None and os.path.exists(MANIFEST):
        import data as data_mod
        import json

        with open(MANIFEST, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        data_mod.validate_manifest(manifest, tokenizer, tokenizer.vocab_size)
        passed += 1
        print("ok  data manifest matches tokenizer/codec")
    else:
        print("skip data manifest (not prepared)")
    print(f"\nAll {passed} checks passed.")


if __name__ == "__main__":
    main()
