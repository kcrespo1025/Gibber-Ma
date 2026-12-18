"""Interactive chat with a trained Gibber Ma checkpoint.

  python chat.py --ckpt runs/sft/sft_best.pt

The console shows an English transliteration by default; ``--alien`` prints
the raw glyph codepoints instead.  Use ``serve.py`` for the real font.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

import alien
import conversation
from model import GPT, GPTConfig
from text_tokenizer import load_tokenizer
from train import resolve_device


class ChatSession:
    """Keeps raw token ids so generated glyphs are never re-tokenized."""

    def __init__(self, tokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.ids: list[int] = [tokenizer.bos_id]

    def add_user(self, text: str) -> None:
        self.ids.append(self.tokenizer.id("<|user|>"))
        self.ids.extend(self.tokenizer.encode(alien.text_to_pua(text)))

    def add_assistant(self, ids: list[int]) -> None:
        self.ids.append(self.tokenizer.id("<|assistant|>"))
        self.ids.extend(ids)
        self.ids.append(self.tokenizer.id("<|end|>"))

    def prompt(self) -> list[int]:
        ids = self.ids + [self.tokenizer.id("<|assistant|>")]
        if len(ids) > self.max_len:
            ids = ids[-self.max_len:]
            ids[0] = self.tokenizer.bos_id
        return ids

    def reset(self) -> None:
        self.ids = [self.tokenizer.bos_id]


def load_model(ckpt_path: str, tokenizer, device):
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if checkpoint.get("tokenizer_sha256") != tokenizer.hash:
        raise SystemExit("Checkpoint tokenizer hash mismatch; refusing to run.")
    if checkpoint.get("codec_hash") != alien.CODEC_HASH:
        raise SystemExit("Checkpoint codec hash mismatch; refusing to run.")
    config = GPTConfig(**checkpoint["config"])
    if config.vocab_size != tokenizer.vocab_size:
        raise SystemExit("Checkpoint vocab does not match the tokenizer.")
    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default=os.path.join("runs", "sft", "sft_best.pt"))
    parser.add_argument("--tokenizer", default=os.path.join("artifacts", "tokenizer.json"))
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--alien", action="store_true", help="print raw glyphs instead of english")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise SystemExit(f"Checkpoint not found: {args.ckpt}\nTrain one first with train.py and sft.py.")
    device = resolve_device(args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    model, config, checkpoint = load_model(args.ckpt, tokenizer, device)
    print(f"Loaded {args.ckpt} | {model.num_params() / 1e6:.2f}M params | "
          f"step {checkpoint.get('step')} | {device.type}")
    print("commands: /reset /english /alien /temp <x> /quit")

    session = ChatSession(tokenizer, config.block_size - 1)
    special_stop = {tokenizer.id(name) for name in alien.SPECIALS}
    temperature = args.temperature
    show_alien = args.alien

    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.startswith("/"):
            command = user.lower().split()
            if command[0] in ("/quit", "/exit"):
                break
            if command[0] == "/reset":
                session.reset()
                print("(context cleared)")
                continue
            if command[0] in ("/english", "/alien"):
                show_alien = command[0] == "/alien"
                print(f"(showing {'raw glyphs' if show_alien else 'english'})")
                continue
            if command[0] == "/temp" and len(command) > 1:
                try:
                    temperature = min(1.5, max(0.05, float(command[1])))
                    print(f"(temperature {temperature})")
                except ValueError:
                    print("usage: /temp 0.8")
                continue
            print("commands: /reset /english /alien /temp <x> /quit")
            continue

        session.add_user(user)
        prompt = session.prompt()
        tensor = torch.tensor([prompt], device=device)
        print("gibber> ", end="", flush=True)

        generated: list[int] = []
        previous_pua = ""
        for token in model.iter_generate(
            tensor,
            args.max_new_tokens,
            temperature=temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            top_p=args.top_p if 0 < args.top_p < 1 else None,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=3,
            stop_ids=special_stop,
        ):
            if token in special_stop:
                break
            generated.append(token)
            pua = tokenizer.decode(generated)
            delta = pua[len(previous_pua):]
            previous_pua = pua
            if delta:
                if show_alien:
                    print(delta.replace(alien.NEWLINE_PUA, "\n"), end="", flush=True)
                else:
                    print(alien.pua_to_text(delta), end="", flush=True)
        print()
        if generated:
            session.add_assistant(generated)
        else:
            print("(no response)")


if __name__ == "__main__":
    main()
