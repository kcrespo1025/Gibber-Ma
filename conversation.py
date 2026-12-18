"""Chat template shared by SFT, the CLI and the web server.

The template is plain token ids, never text::

    <bos> <|user|> alien(prompt) <|assistant|> alien(response) <|end|>

Both training and inference must use these functions so the model never sees
a differently formatted prompt than the one it was tuned on.
"""

from __future__ import annotations

import alien

SPECIAL = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
    "end": "<|end|>",
}


def encode_example(
    tokenizer,
    instruction: str,
    response: str,
    max_len: int,
) -> tuple[list[int], int]:
    """Return (token_ids, prompt_len); loss is trained from prompt_len onward."""
    response_ids = tokenizer.encode(alien.text_to_pua(response))
    max_response = max(1, max_len - 4)
    response_ids = response_ids[:max_response]

    prompt_ids = [tokenizer.bos_id, tokenizer.id(SPECIAL["user"])]
    prompt_ids += tokenizer.encode(alien.text_to_pua(instruction))

    room = max_len - len(response_ids) - 2  # assistant marker + end marker
    if len(prompt_ids) > room:
        prompt_ids = prompt_ids[-room:] if room > 1 else [tokenizer.bos_id]
        if not prompt_ids or prompt_ids[0] != tokenizer.bos_id:
            prompt_ids = [tokenizer.bos_id] + prompt_ids
            prompt_ids = prompt_ids[:max(1, room)]

    ids = prompt_ids + [tokenizer.id(SPECIAL["assistant"])] + response_ids
    ids.append(tokenizer.id(SPECIAL["end"]))
    ids = ids[:max_len]
    prompt_len = len(ids) - len(response_ids) - 1
    return ids, prompt_len


def build_chat_ids(tokenizer, messages: list[dict], max_len: int) -> list[int]:
    """Build a generation prompt from prior turns (ending with a user turn)."""
    ids = [tokenizer.bos_id]
    for message in messages:
        role = message["role"]
        if role not in ("user", "assistant"):
            continue
        marker = SPECIAL["user"] if role == "user" else SPECIAL["assistant"]
        ids.append(tokenizer.id(marker))
        ids.extend(tokenizer.encode(alien.text_to_pua(message["content"])))
    ids.append(tokenizer.id(SPECIAL["assistant"]))
    if len(ids) > max_len:
        ids = ids[-max_len:]
        if ids[0] != tokenizer.bos_id:
            ids[0] = tokenizer.bos_id
    return ids


def decode_response(tokenizer, ids: list[int]) -> tuple[str, str]:
    """Return (alien_pua_text, english_text) for generated ids."""
    clean = [i for i in ids if i < tokenizer.vocab_size]
    pua = tokenizer.decode(clean)
    return pua, alien.pua_to_text(pua)
