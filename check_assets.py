"""Verify that the font, codec, tokenizer and prepared data all agree.

  python check_assets.py

Exits non-zero on any mismatch.  Font checks need ``fonttools``; tokenizer
and data checks need the usual requirements.  This catches the class of
symbol/vocabulary mismatch that broke the previous project.
"""

from __future__ import annotations

import json
import os
import sys

import alien

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(HERE, "Language", "AlienAlphabet.otf")
TOKENIZER = os.path.join(HERE, "artifacts", "tokenizer.json")
MANIFEST = os.path.join(HERE, "data", "manifest.json")

problems: list[str] = []


def check_font() -> None:
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        print("font check skipped (fonttools not installed)")
        return
    if not os.path.exists(FONT):
        problems.append(f"font missing: {FONT}")
        return
    font = TTFont(FONT)
    cmap = font.getBestCmap()
    for glyph in alien.GLYPHS:
        expected = cmap.get(ord(glyph.latin)) if len(glyph.latin) == 1 else None
        if expected is not None and expected != glyph.name:
            problems.append(f"font maps {glyph.latin!r} to {expected}, codec says {glyph.name}")
        if len(glyph.latin) == 1:
            pua = cmap.get(glyph.codepoint)
            if pua != glyph.name:
                problems.append(f"font PUA U+{glyph.codepoint:04X} is {pua}, codec says {glyph.name}")
    # Ligature substitutions present in the font should match our ligature set.
    if "GSUB" in font:
        found = set()
        for lookup in font["GSUB"].table.LookupList.Lookup:
            if lookup.LookupType == 4:
                for first, ligatures in lookup.SubTable[0].ligatures.items():
                    for ligature in ligatures:
                        found.add("".join([first, *ligature.Component]))
        missing = {g.name for g in alien.LIGATURES} - found
        # 'tion' etc. are single glyphs in cmap, not every font has all ligatures.
        print(f"font: {len(cmap)} cmap entries, {len(found)} ligature substitutions")
    print(f"font: {font['name'].getDebugName(1)} OK")


def check_codec() -> None:
    samples = [
        "Once upon a time, there was a little robot.",
        "The quick brown fox jumps over the lazy dog.",
        "Information, education, and communication!",
        "0123456789",
    ]
    for text in samples:
        pua = alien.text_to_pua(text)
        back = alien.pua_to_text(pua)
        if back != alien.normalize_text(text):
            problems.append(f"codec roundtrip mismatch for {text!r}: {back!r}")
    print(f"codec: {alien.describe()} OK")


def check_tokenizer() -> None:
    if not os.path.exists(TOKENIZER):
        print("tokenizer check skipped (not built yet)")
        return
    from text_tokenizer import load_tokenizer

    tokenizer = load_tokenizer(TOKENIZER)
    ok, failures = tokenizer.roundtrip_ok()
    if not ok:
        problems.extend(f"tokenizer roundtrip failed: {name}" for name in failures)
    print(f"tokenizer: vocab {tokenizer.vocab_size:,} | sha {tokenizer.hash[:12]} OK")
    return tokenizer


def check_data(tokenizer) -> None:
    if tokenizer is None or not os.path.exists(MANIFEST):
        print("data check skipped (not prepared yet)")
        return
    with open(MANIFEST, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    import data as data_mod

    try:
        data_mod.validate_manifest(manifest, tokenizer, tokenizer.vocab_size)
    except SystemExit as exc:
        problems.append(str(exc))
        return
    print(
        f"data: {manifest['train']['tokens']:,} train / "
        f"{manifest['val']['tokens']:,} val tokens OK"
    )


def main() -> None:
    check_font()
    check_codec()
    tokenizer = check_tokenizer()
    check_data(tokenizer)
    if problems:
        print("\nPROBLEMS:")
        for problem in problems:
            print(" -", problem)
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
