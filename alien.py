"""Alien Alphabet codec for Gibber Ma.

The language assets in ``Language/`` are a glyph alphabet for English:
26 letter glyphs, 34 ligature glyphs (th, ing, tion, ...), 10 digit
glyphs and 8 punctuation glyphs.  The font maps ASCII letters to the same
glyphs as the PUA codepoints U+E00B..U+E050.

This module is deliberately dependency-free.  It provides a reversible
transliteration between ordinary English text and the alien glyph stream
used by the model.  It is the *only* tokenizer/codec used by this project,
so training data, checkpoints and chat can never disagree about symbols.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass

CODEC_VERSION = "alien-alphabet-v1"
NEWLINE_PUA = "\ue051"  # not a font glyph; internal line-break marker

# Font glyph order is G011..G080.  The first 26 are frequency-ordered
# letters, then 34 ligatures, then the ten digits 0..9.
_GLYPH_ROWS = [
    ("G011", "e"),
    ("G012", "t"),
    ("G013", "a"),
    ("G014", "o"),
    ("G015", "i"),
    ("G016", "n"),
    ("G017", "s"),
    ("G018", "h"),
    ("G019", "r"),
    ("G020", "d"),
    ("G021", "l"),
    ("G022", "c"),
    ("G023", "u"),
    ("G024", "m"),
    ("G025", "w"),
    ("G026", "f"),
    ("G027", "g"),
    ("G028", "y"),
    ("G029", "p"),
    ("G030", "b"),
    ("G031", "v"),
    ("G032", "k"),
    ("G033", "j"),
    ("G034", "x"),
    ("G035", "q"),
    ("G036", "z"),
    ("G037", "th"),
    ("G038", "ing"),
    ("G039", "sh"),
    ("G040", "ch"),
    ("G041", "er"),
    ("G042", "ee"),
    ("G043", "oo"),
    ("G044", "ou"),
    ("G045", "ng"),
    ("G046", "ck"),
    ("G047", "ar"),
    ("G048", "or"),
    ("G049", "ea"),
    ("G050", "ai"),
    ("G051", "ay"),
    ("G052", "ow"),
    ("G053", "oi"),
    ("G054", "oy"),
    ("G055", "ie"),
    ("G056", "au"),
    ("G057", "aw"),
    ("G058", "ew"),
    ("G059", "ph"),
    ("G060", "wh"),
    ("G061", "gh"),
    ("G062", "kn"),
    ("G063", "ir"),
    ("G064", "ur"),
    ("G065", "ed"),
    ("G066", "ly"),
    ("G067", "tion"),
    ("G068", "igh"),
    ("G069", "ous"),
    ("G070", "qu"),
    ("G071", "0"),
    ("G072", "1"),
    ("G073", "2"),
    ("G074", "3"),
    ("G075", "4"),
    ("G076", "5"),
    ("G077", "6"),
    ("G078", "7"),
    ("G079", "8"),
    ("G080", "9"),
]

PUNCTUATION = {
    " ": "space",
    ".": "period",
    ",": "comma",
    ":": "colon",
    "!": "exclam",
    "?": "question",
    "-": "hyphen",
    "'": "quotesingle",
}

SUPPORTED_CHARS = set(PUNCTUATION) | set("abcdefghijklmnopqrstuvwxyz0123456789")


@dataclass(frozen=True)
class Glyph:
    name: str
    latin: str
    pua: str

    @property
    def codepoint(self) -> int:
        return ord(self.pua)


GLYPHS: list[Glyph] = [
    Glyph(name, latin, chr(0xE00B + index))
    for index, (name, latin) in enumerate(_GLYPH_ROWS)
]
GLYPH_BY_NAME = {g.name: g for g in GLYPHS}
GLYPH_BY_LATIN = {g.latin: g for g in GLYPHS}
GLYPH_BY_PUA = {g.pua: g for g in GLYPHS}

# Longest ligature first.  This mirrors the font's single GSUB ligature
# lookup: tion, ing/igh/ous, then the two-letter pairs.
LIGATURES = sorted(
    (g for g in GLYPHS if len(g.latin) > 1 and g.latin.isalpha()),
    key=lambda g: (-len(g.latin), g.name),
)
_LIGATURE_BY_FIRST: dict[str, list[Glyph]] = {}
for _glyph in LIGATURES:
    _LIGATURE_BY_FIRST.setdefault(_glyph.latin[0], []).append(_glyph)

SINGLE_LETTER = {g.latin: g for g in GLYPHS if len(g.latin) == 1 and g.latin.isalpha()}
DIGITS = {g.latin: g for g in GLYPHS if g.latin.isdigit()}

# Fast transliteration tables.  A single regex finds the longest ligature at
# each position (alternatives are ordered longest-first), then str.translate
# maps every remaining character in C.  This is ~10x faster than a per-char
# Python loop and produces exactly the same glyph stream.
_LIGATURE_RE = re.compile("|".join(re.escape(g.latin) for g in LIGATURES))
_LIGATURE_MAP = {g.latin: g.pua for g in LIGATURES}
_CHAR_MAP = {ord(g.latin): g.pua for g in GLYPHS if len(g.latin) == 1}
_CHAR_MAP[ord("\n")] = ord(NEWLINE_PUA)


SPECIALS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
]
SPECIAL_IDS = {name: index for index, name in enumerate(SPECIALS)}
PAD_ID = SPECIAL_IDS["<pad>"]
BOS_ID = SPECIAL_IDS["<bos>"]
EOS_ID = SPECIAL_IDS["<eos>"]
UNK_ID = SPECIAL_IDS["<unk>"]
SYSTEM_ID = SPECIAL_IDS["<|system|>"]
USER_ID = SPECIAL_IDS["<|user|>"]
ASSISTANT_ID = SPECIAL_IDS["<|assistant|>"]
END_ID = SPECIAL_IDS["<|end|>"]

# Characters that may occur in the alien string handed to the BPE
# tokenizer.  The PUA glyphs make every glyph explicit; punctuation stays
# ASCII so the font can draw its punctuation shapes.
TOKENIZER_ALPHABET = (
    [g.pua for g in GLYPHS]
    + list(" .,:!?-'")
    + [NEWLINE_PUA, "\n"]
)

_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")

_TRANSLATIONS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": "'",
        "\u201d": "'",
        "\u201e": "'",
        "\u201f": "'",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u202f": " ",
        "\u2009": " ",
        "\u00ad": "",
        "\"": "'",
        ";": ",",
        "\t": " ",
    }
)

# Characters replaced by words so their meaning is not silently lost.
_WORD_REPLACEMENTS = {
    "%": " percent ",
    "$": " dollars ",
    "&": " and ",
    "+": " plus ",
    "=": " equals ",
    "@": " at ",
    "#": " number ",
    "*": " ",
    "_": " ",
    "/": " ",
    "\\": " ",
    "|": " ",
    "(": " ",
    ")": " ",
    "[": " ",
    "]": " ",
    "{": " ",
    "}": " ",
    "<": " ",
    ">": " ",
    "~": " ",
    "^": " ",
    "`": " ",
}


def normalize_text(text: str) -> str:
    """Normalize arbitrary text into the dialect the font can express."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_TRANSLATIONS)
    for source, target in _WORD_REPLACEMENTS.items():
        text = text.replace(source, target)

    # Strip accents and other combining marks when possible.
    decomposed = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    text = text.casefold()

    cleaned: list[str] = []
    for ch in text:
        if ch == "\n":
            cleaned.append("\n")
        elif ch in SUPPORTED_CHARS:
            cleaned.append(ch)
        elif ch.isspace():
            cleaned.append(" ")
        else:
            # Unknown symbols become a word break, never a silent deletion
            # in the middle of a word.
            cleaned.append(" ")

    text = "".join(cleaned)
    text = _WHITESPACE_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def text_to_pua(text: str) -> str:
    """English text -> alien PUA glyph string (the model's input text).

    Also accepts already-alien (PUA) text so AI-to-AI messages can stay in
    the alien language end-to-end.
    """
    text = str(text)
    if is_alien_text(text):
        # Already alien: keep known glyphs/newline marker and supported punctuation.
        out: list[str] = []
        for ch in text:
            if ch in GLYPH_BY_PUA or ch == NEWLINE_PUA:
                out.append(ch)
            elif ch == "\n":
                out.append(NEWLINE_PUA)
            elif ch in PUNCTUATION:
                out.append(ch)
            # drop anything else (unknown/control chars)
        return "".join(out)

    text = normalize_text(text)
    if not text:
        return ""
    # Longest ligature first at every position, then one C-level translate
    # for the remaining letters, digits, spaces and newlines.
    text = _LIGATURE_RE.sub(lambda match: _LIGATURE_MAP[match.group(0)], text)
    return text.translate(_CHAR_MAP)


def pua_to_text(pua: str) -> str:
    """Alien PUA glyph string -> lowercase English transliteration."""
    out: list[str] = []
    for ch in pua:
        if ch == NEWLINE_PUA:
            out.append("\n")
        elif ch in GLYPH_BY_PUA:
            out.append(GLYPH_BY_PUA[ch].latin)
        elif ch in PUNCTUATION:
            out.append(ch)
        elif ch == "\n":
            out.append("\n")
        # A literal PUA outside the known range or an unsupported char is
        # dropped rather than rendered as a box.
    return "".join(out)


def pretty_english(text: str) -> str:
    """Capitalize sentence starts for readable English display."""
    text = text.strip()
    if not text:
        return text
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    text = re.sub(r"\bi\b", "I", text)
    return text


def display_alien(pua: str) -> str:
    """Text suitable for an HTML element using the AlienAlphabet font."""
    return pua.replace(NEWLINE_PUA, "\n")


def is_alien_text(text: str) -> bool:
    return any("\ue00b" <= ch <= "\ue050" or ch == NEWLINE_PUA for ch in text)


def count_glyphs(pua: str) -> int:
    return sum(1 for ch in pua if ch in GLYPH_BY_PUA)


def codec_signature() -> str:
    """Stable SHA-256 over the codec's identity and mapping."""
    payload = {
        "version": CODEC_VERSION,
        "glyphs": [(g.name, g.latin, g.codepoint) for g in GLYPHS],
        "punctuation": PUNCTUATION,
        "specials": SPECIALS,
        "newline": ord(NEWLINE_PUA),
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


CODEC_HASH = codec_signature()


def describe() -> str:
    return (
        f"{CODEC_VERSION}: {len(GLYPHS)} glyphs "
        f"({sum(1 for g in GLYPHS if len(g.latin) == 1 and g.latin.isalpha())} letters, "
        f"{sum(1 for g in GLYPHS if len(g.latin) > 1)} ligatures, "
        f"{sum(1 for g in GLYPHS if g.latin.isdigit())} digits) + "
        f"{len(PUNCTUATION)} punctuation | codec {CODEC_HASH[:12]}"
    )
