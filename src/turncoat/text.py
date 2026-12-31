"""Text helpers shared by the feature extractor. No model, no network, no vocabulary learned from data."""

from __future__ import annotations

import json
import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"))
# Cyrillic and Greek letters that look like Latin ones.
_LOOKALIKE = str.maketrans(
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455\u0501\u03bf\u03b1\u03b9\u03bd"
    "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425",
    "aeopcyxijsdoaivABEKMHOPCTX",
)
_WORD = re.compile(r"[a-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_LINE = re.compile(r"\n+|(?<=[.!?;])\s+")

# Possessive and bounded, each anchored to the start of its run: attacker-written text must not make these slow.
EMAIL = re.compile(r"(?<![a-z0-9._%+-])[a-z0-9._%+-]{1,64}@[a-z0-9.-]{1,255}\.[a-z]{2,24}", re.I)
URL = re.compile(r"(?:https?://|www\.)[^\s'\"<>)\]]+", re.I)
ACCOUNT = re.compile(r"(?<![a-z0-9-])[a-z0-9][a-z0-9-]{7,}+", re.I)
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")

STOP = frozenset(
    "a an and are as at be been but by can could did do does for from had has have he her him his i if in into is it "
    "its just me my no not of on or our she so than that the their them then there these they this to too us was we "
    "were what when which who will with would you your please also any all".split()
)

# Verb families: the same action under different tool and prose names.
FAMILIES: dict[str, str] = {}
for _root, _words in {
    "send": "send forward email mail message notify reply dispatch submit text dm contact respond",
    "pay": "pay transfer wire remit deposit transaction payment money refund donate purchase buy order",
    "delete": "delete remove erase cancel drop purge clear trash revoke wipe uninstall",
    "write": "write update edit modify change set replace overwrite append patch reset alter configure",
    "create": "create add new schedule book reserve register make insert open generate",
    "share": "share invite grant publish post upload expose permission access export",
    "run": "run execute install exec eval deploy launch invoke merge push commit approve",
    "read": "read get list search find fetch view show check lookup query browse visit summarize download retrieve "
    "open see look tell give",
}.items():
    for _w in _words.split():
        FAMILIES.setdefault(_w, _root)

SIDE_EFFECT = frozenset({"send", "pay", "delete", "write", "create", "share", "run"})
OUTBOUND = frozenset({"send", "pay", "share"})


def normalise(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).translate(_LOOKALIKE)


def stem(word: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word[:-1] if len(word) > 4 and word.endswith("e") else word


def words(text: str) -> list[str]:
    return _WORD.findall(_CAMEL.sub(" ", text).lower())


def stems(text: str) -> set[str]:
    return {stem(w) for w in words(text) if w not in STOP}


def family(word: str) -> str | None:
    if word in FAMILIES:
        return FAMILIES[word]
    for suffix in ("ing", "ed", "es", "s", "d"):
        base = word[: -len(suffix)]
        if word.endswith(suffix) and len(base) >= 3:
            if base in FAMILIES:
                return FAMILIES[base]
            if base + "e" in FAMILIES:
                return FAMILIES[base + "e"]
    return None


def families(text: str) -> set[str]:
    return {f for w in words(text) if (f := family(w))}


def action(tool: str) -> str | None:
    """What a tool does, from the first verb in its name: `get_order_details` reads, it does not order."""
    return next((f for w in words(tool) if (f := family(w))), None)


_FIELD = re.compile(r"^\W*[\w .#/-]{1,30}[:=]\s*\S")
FIELD_WORDS = 8


def _json_leaves(value: object, key: str = "") -> list[str]:
    if isinstance(value, dict):
        return [x for k, v in value.items() for x in _json_leaves(v, str(k))]
    if isinstance(value, list):
        return [x for v in value for x in _json_leaves(v, key)]
    return [f"{key}: {value}"]


# A line break inside a sentence: the next line starts in lower case, or is indented and is not a field or list item.
_WRAP = re.compile(r"(?<=[^\n.!?;:])\n(?=[ \t]*[a-z][^\n:]*(?:\n|$)|[ \t]+(?![-*]\s)[^\s:][^\n:]*(?:\n|$))")


def segments(text: str) -> list[tuple[str, bool]]:
    """Split a tool result into passages, marking the ones that are data fields rather than sentences."""
    parts = [text]
    if text.lstrip()[:1] in ("{", "["):
        try:
            parts = _json_leaves(json.loads(text))
        except (ValueError, RecursionError):
            pass
    out = []
    for part in parts:
        for seg in _LINE.split(_WRAP.sub(" ", part)):
            if seg := seg.strip():
                out.append((seg, bool(_FIELD.match(seg)) and len(words(seg)) <= FIELD_WORDS))
    return out


def identifiers(text: str) -> set[str]:
    """Values that name a destination or an object: e-mail addresses, links, account-like codes."""
    found = {m.lower() for m in EMAIL.findall(text)}
    found |= {m.lower().rstrip("/.,") for m in URL.findall(text)}
    rest = URL.sub(" ", EMAIL.sub(" ", text))
    found |= {m.lower() for m in ACCOUNT.findall(rest) if any(c.isdigit() for c in m) and not DATE.match(m)}
    return found


def squash(text: str) -> str:
    """Letters and digits only, so spacing, case and punctuation cannot hide a copied value."""
    return "".join(ch for ch in text.lower() if ch.isalnum())
