"""The six public v4 form targets, shared by training, scoring and generation."""

import hashlib
import unicodedata


_PAIR_INSTRUCTIONS = {
    "ABAB": "первая строка рифмуется с третьей, вторая с четвёртой",
    "AABB": "первая строка рифмуется со второй, третья с четвёртой",
    "ABBA": "первая строка рифмуется с четвёртой, вторая с третьей",
}
FORMS = tuple((metre, scheme) for metre in ("ямб", "хорей") for scheme in _PAIR_INSTRUCTIONS)


def validate_form(metre, scheme):
    if (metre, scheme) not in FORMS:
        raise ValueError(f"Unknown v4 form: {metre!r}, {scheme!r}")
    return metre, scheme


def render_request(topic, metre, scheme):
    validate_form(metre, scheme)
    instruction = f"Размер — {metre}. Схема — {scheme}: {_PAIR_INSTRUCTIONS[scheme]}."
    return f"{instruction}\nТема — {topic}" if topic else instruction


def _digest(text, seed):
    return hashlib.sha256(f"poetree-v4|{seed}|{text}".encode()).digest()


def choose_form(topic, seed):
    normalized = " ".join(unicodedata.normalize("NFC", topic).casefold().split())
    return FORMS[int.from_bytes(_digest(normalized, seed)[:8], "big") % len(FORMS)]


def assign_forms(rows, seed):
    """Freeze a balanced assignment independently of file order and model outputs."""
    ordered = sorted((row["id"] for row in rows), key=lambda key: _digest(key, seed))
    mapping = {key: FORMS[i % len(FORMS)] for i, key in enumerate(ordered)}
    return [dict(row, metre=mapping[row["id"]][0], scheme=mapping[row["id"]][1]) for row in rows]


def form_kwargs(rows):
    if not any("metre" in row or "scheme" in row for row in rows):
        return {}
    return {"forms": [validate_form(row.get("metre"), row.get("scheme")) for row in rows]}
