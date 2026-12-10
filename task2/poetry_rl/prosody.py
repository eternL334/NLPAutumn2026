"""Russian syllabo-tonic metre and approximate phonetic rhyme, independent of the judge."""

import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

VOWELS = frozenset("аеёиоуыэюя")
WORD = re.compile(r"[а-яё]+", re.I)
ACCENTED_WORD = re.compile(r"(?:\+?[а-яё])+", re.I)
CLITICS = frozenset(
    "а без бы б в ведь во до да же ж за и из иль к ко ли ль на над не ни но о об "
    "от по под при с со то у уж чрез что".split()
)
METRES = {"ямб": (2, 1), "хорей": (2, 0), "дактиль": (3, 0),
          "амфибрахий": (3, 1), "анапест": (3, 2)}
SCHEMES = {"AABB": ((0, 1), (2, 3)), "ABAB": ((0, 2), (1, 3)),
           "ABBA": ((0, 3), (1, 2))}


def clean_accents(text):
    # NFC preserves ё and й, including decomposed forms, while removing user-supplied stress.
    text = unicodedata.normalize("NFC", text)
    return text.translate(str.maketrans("", "", "+\u0300\u0301\u0302"))


def make_accentizer():
    from unittest.mock import patch

    import onnxruntime as ort
    from huggingface_hub import snapshot_download
    from ruaccent import RUAccent
    from ruaccent import session_helper

    model = "turbo3.1"
    workdir = snapshot_download(
        "ruaccent/accentuator", revision="b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855",
        allow_patterns=[
            "dictionary/accents.json.gz", "dictionary/yo_words.json.gz",
            "dictionary/yo_homographs.json.gz", "dictionary/omographs.json.gz",
            "nn/nn_accent/*", "nn/nn_yo_homograph_resolver/*",
            "nn/nn_stress_usage_predictor/*", f"nn/nn_omograph/{model}/*",
        ],
        ignore_patterns=["nn/nn_accent/big.onnx"],
    )

    def session_options():
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        return options

    engine = RUAccent()
    # RUAccent 1.6.0 has no thread-count argument; scope options to its four CPU sessions.
    with patch.object(session_helper, "SessionOptions", session_options):
        engine.load(omograph_model_size=model, use_dictionary=True, device="CPU", workdir=workdir)
    return _CachedAccentizer(engine)


class _CachedAccentizer:
    def __init__(self, engine):
        # A word-level cache would conflate homographs in different sentences.
        self.process_all = lru_cache(maxsize=2048)(engine.process_all)


@dataclass(frozen=True)
class Ending:
    word: str
    tail: tuple[str, ...]
    support: str
    posttonic: int


@dataclass(frozen=True)
class Line:
    stress: tuple[float | None, ...]
    ending: Ending | None


_DEVOICE = dict(zip("бвгджз", "пфктшс"))
_NUCLEI = {"а": "a", "я": "a", "о": "o", "ё": "o", "у": "u",
           "ю": "u", "ы": "y", "е": "e", "э": "e", "и": "i"}
_SOFT = frozenset("яёеюиь")
_HARD = frozenset("жшц")


def _nucleus(letter, stressed):
    if stressed:
        return _NUCLEI[letter]
    if letter in "аоя":
        return "a"
    if letter in "иеэ":
        return "i"
    return _NUCLEI[letter]


def _consonant(text, index):
    letter = text[index]
    following = text[index + 1:index + 2]
    base = _DEVOICE.get(letter, letter) if not following else letter
    soft = letter in "чщ" or (following in _SOFT and letter not in _HARD)
    return base + ("'" if soft else "")


def _ending(words, token_index, char_index):
    head = words[token_index]
    # Enclitics after the final lexical accent belong to the same rhyme tail.
    span = "".join(words[token_index:])
    syllables_after = sum(c in VOWELS for c in span[char_index + 1:])
    support = ""
    if char_index:
        prior = head[char_index - 1]
        if prior not in VOWELS and prior not in "ьъ":
            support = _consonant(head, char_index - 1)
    if not support and head[char_index] in "еёюя":
        support = "й"
    tail = []
    for i in range(char_index, len(span)):
        c = span[i]
        if c in VOWELS:
            if i > char_index and c in "еёюя" and (span[i-1] in VOWELS or span[i-1] in "ьъ"):
                tail.append("й")
            tail.append(_nucleus(c, i == char_index))
        elif c not in "ьъ":
            tail.append(_consonant(span, i))
    return Ending(head.replace("ё", "е"), tuple(tail), support, syllables_after)


def analyse_line(accented):
    tokens = ACCENTED_WORD.findall(accented.lower())
    words = [token.replace("+", "") for token in tokens]
    stress = []
    anchor = None
    for i, (token, word) in enumerate(zip(tokens, words)):
        vowels = [j for j, char in enumerate(word) if char in VOWELS]
        if not vowels:
            continue
        marked = {m.start() - n for n, m in enumerate(re.finditer(r"\+(?=[аеёиоуыэюя])", token))}
        if not marked and "ё" in word:
            marked = {word.index("ё")}
        if len(vowels) == 1:
            # Function words are usually unstressed, other monosyllables can lose stress in verse.
            weight = 0.1 if word in CLITICS else (1.0 if marked else 0.75)
            stress.append(weight)
            if word not in CLITICS:
                anchor = (i, vowels[0])
        else:
            stress.extend((float(j in marked) if marked else None) for j in vowels)
            if marked:
                anchor = (i, max(marked))
            else:
                # An unanalysed content word at the end cannot supply a reliable rhyme.
                anchor = None
    ending = _ending(words, *anchor) if anchor is not None else None
    return Line(tuple(stress), ending)


def _line_fit(line, period, phase, feet):
    if not line.stress:
        return 0.0
    beats = range(phase, phase + period * feet, period)
    weights = line.stress
    hit = sum(weights[i] or 0 for i in beats if i < len(weights))
    off = sum(weights[i] or 0 for i in range(len(weights)) if i not in beats)
    miss = feet - hit
    precision = (2 * hit) / (2 * hit + 2 * off + miss)
    last = beats[-1]
    # Masculine, feminine and dactylic cadences may alternate.
    excess = max(last + 1 - len(weights), len(weights) - (last + 3), 0)
    coverage = sum(w is not None for w in weights) / len(weights)
    return precision * math.exp(-excess / 3) * coverage


def score_metre(lines, target=None):
    if not lines:
        return 0., {"metre": None, "feet": [], "line_fit": []}
    best, choice = -1., {}
    candidates = METRES if target is None else {target: METRES[target]}
    for name, (period, phase) in candidates.items():
        parity = [{}, {}]
        for j, group in enumerate((lines[::2], lines[1::2])):
            for feet in range(2, 8):
                parity[j][feet] = sum(_line_fit(line, period, phase, feet) for line in group)
        for odd, even in product(range(2, 8), repeat=2):
            if abs(odd - even) > 1:
                continue
            score = (parity[0][odd] + parity[1][even]) / len(lines)
            if score > best:
                best, choice = score, {"metre": name, "feet": [odd, even]}
    period, phase = METRES[choice["metre"]]
    choice["line_fit"] = [_line_fit(line, period, phase, choice["feet"][i % 2])
                          for i, line in enumerate(lines)]
    return best, choice


def _distance(left, right):
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        row = [i]
        for j, b in enumerate(right, 1):
            # A softness-only mismatch is an approximate rather than an exact rhyme.
            cost = 0 if a == b else (0.45 if a.rstrip("'") == b.rstrip("'") else 1)
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j-1] + cost))
        previous = row
    return previous[-1]


def rhyme_pair(a, b):
    if not a or not b or a.word == b.word or a.posttonic != b.posttonic:
        return 0.0
    if a.tail[0] != b.tail[0]:
        return 0.0
    support = bool(a.support) and a.support == b.support
    longest = max(len(a.tail), len(b.tail)) - 1
    if not longest:
        return 0.95 if support else 0.30
    similarity = 1 - _distance(a.tail[1:], b.tail[1:]) / longest
    return (0.08 + 0.92 * similarity**1.5) * (1 if support else 0.92)


def score_rhyme(lines, target=None):
    scores, schemes, pair_details = [], [], []
    for start in range(0, len(lines), 4):
        endings = [line.ending for line in lines[start:start+4]]
        endings += [None] * (4 - len(endings))
        pair = {(i, j): rhyme_pair(endings[i], endings[j]) for i in range(4) for j in range(i+1, 4)}
        fit = {name: sum(pair[p] for p in pairs) / 2 for name, pairs in SCHEMES.items()}
        scheme = target or max(fit, key=fit.get)
        best = fit[scheme]
        # An indistinguishable second pairing signals a monorhyme, not two rhyme families.
        runner_up = max(value for name, value in fit.items() if name != scheme)
        scores.append(best * (1 - 0.15 * runner_up))
        schemes.append(scheme if best or target else None)
        pair_details.append([{"lines": [start + i + 1, start + j + 1], "score": pair[i, j]}
                             for i, j in SCHEMES[scheme] if target or start + j < len(lines)])
    return (sum(scores) / len(scores) if scores else 0.0), schemes, pair_details


def analyse(poem, accentizer, *, target=None):
    if target is not None:
        from .forms import validate_form
        validate_form(*target)
    clean = clean_accents(poem)
    lines = [line for line in clean.splitlines() if line.strip()]
    if not lines or not any(c.lower() in VOWELS for c in clean):
        return 0., 0., 0., {"metre": None, "feet": [], "line_fit": [], "schemes": [],
                            "line_count": len(lines), "accented_lines": [], "rhyme_pairs": [], "syllables": []}
    accented = accentizer.process_all("\n".join(lines))
    annotated = [line for line in accented.splitlines() if line.strip()]
    if len(annotated) != len(lines):
        annotated = [accentizer.process_all(line).strip() for line in lines]
    scanned = [analyse_line(line) for line in annotated]
    meter, details = score_metre(scanned, target[0] if target else None)
    rhyme, schemes, pairs = score_rhyme(scanned, target[1] if target else None)
    allowed_lengths = (4,) if target else (4, 8, 12)
    distance = min(abs(len(lines) - expected) for expected in allowed_lengths)
    details.update(schemes=schemes, rhyme_pairs=pairs, accented_lines=annotated,
                   line_count=len(lines), syllables=[len(s.stress) for s in scanned])
    return meter, rhyme, 4 / (4 + distance), details
