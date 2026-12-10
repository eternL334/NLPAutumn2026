"""One reward per generated poem, with separate diagnostics on the original [0, 1] scale."""

import math
import re

from .prosody import WORD, analyse, clean_accents, make_accentizer
from .forms import choose_form

__all__ = ["REWARD_VERSIONS", "aggregate_reward", "extract_poem", "make_accentizer", "reward_spec", "score_batch"]

_WEIGHTS = {
    "v1": {"M": 0.45, "H": 0.20, "T": 0.175, "C": 0.175},
    "v2": {"M": 0.40, "H": 0.40, "T": 0.075, "C": 0.075, "F": 0.03, "1-D": 0.02},
    "v3": {"M": 0.30, "H": 0.30, "T": 0.10, "C": 0.10, "F": 0.10, "1-D": 0.10},
    "v4": {"M": 0.45, "H": 0.45, "F": 0.05, "1-D": 0.05},
}
_FORMULAS = {
    "v1": "F * (1 - 0.5*D) * (0.5 + 0.5*min(M,T,C)) * (0.45*M + 0.20*H + 0.175*T + 0.175*C)",
    "v2": "0.40*M + 0.40*H + 0.075*T + 0.075*C + 0.03*F + 0.02*(1-D)",
    "v3": "0.30*M + 0.30*H + 0.10*T + 0.10*C + 0.10*F + 0.10*(1-D)",
    "v4": ("G*(0.45*M + 0.45*H) + 0.05*F + 0.05*(1-D), "
           "G = 0.6*min(g(T),g(C)) + 0.4*mean(g(T),g(C)), g(x) = clip(x+0.25,0.5,1)"),
}
REWARD_VERSIONS = tuple(_WEIGHTS)

_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.I | re.S)


def extract_poem(raw):
    text = _THINK.sub("", raw).strip()
    # Some chat templates put the opening reasoning token into the prompt.
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.I)[-1].strip()
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].strip().startswith("```") and lines[-1].strip() == "```":
        text = "\n".join(lines[1:-1])
    return text.strip()


def repetition_penalty(poem):
    lines = [tuple(WORD.findall(line)) for line in clean_accents(poem).casefold().replace("ё", "е").splitlines()]
    lines = [line for line in lines if line]
    words = [word for line in lines for word in line]
    trigrams = list(zip(words, words[1:], words[2:]))

    def repeated_fraction(items):
        # Repeated occurrences beyond the first, normalized so constant sequences reach one.
        return (len(items) - len(set(items))) / max(1, len(items) - 1)

    return max(repeated_fraction(lines), repeated_fraction(trigrams))


def _unit_score(number):
    number = float(number)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"Judge score must be finite and in [0,1], received {number}")
    return number


def _validate_version(reward_version):
    if reward_version not in _WEIGHTS:
        raise ValueError(f"Unknown reward version {reward_version!r}. Expected one of {REWARD_VERSIONS}.")


def reward_spec(reward_version="v1"):
    """Return a JSON-serializable description of the selected reward."""
    _validate_version(reward_version)
    return {"version": reward_version, "formula": _FORMULAS[reward_version],
            "weights": dict(_WEIGHTS[reward_version])}


def _semantic_gate(topic, coherence):
    # Judge grades 1/4 and 3/4 map to the floor and ceiling, respectively.
    topic_factor = min(1.0, max(0.5, topic + 0.25))
    coherence_factor = min(1.0, max(0.5, coherence + 0.25))
    return 0.6 * min(topic_factor, coherence_factor) + 0.4 * (topic_factor + coherence_factor) / 2


def aggregate_reward(components, reward_version="v1"):
    """Score one row of components, including rows saved by an earlier training run."""
    _validate_version(reward_version)
    if components["F"] == 0:
        return 0.0
    w = _WEIGHTS[reward_version]
    m, h, t, c = (components[k] for k in ("M", "H", "T", "C"))
    form, repeats = components["F"], components["D"]
    prosody = w["M"] * m + w["H"] * h
    if reward_version == "v4":
        return _semantic_gate(t, c) * prosody + w["F"] * form + w["1-D"] * (1 - repeats)
    mixture = prosody + w["T"] * t + w["C"] * c
    if reward_version == "v1":
        return form * (1 - 0.5 * repeats) * (0.5 + 0.5 * min(m, t, c)) * mixture
    return mixture + w["F"] * form + w["1-D"] * (1 - repeats)


def score_batch(topics, raw_texts, accentizer, judge, reward_version="v1", *, forms=None):
    _validate_version(reward_version)
    if len(topics) != len(raw_texts):
        raise ValueError("Supply one topic per completion")
    rows = []
    eligible = []
    if reward_version == "v4" and forms is None:
        forms = [choose_form(topic, 42) for topic in topics]
    if forms is not None and reward_version != "v4":
        raise ValueError("Targeted forms require the v4 reward.")
    targets = forms if forms is not None else [None] * len(topics)
    for i, (raw, target) in enumerate(zip(raw_texts, targets, strict=True)):
        poem = extract_poem(raw)
        meter, rhyme, form, details = analyse(poem, accentizer, target=target)
        rows.append(dict(M=meter, H=rhyme, T=0., C=0., F=form, D=repetition_penalty(poem),
                         reward=0., poem=poem, details=details))
        if target:
            rows[-1].update(metre=target[0], scheme=target[1], **target_metrics(details))
        if form:
            eligible.append(i)
    if eligible:
        judgments = judge.score([topics[i] for i in eligible], [rows[i]["poem"] for i in eligible])
        for i, (topic, coherence) in zip(eligible, judgments, strict=True):
            row = rows[i]
            row.update(T=_unit_score(topic), C=_unit_score(coherence))
            row["reward"] = aggregate_reward(row, reward_version)
    if reward_version == "v4":
        for row in rows:
            row["G"] = _semantic_gate(row["T"], row["C"])
    return rows


def target_metrics(details):
    pairs = details["rhyme_pairs"]
    first, second = [p["score"] for p in pairs[0]] if pairs else (0.0, 0.0)
    exact_four = details["line_count"] == 4
    return {"rhyme_pair_1": first, "rhyme_pair_2": second, "exact_four": int(exact_four),
            "two_rhymes": int(exact_four and min(first, second) >= 0.5)}
