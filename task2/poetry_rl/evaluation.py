"""Paired, replayable evaluation of the base and trained poetry policies."""

from collections import defaultdict
from contextlib import contextmanager
import fcntl
import gc
import hashlib
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
import json
from pathlib import Path
import random
import re
from statistics import mean

from .data import load_split, validate_splits
from .forms import assign_forms, form_kwargs
from .judge import JUDGE_ID, JUDGE_REVISION, RUBRICS, load_judge
from .models import GENERATION, experiment_settings, generate, load_generator, model_revision
from .prosody import analyse, clean_accents, make_accentizer
from .reward import extract_poem, reward_spec, score_batch, target_metrics
from .training import _fsync_path

SEEDS = (42, 73, 137, 2026)
METRICS = ("reward", "M", "H", "T", "C", "F", "D", "lines")
POLICIES = ("base", "adapter")
BATCH = 4
BOOTSTRAP_ROUNDS = 2000
FORM_METRICS = ("exact_four", "two_rhymes", "rhyme_pair_1", "rhyme_pair_2", "G")


def _write(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    _fsync_path(tmp)
    tmp.replace(path)
    _fsync_path(path.parent)


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def _write_rows(path, rows):
    _write(path, "".join(_json(row) + "\n" for row in rows))


def _read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@contextmanager
def _lock(directory):
    with (directory / ".eval.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another evaluation is writing to {directory}") from exc
        yield


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _adapter_digest(adapter):
    files = [adapter / "adapter_config.json", *sorted(adapter.glob("adapter_model.*"))]
    if len(files) < 2 or not all(f.is_file() for f in files):
        raise ValueError(f"Expected local PEFT adapter weights and adapter_config.json in {adapter}")
    return {file.name: _digest(file) for file in files}


def _manifest(split, adapter, data_dir, items, seeds, model_id, reward_version, system_prompt,
              generation_kwargs=None):
    dependencies = {}
    for package in ("torch", "peft", "transformers", "ruaccent", "bitsandbytes", "onnxruntime"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    return {
        "split": split, "split_sha256": _digest(data_dir / f"{split}.jsonl"),
        "ids": [row["id"] for row in items], "seeds": seeds,
        "generator": model_id, "generator_revision": model_revision(model_id),
        "reward": reward_spec(reward_version),
        "system": system_prompt, "generation": GENERATION | (generation_kwargs or {}),
        "adapter_sha256": _adapter_digest(adapter),
        "judge": JUDGE_ID, "judge_revision": JUDGE_REVISION, "rubrics": RUBRICS,
        "dependencies": dependencies,
        "implementation_sha256": {
            name: _digest(Path(__file__).with_name(name))
            for name in ("evaluation.py", "models.py", "prosody.py", "judge.py", "reward.py", "data.py",
                         *(("forms.py",) if reward_version == "v4" else ()))
        },
    }


def _balanced(items, limit=None):
    """Round robin over families; use every family before sampling any family twice."""
    by_family = defaultdict(list)
    for row in items:
        by_family[row["family"]].append(row)
    result = []
    for i in range(max(map(len, by_family.values()))):
        result.extend(rows[i] for rows in by_family.values() if len(rows) > i)
    return result[:limit]


def _release_memory():
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _key(row):
    return row["policy"], row["id"], row["seed"]


def _from_cache(path, expected, required):
    rows = {}
    for row in _read_rows(path):
        key = _key(row)
        if key in rows or key not in expected or not all(field in row for field in required):
            raise ValueError(f"Invalid cached record in {path}: {key}")
        if any(row[k] != expected[key][k] for k in expected[key]):
            raise ValueError(f"Cached metadata differs in {path}: {key}")
        rows[key] = row
    return rows


def _run_generation(directory, adapter, model_id, expected, system_prompt):
    return _generate_policies(directory, {"base": None, "adapter": adapter}, model_id, expected, system_prompt)


def _generate_policies(directory, adapters, model_id, expected, system_prompt, generation_kwargs=None):
    path = directory / "raw.jsonl"
    cached = _from_cache(path, expected, ("raw",))
    for policy, adapter_path in adapters.items():
        missing = [key for key in expected if key[0] == policy and key not in cached]
        if not missing:
            continue
        model = load_generator(adapter_path, model_id=model_id, system_prompt=system_prompt)
        try:
            for start in range(0, len(missing), BATCH):
                keys = missing[start:start + BATCH]
                rows = [expected[k] for k in keys]
                answers = generate(model, [r["topic"] for r in rows], [r["seed"] for r in rows],
                                   **form_kwargs(rows), generation_kwargs=generation_kwargs)
                for key, row, answer in zip(keys, rows, answers, strict=True):
                    cached[key] = {**row, "raw": answer}
                _write_rows(path, cached.values())
        finally:
            del model
            _release_memory()
    return cached


def _run_scoring(directory, raw, expected, reward_version):
    path = directory / "generations.jsonl"
    cached = _from_cache(path, expected, ("poem", "raw", *METRICS,
                                        *(FORM_METRICS if reward_version == "v4" else ())))
    missing = [key for key in expected if key not in cached]
    if missing:
        accentizer, judge = make_accentizer(), load_judge()
        try:
            for start in range(0, len(missing), BATCH):
                keys = missing[start:start + BATCH]
                rows = [raw[k] for k in keys]
                scores = score_batch([r["topic"] for r in rows], [r["raw"] for r in rows],
                                     accentizer, judge, reward_version=reward_version, **form_kwargs(rows))
                for key, row, score in zip(keys, rows, scores, strict=True):
                    line_count = sum(bool(line.strip()) for line in score["poem"].splitlines())
                    cached[key] = {**row, **score, "lines": line_count}
                _write_rows(path, cached.values())
        finally:
            del accentizer, judge
            _release_memory()
    return [cached[k] for k in expected]


def _words(text):
    return re.findall(r"[а-яa-z0-9]+", clean_accents(text).casefold().replace("ё", "е"))


def _diversity(poems):
    texts = [tuple(_words(poem)) for poem in poems]
    unique = len({text for text in texts if text}) / len(texts)
    grams = [set(zip(tokens, tokens[1:])) for tokens in texts]
    distances, similar = [], []
    for i, j in combinations(range(len(texts)), 2):
        if not texts[i] or not texts[j]:
            # Empty completions earn no credit for diversity and cannot be near-duplicate poems.
            distances.append(0.0)
            similar.append(False)
            continue
        a, b = grams[i], grams[j]
        similarity = len(a & b) / len(a | b) if a or b else float(texts[i] == texts[j])
        distances.append(1 - similarity)
        similar.append(similarity >= 0.8)
    return {"unique_poems": unique, "bigram_distance": mean(distances) if distances else None,
            "near_duplicate_pairs": mean(similar) if similar else None}


def _summarize(rows, split, seeds, policy_pair=POLICIES, extra_metrics=()):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["policy"], row["family"], row["id"])].append(row)
    per_topic = {}
    for key, samples in grouped.items():
        scores = {metric: mean(r[metric] for r in samples) for metric in (*METRICS, *extra_metrics)}
        per_topic[key] = {**scores, **_diversity([r["poem"] for r in samples])}
    metrics = [*METRICS, *extra_metrics, "unique_poems"]
    if len(seeds) > 1:
        metrics.extend(("bigram_distance", "near_duplicate_pairs"))
    summary = {"split": split, "seeds": seeds, "topics": len(grouped) // 2, "generations": len(rows)}
    policies = {}
    for policy in policy_pair:
        values = [v for k, v in per_topic.items() if k[0] == policy]
        policy_rows = [r for r in rows if r["policy"] == policy]
        lines = [tuple(_words(line)) for r in policy_rows for line in r["poem"].splitlines() if _words(line)]
        poems = [tuple(_words(r["poem"])) for r in policy_rows]
        policies[policy] = {
            **{metric: mean(v[metric] for v in values) for metric in metrics},
            "corpus_unique_poems": len({p for p in poems if p}) / len(poems),
            "corpus_duplicate_lines": 1 - len(set(lines)) / len(lines) if lines else None,
            "empty_poems": sum(not p for p in poems),
            "line_count_histogram": {
                **{str(n): sum(r["lines"] == n for r in policy_rows) for n in (4, 8, 12)},
                "other": sum(r["lines"] not in (4, 8, 12) for r in policy_rows),
            },
        }
    differences = defaultdict(list)
    for policy, family, topic_id in per_topic:
        if policy == policy_pair[0]:
            base, adapted = [per_topic[(which, family, topic_id)] for which in policy_pair]
            differences[family].append([adapted[k] - base[k] for k in metrics])
    family_values = [[sum(col) for col in zip(*values)] for values in differences.values()]
    family_sizes = list(map(len, differences.values()))
    rng = random.Random(42)
    distribution = {key: [] for key in metrics}
    if len(family_sizes) > 1:
        for _ in range(BOOTSTRAP_ROUNDS):
            sample = rng.choices(range(len(family_sizes)), k=len(family_sizes))
            n = sum(family_sizes[i] for i in sample)
            for column, metric in enumerate(metrics):
                distribution[metric].append(sum(family_values[i][column] for i in sample) / n)
    paired = {}
    for metric, samples in distribution.items():
        samples.sort()
        interval = [samples[int((len(samples)-1) * q)] for q in (0.025, 0.975)] if samples else None
        paired[metric] = {"delta": policies[policy_pair[1]][metric] - policies[policy_pair[0]][metric], "ci95": interval}
    return {**summary, "families": len(family_sizes), "means": policies, "paired": paired,
            "bootstrap_unit": "family", "bootstrap_rounds": BOOTSTRAP_ROUNDS, "bootstrap_seed": 42}


def _blind(directory, items, seeds, rows):
    # Draw one paired seed per topic, balanced across families, without selecting poems by score.
    rng = random.Random(917)
    shuffled = list(items)
    rng.shuffle(shuffled)
    index = {_key(r): r["poem"] for r in rows}
    pairs, key = [], []
    for i, item in enumerate(_balanced(shuffled, min(24, len(items)))):
        seed = rng.choice(seeds)
        order = list(POLICIES)
        rng.shuffle(order)
        pair_id = f"pair-{i+1:02d}"
        pairs.append({"pair_id": pair_id, "topic": item["topic"],
                      **{side: index[(p, item["id"], seed)] for side, p in zip(("A", "B"), order)}})
        key.append({"pair_id": pair_id, "id": item["id"], "seed": seed, "A": order[0], "B": order[1]})
    _write_rows(directory / "blind.jsonl", pairs)
    _write_rows(directory / "blind_key.jsonl", key)
    _write(directory / "blind_instructions.md", """# Слепое сравнение стихотворений

Откройте `blind.jsonl`. Для каждой темы прочитайте оба варианта вслух.
Обратите внимание на естественность ударений, ритм, созвучия в конце строк,
связность образов и развитие заданной темы. Выберите более удачное стихотворение.
При равноценном впечатлении укажите ничью. Если обе версии пусты, это тоже ничья.

Запишите для каждой пары `pair_id`, решение (`A`, `B` или `tie`) и краткое обоснование.
Ключ соответствия открывают после фиксации всех решений.
""")


def _evaluation_inputs(split, data_dir, limit, seeds, *, target_forms=False):
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation accepts validation and test splits")
    seeds = list(SEEDS if seeds is None else seeds)
    if not seeds or len(set(seeds)) != len(seeds) or not all(type(s) is int and s >= 0 for s in seeds):
        raise ValueError("Specify unique nonnegative integer seeds")
    data_dir = Path(data_dir)
    validate_splits(data_dir)
    all_items = load_split(data_dir, split)
    if target_forms and not form_kwargs(all_items):
        all_items = assign_forms(all_items, 42)
    if limit is not None and not 1 <= limit <= len(all_items):
        raise ValueError(f"Choose between 1 and {len(all_items)} topics")
    return _balanced(all_items, limit), seeds


def _expected_rows(policies, items, seeds):
    expected = {}
    for policy in policies:
        for item in items:
            for seed in seeds:
                entry = {**item, "policy": policy, "seed": seed}
                expected[_key(entry)] = entry
    return expected


def _check_manifest(directory, manifest):
    path = directory / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"The model, code, dataset, or settings changed. Choose a new output directory: {directory}")
    if not path.exists() and any((directory / f).exists() for f in ("raw.jsonl", "generations.jsonl")):
        raise ValueError(f"Cached generations in {directory} have no matching manifest")
    _write(path, _json(manifest) + "\n")


def evaluate(split, adapter, output_dir, data_dir, limit=None, seeds=None):
    """Generate, score and summarize paired poems. Existing matching records resume on retry."""
    adapter, directory = Path(adapter), Path(output_dir)
    model_id, reward_version, system_prompt = experiment_settings(adapter)
    items, seeds = _evaluation_inputs(split, data_dir, limit, seeds, target_forms=reward_version == "v4")
    manifest = _manifest(split, adapter, Path(data_dir), items, seeds, model_id, reward_version, system_prompt)
    expected = _expected_rows(POLICIES, items, seeds)
    directory.mkdir(parents=True, exist_ok=True)
    with _lock(directory):
        _check_manifest(directory, manifest)
        raw = _run_generation(directory, adapter, model_id, expected, system_prompt)
        rows = _run_scoring(directory, raw, expected, reward_version)
        summary = _summarize(rows, split, seeds, extra_metrics=FORM_METRICS if reward_version == "v4" else ())
        if reward_version == "v4":
            summary["by_form"] = _form_breakdown(rows)
        _blind(directory, items, seeds, rows)
        _write(directory / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"{split}: {summary['generations']} generations; reward Δ={summary['paired']['reward']['delta']:+.4f}")
        return summary

PIPELINE_COMPARISONS = (("base", "sft"), ("sft", "grpo"))
PIPELINE_METRICS = ("foreign_letters", "perfect_format", "copied_train_poem", "copied_train_line",
                    "train_line_fraction")


def _copy_lines(text):
    # Literal comparisons preserve spelling, case and punctuation, ignoring only whitespace.
    return tuple(" ".join(line.split()) for line in text.splitlines() if line.strip())


def _annotate_pipeline(rows, training_poems):
    poems = {_copy_lines(poem) for poem in training_poems}
    poems.discard(())
    if not poems:
        raise ValueError("An SFT training corpus with poems is required for copy checks.")
    training_lines = {line for poem in poems for line in poem}
    for row in rows:
        lines = _copy_lines(row["poem"])
        copied = sum(line in training_lines for line in lines)
        foreign = any(c.isalpha() and c.casefold() not in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя" for c in row["poem"])
        row.update(foreign_letters=int(foreign), perfect_format=int(row["F"] == 1),
                   copied_train_poem=int(lines in poems), copied_train_line=int(copied > 0),
                   train_line_fraction=copied / len(lines) if lines else 0.0)


def _pipeline_blind(directory, items, seeds, rows):
    index = {_key(r): r["poem"] for r in rows}
    keys = []
    rng = random.Random(917)
    for packet, (before, after) in enumerate(PIPELINE_COMPARISONS, start=1):
        inputs = [(item, seed) for item in items for seed in seeds]
        rng.shuffle(inputs)
        sides = ([False, True] * len(inputs))[:len(inputs)]
        rng.shuffle(sides)
        public = []
        for (item, seed), flip in zip(inputs, sides, strict=True):
            left, right = (after, before) if flip else (before, after)
            a, b = [index[(policy, item["id"], seed)] for policy in (left, right)]
            # Include the actual poems so decisions from a different run cannot be imported.
            identity = _json([before, after, item["id"], seed, left, a, b])
            pair_id = hashlib.sha256(identity.encode()).hexdigest()[:20]
            public.append({"pair_id": pair_id, "topic": item["topic"], "A": a, "B": b})
            if "metre" in item:
                public[-1].update(metre=item["metre"], scheme=item["scheme"])
            keys.append({"pair_id": pair_id, "id": item["id"], "seed": seed, "A": left,
                         "B": right, "contrast": f"{after}_minus_{before}", "identical": a == b})
        _write_rows(directory / f"blind-{packet}.jsonl", public)
    _write_rows(directory / "blind_key.jsonl", keys)
    _write(directory / "blind_instructions.md", """# Редакторская оценка

Дайте пакеты `blind-1.jsonl` и `blind-2.jsonl` разным читателям. Ключ `blind_key.jsonl` открывают после фиксации решений. Сопоставьте оба стиха с темой, прочитайте их вслух и отдельно оцените каждую версию.

- 0 — содержание распадается или серьёзные ошибки языка мешают чтению.
- 1 — понятный черновик по теме, требующий существенной правки.
- 2 — готовый связный стих с естественной русской речью, ритмом и рифмой.

Для каждой пары запишите одну строку JSON с полями `pair_id`, `winner` (A, B или tie), `score_A`, `score_B` (целые числа от 0 до 2) и `reason` (краткое обоснование). При одинаковых текстах поставьте одинаковые баллы и ничью. Соберите оба пакета решений в один JSONL и вызовите `python -m poetry_rl pipeline-review КАТАЛОГ_ОЦЕНКИ РЕШЕНИЯ.jsonl`.
""")


def evaluate_pipeline(split, sft_adapter, grpo_adapter, output_dir, data_dir, sft_train_file,
                      limit=None, seeds=None, *, generation_kwargs=None):
    """Evaluate the same (topic, seed) triples, sharing generations across both comparisons."""
    sft, grpo, directory = map(Path, (sft_adapter, grpo_adapter, output_dir))
    corpora = [Path(sft_train_file)] if isinstance(sft_train_file, (str, Path)) else list(map(Path, sft_train_file))
    settings = experiment_settings(sft)
    if experiment_settings(grpo) != settings:
        raise ValueError("SFT and GRPO must use the same generator, reward and system prompt.")
    model_id, reward_version, prompt = settings
    items, seeds = _evaluation_inputs(split, data_dir, limit, (42, 73) if seeds is None else seeds,
                                      target_forms=reward_version == "v4")
    adapters = {"base": None, "sft": sft, "grpo": grpo}
    manifest = _manifest(split, grpo, Path(data_dir), items, seeds, *settings, generation_kwargs=generation_kwargs)
    manifest["policies"] = list(adapters)
    manifest["adapter_sha256"] = {
        "grpo": manifest["adapter_sha256"],
        "sft": _adapter_digest(sft),
    }
    hashes = [_digest(corpus) for corpus in corpora]
    manifest["sft_training_file_sha256"] = hashes[0] if len(hashes) == 1 else hashes
    for package in ("fla-core", "causal-conv1d"):
        try:
            manifest["dependencies"][package] = version(package)
        except PackageNotFoundError:
            manifest["dependencies"][package] = None

    training_poems = [r["poem"] for corpus in corpora for r in _read_rows(corpus)]
    expected = _expected_rows(adapters, items, seeds)
    directory.mkdir(parents=True, exist_ok=True)
    with _lock(directory):
        _check_manifest(directory, manifest)
        raw = _generate_policies(directory, adapters, model_id, expected, prompt, generation_kwargs)
        rows = _run_scoring(directory, raw, expected, reward_version)
        _annotate_pipeline(rows, training_poems)
        _write_rows(directory / "generations.jsonl", rows)
        summary = {"means": {}, "paired": {}}
        for before, after in PIPELINE_COMPARISONS:
            pair_rows = [r for r in rows if r["policy"] in (before, after)]
            extra = PIPELINE_METRICS + (FORM_METRICS if reward_version == "v4" else ())
            report = _summarize(pair_rows, split, seeds, (before, after), extra)
            summary["paired"][f"{after}_minus_{before}"] = report.pop("paired")
            summary["means"].update(report.pop("means"))
            summary.update(report)
        summary["generations"] = len(rows)
        if reward_version == "v4":
            summary["by_form"] = _form_breakdown(rows)
        _pipeline_blind(directory, items, seeds, rows)
        _write(directory / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        return summary


def _form_breakdown(rows):
    report = {}
    for field in ("metre", "scheme"):
        groups = defaultdict(list)
        for row in rows:
            groups[(row["policy"], row[field])].append(row)
        for (policy, value), group in groups.items():
            metrics = {k: mean(r[k] for r in group) for k in ("reward", "M", "H", "T", "C", *FORM_METRICS)}
            report.setdefault(policy, {}).setdefault(field, {})[value] = {"n": len(group), **metrics}
    return report


def diagnose_sft(adapter_dir, topics, output_file, seed):
    """Measure validation pass@4 before RL, with the same four-line/pair rule as evaluation."""
    output_file = Path(output_file)
    directory = output_file.parent / "diagnostic-generations"
    directory.mkdir(parents=True, exist_ok=True)
    model_id, reward_version, prompt = experiment_settings(adapter_dir)
    if reward_version != "v4" or not form_kwargs(topics):
        raise ValueError("The thematic SFT diagnostic requires a v4 adapter and assigned forms.")
    seeds = [seed + i for i in range(4)]
    expected = _expected_rows(["sft"], topics, seeds)
    manifest = {"adapter": _adapter_digest(Path(adapter_dir)), "system": prompt, "topics": topics,
                "seeds": seeds, "generation": GENERATION}
    with _lock(directory):
        _check_manifest(directory, manifest)
        raw = _generate_policies(directory, {"sft": adapter_dir}, model_id, expected, prompt)
        accentizer = make_accentizer()
        samples = []
        passed = set()
        for row in raw.values():
            poem = extract_poem(row["raw"])
            m, h, _, details = analyse(poem, accentizer, target=(row["metre"], row["scheme"]))
            metrics = target_metrics(details)
            if metrics["two_rhymes"]:
                passed.add(row["id"])
            samples.append({**row, "poem": poem, "M": m, "H": h, **metrics})
        report = {"topics": len(topics), "generations": len(samples), "passed_topics": len(passed),
                  "pass_at_4": len(passed) / len(topics), "samples": samples}
        _write(output_file, _json(report) + "\n")
    return report


def import_pipeline_reviews(output_dir, ratings_file):
    """Decode complete, already frozen editorial decisions, one grade per side per blind pair."""
    directory = Path(output_dir)
    with _lock(directory):
        key = {r["pair_id"]: r for r in _read_rows(directory / "blind_key.jsonl")}
        if not key or not all("contrast" in r for r in key.values()):
            raise ValueError("Expected the pipeline evaluation's blind_key.jsonl.")
        records = _read_rows(Path(ratings_file))
        if len(records) != len(key) or {r.get("pair_id") for r in records} != set(key):
            raise ValueError("Supply exactly one decision per pair across both blind packets.")
        contrasts = {}
        for before, after in PIPELINE_COMPARISONS:
            contrasts[f"{after}_minus_{before}"] = {
                "preference": {before: 0, after: 0, "tie": 0},
                "grades": {p: [0, 0, 0] for p in (before, after)},
            }
        for r in records:
            pair = key[r["pair_id"]]
            a, b, winner = r.get("score_A"), r.get("score_B"), r.get("winner")
            if (any(type(v) is not int or v not in (0, 1, 2) for v in (a, b))
                    or winner not in ("A", "B", "tie") or not isinstance(r.get("reason"), str)
                    or not r["reason"].strip() or pair["identical"] and (a != b or winner != "tie")):
                raise ValueError(f"Invalid decision for pair {r['pair_id']}.")
            rollup = contrasts[pair["contrast"]]
            rollup["preference"]["tie" if winner == "tie" else pair[winner]] += 1
            rollup["grades"][pair["A"]][a] += 1
            rollup["grades"][pair["B"]][b] += 1
        for rollup in contrasts.values():
            rollup["counts"] = {p: {"readable_or_better": grades[1] + grades[2],
                                    "ready": grades[2], "total": sum(grades)}
                                for p, grades in rollup["grades"].items()}
        report = {"comparisons": contrasts, "ratings_sha256": _digest(Path(ratings_file)),
                  "ratings": records}
        _write(directory / "editorial.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return report
