"""Reproducible PoeTree SFT, SFT-initialized GRPO and paired evaluation."""
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from .data import load_split, validate_splits
from .evaluation import _lock
from .forms import assign_forms, validate_form
from .training import _write_json, grpo_batch_settings, load_profile

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_PROFILES = ("qwen35-poetree", "qwen35-poetree-pilot", "qwen35-poetree-v3",
                     "qwen35-poetree-v4", "qwen35-poetree-v4-pilot")


def sft_config(profile, stage="topic"):
    cfg, _ = load_profile(profile)
    settings = {key: cfg[key] for key in ("seed", "generator", "system_prompt_file", "reward_version")}
    if "sft_form" in cfg:
        settings.update(sft_stage=stage, target_forms=True)
    if stage == "form" and "sft_form" not in cfg:
        raise ValueError(f"{profile} has no form pretraining stage.")
    return settings | cfg["sft_form" if stage == "form" else "sft"]


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _normalized(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")))


def _records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _copy_reference(corpus, cfg, out):
    if "sft_form" in cfg:
        # A thematic training stanza may already have contributed to form pretraining.
        used = {}
        for stage, settings in (("form", cfg["sft_form"]), ("topic", cfg["sft"])):
            rows = _records(corpus / stage / "train.jsonl")
            for row in rows[:settings.get("train_limit")]:
                used[row["id"]] = row["poem"]
        dest = out / "sft-trained-stanzas.jsonl"
        payload = "".join(json.dumps({"id": key, "poem": poem}, ensure_ascii=False) + "\n"
                          for key, poem in used.items())
        temp = dest.with_suffix(".tmp")
        temp.write_text(payload, encoding="utf-8")
        temp.replace(dest)
        return dest
    source = corpus / "train.jsonl"
    limit = cfg["sft"].get("train_limit")
    if limit is None:
        return source
    # The pilot trains on the first eight records; unseen poems cannot be memorized during this SFT.
    dest = out / "sft-train-sample.jsonl"
    payload = b"\n".join(source.read_bytes().splitlines()[:limit]) + b"\n"
    temp = dest.with_suffix(".tmp")
    temp.write_bytes(payload)
    temp.replace(dest)
    return dest


def _checked_sft_splits(corpus, specs):
    splits = {}
    for split in ("train", "validation"):
        path = corpus / f"{split}.jsonl"
        rows = _records(path)
        if len(rows) != specs[split]["poems"] or _digest(path) != specs[split]["sha256"]:
            raise ValueError(f"PoeTree {split} differs from its manifest in {corpus}")
        splits[split] = rows
    for field in ("author_id", "source_id", "id"):
        a, b = [{row[field] for row in splits[k]} for k in ("train", "validation")]
        if a & b:
            raise ValueError(f"PoeTree splits overlap by {field}")
    poems = [_normalized(r["poem"]) for rows in splits.values() for r in rows]
    if not all(poems) or len(poems) != len(set(poems)):
        raise ValueError("Empty or duplicated poem in the PoeTree corpus")
    return splits


def prepare_prompts(data, corpus, out, seed=42):
    """Freeze this corpus edition's training prompts and the original held-out files."""
    validate_splits(data)
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    grpo = manifest.get("grpo", {"legacy_topics": 256, "extra_topics": 744})
    legacy = load_split(data, "train")
    prompt_file = corpus / grpo.get("train_file", "grpo-extra.jsonl")
    legacy_bytes = (data / "train.jsonl").read_bytes().rstrip(b"\n") + b"\n"
    training_payload = prompt_file.read_bytes()
    extra = _records(prompt_file)
    if "train_file" in grpo:
        if not training_payload.startswith(legacy_bytes):
            raise ValueError(f"GRPO corpus changed the legacy prompts in {prompt_file}")
        extra = extra[len(legacy):]
    else:
        training_payload = legacy_bytes + training_payload
    if len(legacy) != grpo["legacy_topics"] or len(extra) != grpo["extra_topics"]:
        raise ValueError(f"GRPO topic counts disagree with {corpus}/manifest.json")
    if "sha256" in grpo and _digest(prompt_file) != grpo["sha256"]:
        raise ValueError(f"GRPO topics have changed in {prompt_file}")
    old_families = {_normalized(r["family"]) for r in legacy}
    if old_families.intersection(_normalized(r["family"]) for r in extra):
        raise ValueError("New GRPO topics must come from new story families")
    specs = manifest["splits"]
    target_forms = "form" in specs
    if target_forms:
        form = _checked_sft_splits(corpus / "form", specs["form"])
        sft = _checked_sft_splits(corpus / "topic", specs["topic"])
        for split, rows in form.items():
            index = {r["id"]: r for r in rows}
            for row in rows:
                validate_form(row["metre"], row["scheme"])
            for row in sft[split]:
                source = index.get(row["id"])
                if source is None or any(source[key] != row[key] for key in (
                        "author_id", "source_id", "poem", "metre", "scheme")):
                    raise ValueError(f"Thematic stanza {row['id']} differs from its form corpus source.")
    else:
        sft = _checked_sft_splits(corpus, specs)
    all_topics = [r["topic"] for rows in sft.values() for r in rows]
    heldout = load_split(data, "validation") + load_split(data, "test")
    all_topics.extend(r["topic"] for r in [*legacy, *extra, *heldout])
    norm = [_normalized(t) for t in all_topics]
    if not all(norm) or len(set(norm)) != len(norm):
        raise ValueError("A topic repeats across the SFT or GRPO datasets")
    # Also catch a held-out prompt embedded verbatim in a longer training instruction.
    heldout_phrases = {" " + _normalized(r["topic"]) + " " for r in heldout}
    for topic in norm[:-len(heldout)]:
        if any(phrase in f" {topic} " for phrase in heldout_phrases):
            raise ValueError(f"Training instruction contains a held-out topic: {topic}")
    out.mkdir(exist_ok=True)
    for split in ("train", "validation", "test"):
        path = data / f"{split}.jsonl"
        payload = training_payload if split == "train" else path.read_bytes()
        if target_forms:
            rows = [json.loads(line) for line in payload.splitlines()]
            payload = "".join(json.dumps(row, ensure_ascii=False) + "\n"
                              for row in assign_forms(rows, seed)).encode()
        dest = out / path.name
        if dest.exists() and dest.read_bytes() != payload:
            raise ValueError(f"Saved dataset has changed: {dest}")
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(payload)
            tmp.replace(dest)
    return validate_splits(out)


def _resume_checkpoint(stage_dir):
    if not stage_dir.exists() or not any(stage_dir.iterdir()):
        return None
    checkpoints = sorted((stage_dir / "checkpoints").glob("checkpoint-*"),
                         key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    for path in checkpoints:
        files = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors",
                 "adapter_config.json", "poetry_experiment.json", "rng_state.pth")
        if all((path / name).is_file() and (path / name).stat().st_size for name in files):
            from safetensors import SafetensorError, safe_open
            try:
                state, config, metadata = (json.loads((path / name).read_bytes()) for name in
                                           ("trainer_state.json", "adapter_config.json", "poetry_experiment.json"))
                if (state["global_step"] == int(path.name.split("-")[-1]) and config and metadata):
                    with safe_open(path / "adapter_model.safetensors", framework="np") as adapter:
                        if not adapter.keys():
                            raise ValueError("Empty adapter")
                    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                        with zipfile.ZipFile(path / name) as archive:
                            if not archive.namelist() or archive.testzip() is not None:
                                raise ValueError(f"Damaged {name}")
                    return path
            except (ValueError, TypeError, KeyError, SafetensorError, zipfile.BadZipFile, EOFError):
                pass
        path.rename(path.with_name(f"incomplete-{path.name}-{uuid4().hex[:8]}"))
    # Before the first checkpoint the seeded stage can be restarted. Keep its logs.
    stage_dir.rename(stage_dir.with_name(f"{stage_dir.name}-interrupted-{uuid4().hex[:8]}"))
    return None


def _stage(name, args, directory, resume):
    if (directory / "summary.json").is_file() and all((directory / "adapter" / f).is_file()
            for f in ("adapter_config.json", "adapter_model.safetensors", "poetry_experiment.json")):
        try:
            report = json.loads((directory / "summary.json").read_bytes())
            complete = isinstance(report, dict) and bool(report)
            if complete and name == "sft":
                weights = directory / "adapter" / "adapter_model.safetensors"
                complete = report.get("adapter_sha256") == _digest(weights)
                for filename in ("adapter_config.json", "poetry_experiment.json"):
                    if not json.loads((weights.parent / filename).read_bytes()):
                        complete = False
        except ValueError:
            complete = False
        if complete:
            print(f"{name}: using completed stage in {directory}", flush=True)
            return
    checkpoint = None
    if resume:
        snapshot = directory / "final-snapshot"
        if name == "sft" and snapshot.is_dir():
            from .sft_snapshot import read_snapshot
            try:
                read_snapshot(directory)
                checkpoint = snapshot
            except (ValueError, KeyError, TypeError, FileNotFoundError):
                snapshot.rename(directory / f"incomplete-final-snapshot-{uuid4().hex[:8]}")
        if checkpoint is None:
            checkpoint = _resume_checkpoint(directory)
    cmd = [sys.executable, "-u", "-m", "poetry_rl", name, *map(str, args), "--output-dir", str(directory)]
    if checkpoint:
        cmd.extend(["--resume", str(checkpoint)])
    print(f"{directory.name}: {checkpoint or 'fresh run'} → {directory}", flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def _rollout_counts(path, steps, train_ids, *, topics_per_step=1, group_size=4):
    groups = defaultdict(list)
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            groups[row["before_step"]].append(row["id"])
    if set(groups) != set(range(steps)):
        raise ValueError(f"Incomplete GRPO steps in {path}")
    batch_size = topics_per_step * group_size
    topic_ids = []
    for step in range(steps):
        ids = groups[step]
        step_topics = ids[::group_size]
        if (len(ids) != batch_size or len(set(step_topics)) != topics_per_step
                or ids != [topic for topic in step_topics for _ in range(group_size)]):
            raise ValueError(f"Incomplete or mixed GRPO prompt groups at step {step} in {path}")
        topic_ids.extend(step_topics)
    epoch_size = len(train_ids)
    for start in range(0, len(topic_ids), epoch_size):
        epoch_ids = topic_ids[start:start + epoch_size]
        unique_ids = set(epoch_ids)
        if len(unique_ids) != len(epoch_ids) or not unique_ids <= train_ids:
            raise ValueError(f"Repeated or unknown GRPO theme in epoch {1 + start // epoch_size} in {path}")
    return {"distinct_topics": len(set(topic_ids)), "completions": steps * batch_size}


def run_pipeline(profile, output_dir, data_dir, resume=False, *, stop_after_diagnostic=False):
    cfg, prompt = load_profile(profile)
    if stop_after_diagnostic and "sft_form" not in cfg:
        raise ValueError("The SFT generation diagnostic requires a two-stage SFT profile.")
    out, data = Path(output_dir).resolve(), Path(data_dir).resolve()
    corpus = data / cfg.get("corpus", "poetree")
    inputs = [data / f"{s}.jsonl" for s in ("train", "validation", "test")]
    edition = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    topic_file = edition.get("grpo", {}).get("train_file", "grpo-extra.jsonl")
    inputs.append(corpus / topic_file)
    stages = ("form", "topic") if "sft_form" in cfg else ("",)
    inputs += [corpus / stage / f"{split}.jsonl" for stage in stages for split in ("train", "validation")]
    if "sft_form" in cfg:
        inputs.append(corpus / "manifest.json")
    manifest = {"profile": profile, "config": cfg, "system_prompt": prompt,
                "data_sha256": {str(p.relative_to(data)): _digest(p) for p in inputs}}
    out.mkdir(parents=True, exist_ok=True)
    with _lock(out):
        marker = out / "pipeline_manifest.json"
        if marker.is_file():
            if not resume:
                raise FileExistsError(f"Existing pipeline in {out}. Use --resume or a new output directory.")
            if json.loads(marker.read_text()) != manifest:
                raise ValueError("The pipeline configuration, prompt or input data has changed.")
        elif any(p.name != ".eval.lock" for p in out.iterdir()):
            raise FileExistsError(f"Directory is not an existing PoeTree pipeline: {out}")
        else:
            _write_json(marker, manifest)
        prompts = out / "prompts"
        counts = prepare_prompts(data, corpus, prompts, cfg["seed"])
        sft, grpo = out / "sft", out / "grpo"
        reports = {}
        sft_args = ["--profile", profile, "--data-dir", corpus]
        if "sft_form" in cfg:
            form = out / "sft-form"
            _stage("sft", ["--profile", profile, "--stage", "form", "--data-dir", corpus / "form"], form, resume)
            form_report = json.loads((form / "summary.json").read_text())
            form_weights = _digest(form / "adapter" / "adapter_model.safetensors")
            if form_report["adapter_sha256"] != form_weights:
                raise ValueError("Form adapter differs from its training report.")
            reports["sft_form"] = form_report
            sft_args = ["--profile", profile, "--stage", "topic", "--data-dir", corpus / "topic",
                        "--initial-adapter", form / "adapter"]
        _stage("sft", sft_args, sft, resume)
        sft_report = json.loads((sft / "summary.json").read_text())
        sft_weights = _digest(sft / "adapter" / "adapter_model.safetensors")
        if sft_weights != sft_report["adapter_sha256"]:
            raise ValueError(f"SFT adapter differs from its export in {sft}")
        if "sft_form" in cfg:
            if sft_report["initial_adapter_sha256"] != form_weights:
                raise ValueError("The thematic SFT did not continue the form adapter from this run.")
            diagnostic_path = out / "sft-diagnostic.json"
            subprocess.run([sys.executable, "-u", "-m", "poetry_rl", "diagnose-sft",
                            "--adapter", str(sft / "adapter"), "--data-dir", str(prompts),
                            "--out", str(diagnostic_path), "--seed", str(cfg["seed"]),
                            "--limit", str(cfg["validation_topics"])], check=True, cwd=ROOT)
            diag = json.loads(diagnostic_path.read_text(encoding="utf-8"))
            reports["sft_diagnostic"] = {key: value for key, value in diag.items() if key != "samples"}
            if stop_after_diagnostic:
                return reports["sft_diagnostic"]
        _stage("train", ["--profile", profile, "--data-dir", prompts, "--initial-adapter", sft / "adapter"], grpo, resume)
        grpo_manifest = json.loads((grpo / "manifest.json").read_text())
        if grpo_manifest["initial_adapter_sha256"] != sft_weights:
            raise ValueError("The GRPO policy was initialized with a different SFT export")
        grpo_report = json.loads((grpo / "summary.json").read_text())
        best = grpo / "checkpoints" / f"checkpoint-{grpo_report['best_step']}"
        if _digest(grpo / "adapter" / "adapter_model.safetensors") != _digest(best / "adapter_model.safetensors"):
            raise ValueError("The exported GRPO weights differ from the selected validation checkpoint")
        train_ids = {row["id"] for row in load_split(prompts, "train")}
        batch = grpo_batch_settings(cfg)
        topics_per_step = batch["micro_batch"] * batch["gradient_accumulation"] // batch["group_size"]
        generated = _rollout_counts(grpo / "rollouts.jsonl", cfg["max_steps"], train_ids,
                                    topics_per_step=topics_per_step, group_size=batch["group_size"])
        from .evaluation import evaluate_pipeline
        ev = cfg["evaluation"]
        print(f"Evaluating base, SFT and GRPO on {ev['split']} with seeds {ev['seeds']}", flush=True)
        scores = evaluate_pipeline(ev["split"], sft / "adapter", grpo / "adapter", out / "evaluation",
                                   prompts, _copy_reference(corpus, cfg, out), limit=ev.get("limit"), seeds=ev["seeds"])
        result = {"profile": profile, "grpo_prompt_counts": counts, "grpo_rollouts": generated,
                  **reports, "sft": sft_report, "grpo": grpo_report, "evaluation": scores}
        _write_json(out / "summary.json", result)
        return result
