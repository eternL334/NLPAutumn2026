"""Local Trackio metrics and poem tables for live GRPO and saved runs."""

import fcntl
import hashlib
import json
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

PROJECT = "poetry-grpo"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "trackio"
SAMPLE_COLUMNS = ["id", "topic", "poem", "reward", "M", "H", "T", "C", "F", "D"]


@contextmanager
def open_run(name, group, manifest, *, live=True):
    # Trackio reads its storage directory on import. Training and the viewer use the same path.
    os.environ.setdefault("TRACKIO_DIR", str(DEFAULT_DIR))
    for key in ("TRACKIO_SPACE_ID", "TRACKIO_SERVER_URL", "TRACKIO_BUCKET_ID",
                "TRACKIO_DATASET_ID", "TRACKIO_WEBHOOK_URL"):
        os.environ.pop(key, None)
    import trackio

    run = trackio.init(
        project=PROJECT, name=name, group=group, config=manifest, embed=False,
        resume="never" if live else "allow", auto_log_gpu=live, auto_log_cpu=False,
    )
    try:
        yield run
    finally:
        trackio.finish()


def _poem_table(samples):
    from trackio import Table

    form_columns = ("metre", "scheme", "G", "rhyme_pair_1", "rhyme_pair_2", "exact_four", "two_rhymes")
    columns = SAMPLE_COLUMNS + [key for key in form_columns if samples and key in samples[0]]
    return Table(columns=columns, data=[[s[k] for k in columns] for s in samples])


def log_step(run, row, samples):
    metrics = {k: v for k, v in row.items() if k != "step"}
    metrics["poetry/samples"] = _poem_table(samples)
    run.log(metrics, step=row["step"])


def log_validation(run, row):
    run.log({"validation/reward": row["mean_reward"], "validation/samples": _poem_table(row["samples"])},
            step=row["step"])


def replay_training(run, directory, recorded=()):
    samples = defaultdict(list)
    with (directory / "rollouts.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            samples[row["before_step"] + 1].append(row)
    with (directory / "metrics.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["step"] not in recorded:
                log_step(run, row, samples[row["step"]])


def import_run(directory):
    """Rebuild a completed run from its JSON logs; repeat imports fill only missing steps."""
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads((directory / "validation.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    for name in ("manifest.json", "metrics.jsonl", "rollouts.jsonl", "validation.json"):
        with (directory / name).open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    run_name = f"{manifest['profile']}-import-{digest.hexdigest()[:10]}"
    storage_dir = Path(os.environ.get("TRACKIO_DIR", DEFAULT_DIR))
    storage_dir.mkdir(parents=True, exist_ok=True)
    with (storage_dir / f".{run_name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with open_run(run_name, manifest["profile"], manifest, live=False) as run:
            from trackio.sqlite_storage import SQLiteStorage

            def recorded_steps(metric):
                points = SQLiteStorage.get_metric_values(PROJECT, run.name, metric, run_id=run.id)
                return {point["step"] for point in points}

            replay_training(run, directory, recorded_steps("reward"))
            existing = recorded_steps("validation/reward")
            for row in validation:
                if row["step"] not in existing:
                    log_validation(run, row)
    return run_name
