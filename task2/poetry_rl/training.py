"""Single-GPU BF16 LoRA GRPO and checkpoint selection using held-out validation topics."""

import gc
import hashlib
import json
import math
import os
import shutil
import time
import uuid
from pathlib import Path
from statistics import mean

from .judge import JUDGE_ID, JUDGE_REVISION, RUBRICS, load_judge
from .models import (
    BASE_ID, GENERATION, SYSTEM_PROMPT, decode_completion,
    experiment_settings, generate, load_generator, messages, model_revision, stop_token_ids,
)
from .reward import extract_poem, reward_spec
from .forms import form_kwargs, render_request
from .tracking import log_step, log_validation, open_run, replay_training

COMPONENTS = ("M", "H", "T", "C", "F", "D")
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
PROFILES = tuple(sorted(p.stem for p in CONFIG_DIR.glob("*.json")))


def load_profile(profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown training profile: {profile!r}")
    cfg = json.loads((CONFIG_DIR / f"{profile}.json").read_text(encoding="utf-8"))
    return cfg, profile_prompt(cfg)


def profile_prompt(cfg):
    system_prompt = SYSTEM_PROMPT
    if "system_prompt_file" in cfg:
        path = CONFIG_DIR / cfg["system_prompt_file"]
        system_prompt = path.read_text(encoding="utf-8").strip()
        if not system_prompt:
            raise ValueError(f"Empty system prompt in {path}.")
    return system_prompt


def grpo_batch_settings(cfg):
    settings = cfg.get("grpo", {})
    micro_batch = settings.get("micro_batch", 1)
    accumulation = settings.get("gradient_accumulation", 4)
    group_size = 4
    if any(type(value) is not int or value < 1 for value in (micro_batch, accumulation)):
        raise ValueError("GRPO micro_batch and gradient_accumulation must be positive integers.")
    if micro_batch * accumulation % group_size:
        raise ValueError("Each GRPO update must contain whole groups of four completions per prompt.")
    return {"micro_batch": micro_batch, "gradient_accumulation": accumulation, "group_size": group_size}


def _fsync_path(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    _fsync_path(tmp)
    tmp.replace(path)
    _fsync_path(path.parent)


def _save_adapter_metadata(directory, model_id, reward_version, system_prompt, **provenance):
    _write_json(directory / "poetry_experiment.json", {
        "generator": [model_id, model_revision(model_id)],
        "reward": reward_spec(reward_version),
        "system_prompt": system_prompt,
        **provenance,
    })


def _append_rows(path, rows):
    with path.open("a", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _read_rows(path):
    if not path.exists():
        return []
    with path.open("rb") as file:
        return [json.loads(line) for line in file]


def _rewind(path, step_key, expected_steps):
    """Keep the complete checkpointed prefix, allowing a torn final append after it."""
    expected = iter(expected_steps)
    wanted = next(expected, None)
    last = -1
    tmp = path.with_suffix(".rewind")
    try:
        with path.open("rb") as source, tmp.open("wb") as target:
            for line in source:
                try:
                    row = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    if wanted is None and not line.endswith(b"\n"):
                        break
                    raise ValueError(f"Corrupt checkpoint log in {path}") from exc
                step = row[step_key]
                if wanted is None:
                    if step <= last:
                        raise ValueError(f"Unexpected checkpoint log step {step} in {path}")
                    continue
                if step != wanted:
                    raise ValueError(f"Expected checkpoint log step {wanted}, got {step} in {path}")
                target.write(line.rstrip(b"\n") + b"\n")
                last, wanted = step, next(expected, None)
        if wanted is not None:
            raise ValueError(f"Incomplete checkpoint log at step {wanted} in {path}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _trainable_digest(model, reference=False):
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        if reference:
            if ".ref." not in name:
                continue
            name = name.replace(".ref.", ".default.")
        elif not param.requires_grad:
            continue
        h.update(name.encode())
        # FP32 representation also works for BF16 tensors.
        h.update(param.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _lora_config(model_id):
    from peft import LoraConfig

    return LoraConfig(r=16, lora_alpha=32, lora_dropout=0, task_type="CAUSAL_LM",
                      target_modules="all-linear", revision=model_revision(model_id))


def _policy_trainer_class(resumed_step=0):
    from transformers.trainer import TRAINING_ARGS_NAME
    from trl import GRPOTrainer
    import torch

    class PolicyTrainer(GRPOTrainer):
        def _get_train_sampler(self, dataset=None):
            sampler = super()._get_train_sampler(dataset)
            # One rollout batch feeds one optimizer update. RepeatSampler.batch_size counts prompts.
            updates_per_epoch = sampler.num_samples // sampler.batch_size
            # TRL's RepeatSampler draws one permutation per epoch using a private generator.
            # Trainer skips completed epochs on resume and only skips batches inside the current one.
            for _ in range(resumed_step // updates_per_epoch):
                next(iter(sampler))
            return sampler

        def _save(self, output_dir=None, state_dict=None):
            # Saving ref/ beside the root policy makes Transformers restore only ref on resume.
            # TRL recreates the immutable ref from the original SFT adapter on every invocation.
            directory = Path(output_dir or self.args.output_dir)
            self.model.save_pretrained(directory, state_dict=state_dict, selected_adapters=["default"])
            self.processing_class.save_pretrained(directory)
            torch.save(self.args, directory / TRAINING_ARGS_NAME)

    return PolicyTrainer


def _grpo_examples(cfg, train_data, tokenizer, system_prompt):
    prefill = cfg.get("grpo", {}).get("continuation_experiment", False)
    examples = []
    for row in train_data:
        request = row["topic"]
        if cfg.get("target_forms"):
            request = render_request(request, row["metre"], row["scheme"])
        chat = messages(request, system_prompt)
        prefix = row.get("assistant_prefix", "")
        if not prefill:
            if prefix:
                raise ValueError(f"{row['id']}: assistant_prefix requires grpo.continuation_experiment")
            examples.append({**row, "prompt": chat})
            continue
        if not isinstance(prefix, str) or (prefix and (
            not prefix.endswith("\n") or len(prefix.splitlines()) not in (2, 3)
            or any(not line.strip() for line in prefix.splitlines())
        )):
            raise ValueError(f"{row['id']}: expected two or three complete assistant lines ending in a newline")
        # Render the same open assistant turn in both arms. Everything appended here belongs to
        # TRL's prompt_ids; the sampler, loss mask and KL see only the newly sampled suffix as output.
        template_args = dict(add_generation_prompt=True, enable_thinking=False)
        header = tokenizer.apply_chat_template(chat, tokenize=False, **template_args)
        if not examples and tokenizer(text=header)["input_ids"] != tokenizer.apply_chat_template(
            chat, tokenize=True, return_dict=False, **template_args
        ):
            raise ValueError("Text tokenization adds tokens outside the native chat template")
        examples.append({**row, "assistant_prefix": prefix, "prompt": header + prefix})
    return examples


def _candidate_text(prefix, sampled):
    # Strip reasoning from the generated tail before attaching the author's lines. Applying
    # the usual parser to a stray </think> in the joined string could remove the entire prefix.
    return prefix + extract_poem(sampled) if prefix else sampled


def _run_training(cfg, train_data, output, judge, accentizer, resume, tracking, system_prompt,
                  initial_adapter=None):
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from .reward import score_batch

    set_seed(cfg["seed"])
    model_id = cfg.get("generator", BASE_ID)
    reward_version = cfg.get("reward_version", "v1")
    metric_names = (*COMPONENTS, "G", "rhyme_pair_1", "rhyme_pair_2", "exact_four",
                    "two_rhymes") if cfg.get("target_forms") else COMPONENTS
    generator = load_generator(model_id=model_id)
    tokenizer = generator.tokenizer
    eos_ids = stop_token_ids(generator.model, tokenizer)
    dataset = Dataset.from_list(_grpo_examples(cfg, train_data, tokenizer, system_prompt))
    log_path, samples_path = output / "metrics.jsonl", output / "rollouts.jsonl"
    step_samples = []
    provenance = {}
    if initial_adapter is not None:
        manifest = json.loads((output / "manifest.json").read_text())
        provenance = {"stage": "grpo", "initial_adapter_sha256": manifest["initial_adapter_sha256"]}

    class MetricLogger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "reward" in logs:
                row = {"step": state.global_step, **logs}
                _append_rows(log_path, [row])
                log_step(tracking, row, step_samples)
                step_samples.clear()

        def on_save(self, args, state, control, **kwargs):
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            _save_adapter_metadata(checkpoint, model_id, reward_version, system_prompt, **provenance)

    def poetry_reward(completion_ids, topic, id, trainer_state, log_metric, **kwargs):
        raw = [decode_completion(tokenizer, seq, eos_ids) for seq in completion_ids]
        targets = list(zip(kwargs["metre"], kwargs["scheme"], strict=True)) if cfg.get("target_forms") else None
        prefixes = kwargs.get("assistant_prefix")
        candidates = raw if prefixes is None else [
            _candidate_text(prefix, text) for prefix, text in zip(prefixes, raw, strict=True)
        ]
        rows = score_batch(topic, candidates, accentizer, judge, reward_version=reward_version, forms=targets)
        samples = [
            {"before_step": trainer_state.global_step, "id": key, "topic": subject,
             "raw": text, **row}
            for key, subject, text, row in zip(id, topic, raw, rows, strict=True)
        ]
        if prefixes is not None:
            for sample, prefix, ids in zip(samples, prefixes, completion_ids, strict=True):
                sample.update(assistant_prefix=prefix, sampled_token_count=len(ids))
        _append_rows(samples_path, samples)
        step_samples.extend(samples)
        for name in metric_names:
            log_metric(f"poetry/{name}", mean(row[name] for row in rows))
        return [row["reward"] for row in rows]

    batch = grpo_batch_settings(cfg)
    args = GRPOConfig(
        output_dir=str(output / "checkpoints"), bf16=True, fp16=False,
        max_steps=cfg["max_steps"], per_device_train_batch_size=batch["micro_batch"],
        gradient_accumulation_steps=batch["gradient_accumulation"], num_generations=batch["group_size"],
        generation_batch_size=batch["micro_batch"] * batch["gradient_accumulation"],
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=1e-5, beta=0.04, loss_type="grpo", scale_rewards="group",
        lr_scheduler_type="constant", temperature=GENERATION["temperature"],
        max_completion_length=GENERATION["max_new_tokens"], top_p=GENERATION["top_p"],
        top_k=GENERATION["top_k"], repetition_penalty=GENERATION["repetition_penalty"],
        use_vllm=False, chat_template_kwargs={"enable_thinking": False},
        remove_unused_columns=False, seed=cfg["seed"], data_seed=cfg["seed"],
        shuffle_dataset=cfg.get("grpo", {}).get("shuffle_dataset", True),
        save_strategy="steps", save_steps=cfg["save_steps"], logging_steps=1, report_to="none",
    )
    trainer_class = GRPOTrainer
    peft = _lora_config(model_id)
    if initial_adapter is not None:
        generator.model = PeftModel.from_pretrained(generator.model, initial_adapter, is_trainable=True)
        peft = None
        resumed_step = json.loads((resume / "trainer_state.json").read_text())["global_step"] if resume else 0
        trainer_class = _policy_trainer_class(resumed_step=resumed_step)
    trainer = trainer_class(
        model=generator.model, processing_class=tokenizer, args=args, train_dataset=dataset,
        reward_funcs=poetry_reward, peft_config=peft, callbacks=[MetricLogger()],
    )
    before = _trainable_digest(trainer.model)
    if initial_adapter is not None:
        if ("ref" not in trainer.model.peft_config or trainer.ref_model is not None
                or any(p.requires_grad and ".default." not in n for n, p in trainer.model.named_parameters())
                or before != _trainable_digest(trainer.model, reference=True)):
            raise RuntimeError("The GRPO policy and frozen reference must both start at the SFT adapter.")
    if not any(p.requires_grad for p in trainer.model.parameters()):
        raise RuntimeError("No trainable adapter parameters.")
    started = time.monotonic()
    if resume and json.loads((resume / "trainer_state.json").read_text())["global_step"] == cfg["max_steps"]:
        # A previous process may have finished writing the final optimizer checkpoint just
        # before training.json. Restore the policy to finalize that run without an extra step.
        trainer._load_from_checkpoint(str(resume))
        global_step = cfg["max_steps"]
    else:
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        global_step = trainer.state.global_step
    elapsed = time.monotonic() - started
    history = _read_rows(log_path)
    expected_steps = list(range(1, cfg["max_steps"] + 1))
    if [row["step"] for row in history] != expected_steps:
        raise RuntimeError("Training metric history is incomplete.")
    for row in history:
        for name in ("entropy", "completions/mean_length", "completions/clipped_ratio",
                     "kl", "grad_norm", "reward", "reward_std", "frac_reward_zero_std"):
            if not math.isfinite(row[name]):
                raise RuntimeError(f"Nonfinite {name} at step {row['step']}")
    varied = sum(row["frac_reward_zero_std"] < 1 for row in history)
    if not varied:
        raise RuntimeError("All four completions received the same reward in every group.")
    if not any(row["grad_norm"] > 0 for row in history):
        raise RuntimeError("Every logged gradient norm is zero.")
    after = _trainable_digest(trainer.model)
    if before == after:
        raise RuntimeError("LoRA weights still match their seeded initialization.")
    reference_report = {}
    if initial_adapter is not None:
        if _trainable_digest(trainer.model, reference=True) != before:
            raise RuntimeError("The frozen SFT reference changed during GRPO.")
        reference_report = {"frozen_sft_reference_digest": before, "verified_reference_unchanged": True}
    return {**reference_report, "steps": global_step, "initial_adapter_digest": before,
            "final_adapter_digest": after, "steps_with_varying_reward": varied,
            "trainable_parameters": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
            "training_seconds_this_invocation": elapsed,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}


def _select_checkpoint(cfg, val_data, output, judge, accentizer, tracking, system_prompt):
    import torch
    from .reward import score_batch

    # Hash-sort once independently of model outputs. Reuse these exact topics and RNG seeds.
    rows = sorted(val_data, key=lambda row: hashlib.sha256(
        f"{cfg['seed']}|{row['id']}".encode()).digest())[:cfg["validation_topics"]]
    topics = [row["topic"] for row in rows]
    seeds = [64 + index for index in range(len(rows))]
    model_id = cfg.get("generator", BASE_ID)
    reward_version = cfg.get("reward_version", "v1")
    scores = []
    if cfg.get("grpo", {}).get("continuation_experiment"):
        final = output / "checkpoints" / f"checkpoint-{cfg['max_steps']}"
        if not final.is_dir():
            raise FileNotFoundError(f"Missing final checkpoint for comparison: {final}")
        checkpoints = [final]
    else:
        checkpoints = sorted((output / "checkpoints").glob("checkpoint-*"),
                             key=lambda path: int(path.name.split("-")[-1]))
    for path in checkpoints:
        model = load_generator(path, model_id=model_id, system_prompt=system_prompt)
        raw = generate(model, topics, seeds, **form_kwargs(rows))
        results = score_batch(topics, raw, accentizer, judge, reward_version=reward_version, **form_kwargs(rows))
        step = int(path.name.split("-")[-1])
        score = mean(row["reward"] for row in results)
        if not math.isfinite(score):
            raise RuntimeError(f"Nonfinite validation reward for {path.name}.")
        samples = [
            {"id": row["id"], "topic": row["topic"], "seed": seed, "raw": text, **result}
            for row, seed, text, result in zip(rows, seeds, raw, results, strict=True)
        ]
        scores.append({"step": step, "mean_reward": score, "samples": samples})
        _write_json(output / "validation.json", scores)
        log_validation(tracking, scores[-1])
        del model
        gc.collect()
        torch.cuda.empty_cache()
    best = max(scores, key=lambda item: (item["mean_reward"], -item["step"]))
    source = output / "checkpoints" / f"checkpoint-{best['step']}"
    adapter = output / "adapter"
    adapter.mkdir(exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(source / name, adapter / name)
    source_metadata = source / "poetry_experiment.json"
    if source_metadata.is_file():
        shutil.copyfile(source_metadata, adapter / source_metadata.name)
    else:
        _save_adapter_metadata(adapter, model_id, reward_version, system_prompt)
    # Exercise the exact public inference path on the exported artifact.
    reloaded = load_generator(adapter)
    sample = best["samples"][0]
    repeated = generate(reloaded, [sample["topic"]], [sample["seed"]], **form_kwargs([sample]))[0]
    if repeated != sample["raw"]:
        raise RuntimeError("The reloaded adapter did not reproduce its validation generation.")
    return {"best_step": best["step"], "best_validation_reward": best["mean_reward"],
            "verified_reload": True}


def train(profile, output_dir, data_dir, resume=None, initial_adapter=None):
    import torch
    from .data import load_split, validate_splits
    from .prosody import make_accentizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("GRPO training requires a CUDA GPU with native BF16.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("The configured experiment uses a single training GPU.")
    if profile == "pilot":
        profile = "pilot4"
    cfg, system_prompt = load_profile(profile)
    if "sft" in cfg and initial_adapter is None:
        raise ValueError(f"{profile} requires an SFT adapter. Start it with the pipeline command.")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    validate_splits(data_dir)
    train_data, val_data = [load_split(data_dir, split) for split in ("train", "validation")]
    batch = grpo_batch_settings(cfg)
    prompts_per_update = batch["micro_batch"] * batch["gradient_accumulation"] // batch["group_size"]
    if len(train_data) % prompts_per_update:
        raise ValueError(f"{len(train_data)} training topics cannot fill groups of {prompts_per_update} per update.")
    data_digest = hashlib.sha256(
        json.dumps([train_data, val_data], ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    model_id = cfg.get("generator", BASE_ID)
    manifest = {
        "profile": profile, "config": cfg, "generator": [model_id, model_revision(model_id)],
        "reward": reward_spec(cfg.get("reward_version", "v1")),
        "judge": [JUDGE_ID, JUDGE_REVISION], "rubrics": RUBRICS, "system_prompt": system_prompt,
        "generation": GENERATION, "train_validation_sha256": data_digest,
        "grpo": {**batch, "loss_type": "grpo", "lr": 1e-5, "beta": 0.04},
        "lora": {"rank": 16, "alpha": 32, "dropout": 0, "targets": "all-linear"},
    }
    if initial_adapter is not None:
        initial_adapter = Path(initial_adapter).resolve()
        if experiment_settings(initial_adapter) != (model_id, cfg.get("reward_version", "v1"), system_prompt):
            raise ValueError("SFT and GRPO must use the same generator, reward version and system prompt.")
        with (initial_adapter / "adapter_model.safetensors").open("rb") as file:
            manifest["initial_adapter_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        source_manifest = initial_adapter / "poetry_experiment.json"
        if source_manifest.exists() and json.loads(source_manifest.read_text()).get("stage") not in (None, "sft"):
            raise ValueError("This GRPO profile expects an SFT adapter.")
        sft_report = initial_adapter.parent / "summary.json"
        if sft_report.exists():
            saved_hash = json.loads(sft_report.read_text()).get("adapter_sha256")
            if saved_hash is not None and saved_hash != manifest["initial_adapter_sha256"]:
                raise ValueError("SFT export SHA-256 disagrees with its training report.")
        manifest["stage"] = "grpo"
        manifest["reference_policy"] = "frozen_sft"
    training_record = output / "training.json"
    completed_training = False
    run_name = output.name if initial_adapter is None else f"{output.parent.name}-{output.name}"
    if resume is None:
        if any(output.iterdir()):
            raise FileExistsError(f"Run directory already contains files: {output}")
        _write_json(output / "manifest.json", manifest)
    else:
        resume = Path(resume).resolve()
        if resume.parent != output / "checkpoints" or not (resume / "trainer_state.json").is_file():
            raise ValueError("Resume requires an optimizer checkpoint from this run.")
        saved = json.loads((output / "manifest.json").read_text())
        # LFM runs created before reward versioning used the original formula.
        if saved.get("generator", [None])[0] == BASE_ID:
            saved.setdefault("reward", reward_spec("v1"))
        if saved != manifest:
            raise ValueError("The checkpoint's experiment manifest differs from this run.")
        step = json.loads((resume / "trainer_state.json").read_text())["global_step"]
        run_name = f"{run_name}-from-{step}-{uuid.uuid4().hex[:6]}"
        subsequent = [p for p in resume.parent.glob("checkpoint-*")
                      if int(p.name.split("-")[-1]) > step]
        if subsequent:
            raise ValueError("Resume from the newest checkpoint in the run directory.")
        completed_training = step == cfg["max_steps"] and training_record.is_file()
        _rewind(output / "metrics.jsonl", "step", range(1, step + 1))
        samples_per_step = batch["micro_batch"] * batch["gradient_accumulation"]
        _rewind(output / "rollouts.jsonl", "before_step",
                (i for i in range(step) for _ in range(samples_per_step)))
    with open_run(run_name, output.name, manifest) as tracking:
        if resume is not None and (output / "metrics.jsonl").exists():
            replay_training(tracking, output)
        accentizer, judge = make_accentizer(), load_judge()
        if completed_training:
            report = json.loads(training_record.read_text())
        else:
            torch.cuda.reset_peak_memory_stats()
            report = _run_training(cfg, train_data, output, judge, accentizer, resume, tracking, system_prompt,
                                   initial_adapter)
            _write_json(training_record, report)
        gc.collect()
        torch.cuda.empty_cache()
        report.update(_select_checkpoint(cfg, val_data, output, judge, accentizer, tracking, system_prompt))
    _write_json(output / "summary.json", report)
    return report
