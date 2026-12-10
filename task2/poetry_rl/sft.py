"""Supervised LoRA on complete Russian poems with loss on the answer and EOS."""

import gc
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from .models import GENERATION, experiment_settings, load_generator, messages, model_revision
from .tracking import open_run
from .training import (
    _append_rows, _fsync_path, _lora_config, _read_rows, _save_adapter_metadata,
    _trainable_digest, _write_json, profile_prompt,
)


def encode_poem(row, tokenizer, system_prompt):
    """Match the exact chat prefix used by generate(), mask it, and stop at end-of-turn."""
    if "metre" in row:
        from .forms import render_request

        request = render_request(row.get("topic", ""), row["metre"], row["scheme"])
    else:
        request = row["topic"]
    prompt = messages(request, system_prompt)
    kwargs = dict(tokenize=True, enable_thinking=False, return_dict=False)
    prefix = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, **kwargs)
    poem = row["poem"]
    full = tokenizer.apply_chat_template(prompt + [{"role": "assistant", "content": poem}], **kwargs)
    if full[:len(prefix)] != prefix:
        raise ValueError(f"{row['id']}: SFT tokenization differs from the inference prompt.")
    answer = full[len(prefix):]
    eos = tokenizer.eos_token_id
    if eos not in answer:
        raise ValueError(f"{row['id']}: missing assistant end-of-turn token.")
    # Qwen puts a newline after the end-of-turn delimiter. It belongs to the chat template.
    answer = answer[:answer.index(eos) + 1]
    decoded = tokenizer.decode(answer[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if not decoded.strip() or decoded != poem or len(answer) > GENERATION["max_new_tokens"]:
        raise ValueError(f"{row['id']}: the full poem must fit and roundtrip before EOS.")
    return {"input_ids": prefix + answer, "labels": [-100] * len(prefix) + answer}


def _datasets(directory, cfg):
    rows = {}
    digests = {}
    seen_ids, seen_poems = set(), set()
    for name in ("train", "validation"):
        path = directory / f"{name}.jsonl"
        with path.open("rb") as file:
            digests[name] = hashlib.file_digest(file, "sha256").hexdigest()
        split = _read_rows(path)
        if not split:
            raise ValueError(f"Empty SFT split: {path}")
        required = ["id", "author_id", "poem"]
        if cfg.get("sft_stage") != "form":
            required.append("topic")
        if cfg.get("target_forms"):
            required.extend(("metre", "scheme"))
        for row in split:
            if any(not isinstance(row.get(k), str) or not row[k].strip()
                   for k in required):
                raise ValueError(f"Invalid SFT record in {path}")
            if cfg.get("sft_stage") == "form" and row.get("topic"):
                raise ValueError(f"Unexpected topic in form-only SFT example {row['id']}")
            normalized_poem = " ".join(row["poem"].casefold().replace("ё", "е").split())
            if row["id"] in seen_ids or normalized_poem in seen_poems:
                raise ValueError(f"Duplicate SFT record: {row['id']}")
            seen_ids.add(row["id"])
            seen_poems.add(normalized_poem)
        rows[name] = split
    if {r["author_id"] for r in rows["train"]} & {r["author_id"] for r in rows["validation"]}:
        raise ValueError("SFT train and validation must use disjoint authors.")
    for name, split in rows.items():
        limit = cfg.get(f"{name}_limit", len(split))
        if not 1 <= limit <= len(split):
            raise ValueError(f"Invalid SFT {name} limit {limit} for {len(split)} records.")
        rows[name] = split[:limit]
    return rows, digests


def _sft_schedule(cfg, train_size):
    micro_batch = cfg.get("micro_batch", 1)
    accumulation = cfg.get("gradient_accumulation", 4)
    epochs = cfg.get("epochs", 1)
    steps = cfg["max_steps"]
    if any(type(value) is not int or value < 1 for value in (micro_batch, accumulation, epochs, steps)):
        raise ValueError("SFT batch size, accumulation, epochs and optimizer steps must be positive integers.")
    effective_batch = micro_batch * accumulation
    if train_size % effective_batch or train_size * epochs != steps * effective_batch:
        raise ValueError(f"SFT schedule needs {epochs} complete epochs of {train_size} poems "
                         f"at {effective_batch} poems per update; configured {steps} optimizer steps.")
    return micro_batch, accumulation


def _restore_sft_metrics(path, state):
    """Rebuild the committed log from TrainerState, checking the intact on-disk prefix."""
    history = [r for r in state["log_history"] if "loss" in r or "eval_loss" in r]
    if [r["step"] for r in history if "loss" in r] != list(range(1, state["global_step"] + 1)):
        raise ValueError("SFT checkpoint does not contain every training loss.")
    if path.exists():
        with path.open("rb") as source:
            for expected, line in zip(history, source):
                if not line.endswith(b"\n"):  # Torn final append, recover from the optimizer checkpoint.
                    break
                if json.loads(line) != expected:
                    raise ValueError(f"SFT log differs from checkpoint at step {expected['step']}")
    tmp = path.with_suffix(".rewind")
    with tmp.open("w", encoding="utf-8") as file:
        for row in history:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)
    _fsync_path(path.parent)


def _commit_sft_checkpoint(checkpoint, metrics_path, model_id, reward_version, prompt, **metadata):
    # The driver recognizes poetry_experiment.json as the last file of a full checkpoint.
    # File close alone loses optimizer weights and journal entries on abrupt WSL termination.
    for path in checkpoint.iterdir():
        if path.is_file():
            _fsync_path(path)
    _fsync_path(metrics_path)
    _fsync_path(checkpoint)
    _fsync_path(checkpoint.parent)
    _fsync_path(metrics_path.parent)
    _save_adapter_metadata(checkpoint, model_id, reward_version, prompt, **metadata)


def _publish_sft(output, source, result):
    """Expose the complete adapter before writing the stage completion record."""
    with tempfile.TemporaryDirectory(dir=output, prefix=".export-") as work:
        staged = Path(work) / "adapter"
        staged.mkdir()
        for name in ("adapter_model.safetensors", "adapter_config.json", "poetry_experiment.json"):
            shutil.copyfile(source / name, staged / name)
            _fsync_path(staged / name)
        with (staged / "adapter_model.safetensors").open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != result["adapter_sha256"]:
            raise ValueError("Exported SFT weights differ from their final checkpoint.")
        _fsync_path(staged)
        dest = output / "adapter"
        if dest.exists():
            # A previous interrupted export can have empty files. Keep it until the
            # replacement is fully written. The stage completion record is written last.
            dest.rename(Path(work) / "old-adapter")
        try:
            staged.replace(dest)
        except OSError:
            if (Path(work) / "old-adapter").exists():
                (Path(work) / "old-adapter").replace(dest)
            raise
        _fsync_path(output)
    _write_json(output / "summary.json", result)


def _validated_losses(history, steps):
    train = [r for r in history if "loss" in r]
    val = [r for r in history if "eval_token_nll" in r]
    if [r["step"] for r in train] != list(range(1, steps + 1)):
        raise RuntimeError("SFT training history is incomplete.")
    if not val or val[-1]["step"] != steps:
        raise RuntimeError("SFT needs a final validation evaluation.")
    if any(not math.isfinite(r["loss"]) for r in train) or any(not math.isfinite(r["eval_token_nll"]) for r in val):
        raise RuntimeError("Nonfinite SFT loss.")
    return {"train_loss_last": train[-1]["loss"], "validation_token_nll": val[-1]["eval_token_nll"]}


def train_sft(cfg, output, data_dir, resume=None, initial_adapter=None):
    """Train a fresh LoRA or start a new optimizer on the exported form adapter."""
    from .sft_snapshot import read_snapshot, write_snapshot

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("The SFT profile uses one training GPU.")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_id = cfg["generator"]
    system_prompt = profile_prompt(cfg)
    stage = "sft-form" if cfg.get("sft_stage") == "form" else "sft"
    if (initial_adapter is not None) != (cfg.get("sft_stage") == "topic"):
        raise ValueError("The thematic stage of two-stage SFT requires an initial form adapter.")
    provenance = {}
    if cfg.get("target_forms"):
        provenance["target_forms"] = True
    if initial_adapter is not None:
        initial_adapter = Path(initial_adapter).resolve()
        if experiment_settings(initial_adapter) != (model_id, cfg["reward_version"], system_prompt):
            raise ValueError("Form adapter has a different generator, reward version or prompt.")
        metadata = json.loads((initial_adapter / "poetry_experiment.json").read_text())
        if metadata["stage"] != "sft-form":
            raise ValueError("The thematic stage must continue the form SFT adapter.")
        with (initial_adapter / "adapter_model.safetensors").open("rb") as file:
            provenance["initial_adapter_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        report = json.loads((initial_adapter.parent / "summary.json").read_text())
        if report["adapter_sha256"] != provenance["initial_adapter_sha256"]:
            raise ValueError("Form adapter weights differ from their training report.")
    learning_rate = cfg.get("lr", 5e-5)
    rows, digests = _datasets(Path(data_dir), cfg)
    micro_batch, accumulation = _sft_schedule(cfg, len(rows["train"]))
    manifest = {
        "stage": stage, "config": cfg, "generator": [model_id, model_revision(model_id)],
        "system_prompt": system_prompt, "data_sha256": digests,
        "samples": {k: len(v) for k, v in rows.items()}, "completion_only_loss": True,
        "lora": {"rank": 16, "alpha": 32, "dropout": 0, "targets": "all-linear"},
        "sft": {"micro_batch": micro_batch, "gradient_accumulation": accumulation, "lr": learning_rate,
                "scheduler": "cosine", "warmup_steps": cfg["warmup_steps"]},
        **provenance,
    }
    run_name = f"{output.parent.name}-{output.name}"
    metrics_path = output / "metrics.jsonl"
    restored_step = 0
    snapshot = output / "final-snapshot"
    receipt = snapshot / "evaluation.json"
    saved = None
    if resume is None:
        if any(output.iterdir()):
            raise FileExistsError(f"Run directory already contains files: {output}")
        _write_json(output / "manifest.json", manifest)
    else:
        resume = Path(resume).resolve()
        if json.loads((output / "manifest.json").read_text()) != manifest:
            raise ValueError("SFT checkpoint differs in data, model, prompt or training settings.")
        if resume == snapshot:
            saved = read_snapshot(output)
            if saved is None or saved["summary"]["steps"] != cfg["max_steps"]:
                raise ValueError("Final SFT snapshot does not match the final training step.")
            if initial_adapter is not None and saved["summary"]["initial_adapter_digest"] != report["final_adapter_digest"]:
                raise ValueError("Final thematic snapshot was initialized from a different form adapter.")
            trainer_state = {"global_step": cfg["max_steps"], "log_history": list(saved["history"])}
            if receipt.is_file():
                completed = json.loads(receipt.read_text())
                trainer_state["log_history"].append(completed["evaluation"])
                _restore_sft_metrics(metrics_path, trainer_state)
                expected = saved["summary"] | _validated_losses(trainer_state["log_history"], cfg["max_steps"])
                if any(completed["summary"][key] != value for key, value in expected.items()):
                    raise ValueError("Final SFT validation receipt differs from the training history.")
                _publish_sft(output, snapshot, completed["summary"])
                return completed["summary"]
        else:
            if resume.parent != output / "checkpoints" or not (resume / "trainer_state.json").is_file():
                raise ValueError("SFT resume requires an optimizer checkpoint from this run.")
            trainer_state = json.loads((resume / "trainer_state.json").read_text())
        restored_step = trainer_state["global_step"]
        if resume != snapshot and any(int(p.name.split("-")[-1]) > restored_step for p in resume.parent.glob("checkpoint-*")):
            raise ValueError("Resume from the newest SFT checkpoint.")
        # The checkpoint records the order of both training and validation callbacks.
        _restore_sft_metrics(metrics_path, trainer_state)
        run_name += f"-from-{restored_step}-{uuid.uuid4().hex[:6]}"

    import torch
    from datasets import Dataset
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The configured SFT stage requires CUDA with native BF16.")
    set_seed(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    generator = load_generator(model_id=model_id, system_prompt=system_prompt)
    model = generator.model
    peft = _lora_config(model_id)
    if initial_adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(initial_adapter), is_trainable=True)
        peft = None
    # Store labels explicitly. The TRL collator pads labels with -100 and never truncates the ending.
    data = {k: Dataset.from_list([encode_poem(r, generator.tokenizer, system_prompt) for r in split])
            for k, split in rows.items()}
    args = SFTConfig(
        output_dir=str(output / "checkpoints"), bf16=True, fp16=False,
        max_steps=cfg["max_steps"], per_device_train_batch_size=micro_batch,
        gradient_accumulation_steps=accumulation,
        per_device_eval_batch_size=1, learning_rate=learning_rate, lr_scheduler_type="cosine",
        warmup_steps=cfg["warmup_steps"], gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, max_length=None,
        completion_only_loss=True, dataset_kwargs={"skip_prepare_dataset": True},
        save_strategy="steps", save_steps=cfg["save_steps"], eval_strategy="steps",
        eval_steps=cfg["save_steps"], logging_steps=1, report_to="none",
        prediction_loss_only=True, seed=cfg["seed"], data_seed=cfg["seed"],
    )

    teardown = {}

    def mark_teardown(phase):
        # A WSL VM failure can discard the end of stdout even after Python flushes.
        teardown[phase] = time.time()
        _write_json(output / "teardown.json", {"run": run_name, "pid": os.getpid(), "events": teardown})

    class LogSFT(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            nonlocal saved, result
            if logs and ("loss" in logs or "eval_loss" in logs):
                row = {"step": state.global_step, **logs}
                _append_rows(metrics_path, [row])
                if state.global_step == cfg["max_steps"] and "loss" in logs:
                    summary = model_summary(trainer.model)
                    saved = {"summary": summary, "history": list(state.log_history),
                             "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
                             "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}
                    write_snapshot(output, trainer.model, state.global_step, saved)
                if state.global_step == cfg["max_steps"] and "eval_loss" in logs and saved is not None:
                    result = finish_report(snapshot, saved["summary"], [*saved["history"], row])
                    _fsync_path(metrics_path)
                    _save_adapter_metadata(snapshot, model_id, cfg["reward_version"], system_prompt,
                                           stage=stage, **provenance)
                    _write_json(receipt, {"evaluation": row, "summary": result})
                    _publish_sft(output, snapshot, result)
                    mark_teardown("adapter_published")
                    # The last update and its eval are committed. There is no next
                    # optimizer step to resume, so skip the redundant optimizer save.
                    control.should_save = False
                tracking.log(dict(logs), step=state.global_step)

        def on_save(self, args, state, control, **kwargs):
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            _commit_sft_checkpoint(checkpoint, metrics_path, model_id, cfg["reward_version"],
                                   system_prompt, stage=stage, **provenance)

    class TokenEvalSFTTrainer(SFTTrainer):
        """The default eval_loss averages sequence means; also report token-weighted answer NLL."""
        def evaluation_loop(self, *args, **kwargs):
            self.eval_token_loss = []
            result = super().evaluation_loop(*args, **kwargs)
            total_tokens = sum(n for n, _ in self.eval_token_loss)
            if total_tokens:
                result.metrics["eval_token_nll"] = sum(loss for _, loss in self.eval_token_loss) / total_tokens
            return result

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if not model.training:
                count = int((inputs["labels"][:, 1:] != -100).sum().item())
            result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            if not model.training:
                loss = result[0] if return_outputs else result
                self.eval_token_loss.append((count, count * loss.detach().item()))
            return result

    def model_summary(policy):
        after = _trainable_digest(policy)
        if before == after:
            raise RuntimeError("SFT did not update its trainable parameters.")
        return {
            "stage": stage, "steps": cfg["max_steps"], "initial_adapter_digest": before,
            "final_adapter_digest": after,
            "trainable_parameters": sum(p.numel() for p in policy.parameters() if p.requires_grad),
            **provenance,
        }

    def finish_report(source, summary, history):
        with (source / "adapter_model.safetensors").open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        peaks = saved or {}
        return {**summary, **_validated_losses(history, cfg["max_steps"]), "adapter_sha256": digest,
                "training_seconds_this_invocation": time.monotonic() - started,
                "peak_cuda_memory_bytes": max(torch.cuda.max_memory_allocated(), peaks.get("peak_cuda_memory_bytes", 0)),
                "peak_cuda_reserved_bytes": max(torch.cuda.max_memory_reserved(), peaks.get("peak_cuda_reserved_bytes", 0))}

    result = None
    with open_run(run_name, output.parent.name, manifest) as tracking:
        for record in _read_rows(metrics_path):
            tracking.log({k: v for k, v in record.items() if k != "step"}, step=record["step"])
        trainer = TokenEvalSFTTrainer(
            model=model, processing_class=generator.tokenizer, args=args,
            train_dataset=data["train"], eval_dataset=data["validation"],
            peft_config=peft, callbacks=[LogSFT()],
        )
        before = _trainable_digest(trainer.model)
        if initial_adapter is not None and before != report["final_adapter_digest"]:
            raise RuntimeError("The thematic SFT policy did not initialize with the form-stage parameters.")
        started = time.monotonic()
        if restored_step == cfg["max_steps"]:
            trainer.model.load_adapter(str(resume), adapter_name="default", is_trainable=True)
            if saved is None:
                # Final optimizer checkpoints produced before the pre-evaluation snapshot.
                result = finish_report(resume, model_summary(trainer.model), _read_rows(metrics_path))
                _publish_sft(output, resume, result)
                mark_teardown("adapter_published")
            else:
                if (before != saved["summary"]["initial_adapter_digest"] or
                        _trainable_digest(trainer.model) != saved["summary"]["final_adapter_digest"]):
                    raise ValueError("Reloaded SFT snapshot does not match the measured adapter parameters.")
                trainer.state.global_step = restored_step
                trainer.state.epoch = cfg.get("epochs", 1)
                trainer.state.log_history = list(saved["history"])
                trainer.evaluate()
        else:
            trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        if result is None:
            raise RuntimeError("SFT finished without its final validation and adapter export.")
        mark_teardown("trainer_finished")
    mark_teardown("trackio_finished")
    cuda_active = torch.cuda.is_initialized()
    if cuda_active:
        torch.cuda.synchronize()
        mark_teardown("cuda_synchronized")
    # LogSFT closes over trainer, which in turn owns this callback, the model and
    # the optimizer. Drop that cycle and both model aliases while CUDA is live.
    del trainer, model, generator
    gc.collect()
    mark_teardown("training_objects_released")
    if cuda_active:
        torch.cuda.empty_cache()
        mark_teardown("cuda_cache_released")
    return result
