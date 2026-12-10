"""Pinned generator and the single prompting/decoding policy used throughout the experiment."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from .forms import choose_form, render_request


BASE_ID = "LiquidAI/LFM3-1.7B"
BASE_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
QWEN_ID = "Qwen/Qwen3.5-4B"
QWEN_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
_REVISIONS = {BASE_ID: BASE_REVISION, QWEN_ID: QWEN_REVISION}
SYSTEM_PROMPT = (
    "Напиши законченное стихотворение на русском языке на заданную тему. "
    "Выбери от одного до трёх четверостиший. В каждой строфе четыре строки. "
    "Соблюдай ритм и рифму, развивай мысль от начала к концу. "
    "Разделяй строфы пустой строкой. Выведи только стихотворение без заголовка и пояснений."
)
GENERATION = {
    "do_sample": True, "temperature": 0.9, "top_p": 1.0, "top_k": 0,
    "repetition_penalty": 1.0, "max_new_tokens": 320,
}
FINAL_GENERATION = GENERATION | {
    "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05,
}


@dataclass
class Generator:
    model: Any
    tokenizer: Any
    system_prompt: str = SYSTEM_PROMPT
    target_forms: bool = False


def model_revision(model_id):
    try:
        return _REVISIONS[model_id]
    except KeyError:
        raise ValueError(f"Unknown generator {model_id!r}. Expected one of {tuple(_REVISIONS)}.") from None


def _adapter_directory(adapter):
    path = Path(adapter).expanduser()
    if path.exists() or isinstance(adapter, Path) or path.is_absolute() or str(adapter).startswith("."):
        return path.resolve()
    # Keep Hub adapter inputs supported. Resolve all files from one immutable snapshot.
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(adapter), allow_patterns=[
        "adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "poetry_experiment.json",
    ]))


def experiment_settings(adapter):
    """Resolve the base, reward version, and exact system message saved with the adapter."""
    if adapter is None:
        return BASE_ID, "v1", SYSTEM_PROMPT
    path = _adapter_directory(adapter)
    peft = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    model_id = peft["base_model_name_or_path"]
    revision = model_revision(model_id)
    if peft.get("revision") not in (None, revision):
        raise ValueError(f"Unexpected base revision {peft['revision']!r} in {path}/adapter_config.json.")
    reward_version = "v1" if model_id == BASE_ID else "v2"
    system_prompt = SYSTEM_PROMPT
    meta = path / "poetry_experiment.json"
    if not meta.is_file():
        run_dir = path.parent
        if path.name.startswith("checkpoint-") and run_dir.name == "checkpoints":
            run_dir = run_dir.parent
        meta = run_dir / "manifest.json"
    if meta.is_file():
        manifest = json.loads(meta.read_text(encoding="utf-8"))
        if manifest.get("generator") != [model_id, revision]:
            raise ValueError(f"Generator/revision mismatch between {meta} and {path}/adapter_config.json.")
        system_prompt = manifest.get("system_prompt", SYSTEM_PROMPT)
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError(f"Invalid system prompt in {meta}.")
        if "reward" in manifest:
            from .reward import REWARD_VERSIONS, reward_spec

            spec = manifest["reward"]
            if not isinstance(spec, dict) or spec.get("version") not in REWARD_VERSIONS:
                raise ValueError(f"Unknown reward version in {meta}.")
            reward_version = spec["version"]
            expected = reward_spec(reward_version)
            for key in ("formula", "weights"):
                if key in spec and spec[key] != expected[key]:
                    raise ValueError(f"Reward {key} in {meta} disagrees with {reward_version}.")
    return model_id, reward_version, system_prompt


def resolve_experiment(adapter):
    """Return the base and reward version as used by existing notebooks."""
    model_id, reward_version, _ = experiment_settings(adapter)
    return model_id, reward_version


def messages(topic, system_prompt=SYSTEM_PROMPT):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": topic},
    ]


def _use_qwen_cpu_delta_kernels(model):
    import inspect
    from importlib.util import find_spec
    from types import FunctionType

    if find_spec("fla") is None and find_spec("causal_conv1d") is None:
        return
    from transformers.integrations.accelerate import force_accelerate_hooks
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    # Transformers 5.20 chooses these CUDA functions at import time, regardless of the model device.
    # Give only this CPU model's forward the upstream PyTorch implementations.
    forward = inspect.unwrap(Qwen3_5GatedDeltaNet.forward)
    namespace = forward.__globals__.copy()
    for name in ("causal_conv1d_fn", "causal_conv1d_update",
                 "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        wrapper = namespace[name]
        if hasattr(wrapper, "kernel_layer_name"):
            # With optional HF kernels the Transformers wrapper lives inside a callable nn.Module.
            wrapper = inspect.getclosurevars(type(wrapper).forward).nonlocals["func"]
        namespace[name] = inspect.unwrap(wrapper)
    cpu_forward = FunctionType(forward.__code__, namespace, forward.__name__, forward.__defaults__, forward.__closure__)
    cpu_forward.__kwdefaults__ = forward.__kwdefaults__
    cpu_forward = force_accelerate_hooks("conv1d")(cpu_forward)
    for layer in model.modules():
        if isinstance(layer, Qwen3_5GatedDeltaNet):
            layer.forward = cpu_forward.__get__(layer)


def load_generator(adapter: str | Path | None = None, model_id: str | None = None, *, system_prompt=None):
    target_forms = False
    if adapter is not None:
        adapter = _adapter_directory(adapter)
        inferred, reward_version, saved_prompt = experiment_settings(adapter)
        target_forms = reward_version == "v4"
        if model_id is not None and model_id != inferred:
            raise ValueError(f"Adapter uses {inferred!r}, but the requested generator is {model_id!r}.")
        model_id = inferred
        if system_prompt is not None and system_prompt != saved_prompt:
            raise ValueError("The requested system prompt differs from the adapter's saved prompt.")
        system_prompt = saved_prompt
    elif model_id is None:
        model_id = BASE_ID
    revision = model_revision(model_id)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The selected GPU does not support native BF16.")
    kwargs = {"revision": revision, "trust_remote_code": model_id == BASE_ID}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, device_map={"": str(device)}, **kwargs,
    )
    if model_id == QWEN_ID and device.type == "cpu":
        _use_qwen_cpu_delta_kernels(model)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    return Generator(model.eval(), tokenizer, SYSTEM_PROMPT if system_prompt is None else system_prompt, target_forms)


def stop_token_ids(model, tokenizer):
    """Match TRL's union of generation-config and tokenizer end-of-turn tokens."""
    configured = model.generation_config.eos_token_id
    if isinstance(configured, int):
        configured = [configured]
    return list(dict.fromkeys([*(configured or []), tokenizer.eos_token_id]))


def decode_completion(tokenizer, token_ids, eos_token_ids=None):
    """Keep reasoning delimiters (including malformed ones) for the shared reward parser."""
    stop = set(eos_token_ids or (tokenizer.eos_token_id,))
    ids = []
    for token in token_ids:
        token = int(token)
        if token in stop:
            break
        if token != tokenizer.pad_token_id:
            ids.append(token)
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def generate(generator, topics, seeds, *, system_prompt=None, forms=None, generation_kwargs=None):
    """Return one raw answer per (topic, seed), independent of input order and prior calls."""
    import torch

    model, tokenizer = generator.model, generator.tokenizer
    sampling = GENERATION | (generation_kwargs or {})
    if system_prompt is None:
        system_prompt = generator.system_prompt
    if forms is None and generator.target_forms:
        forms = [choose_form(topic, seed) for topic, seed in zip(topics, seeds, strict=True)]
    if forms is not None:
        topics = [render_request(topic, *form) for topic, form in zip(topics, forms, strict=True)]
    eos_ids = stop_token_ids(model, tokenizer)
    device = next(model.parameters()).device
    cuda_devices = [device.index] if device.type == "cuda" else []
    results = []
    with torch.inference_mode(), torch.random.fork_rng(devices=cuda_devices):
        for topic, seed in zip(topics, seeds, strict=True):
            batch = tokenizer.apply_chat_template(
                messages(topic, system_prompt), add_generation_prompt=True, enable_thinking=False,
                tokenize=True, return_tensors="pt", return_dict=True,
            ).to(device)
            torch.default_generator.manual_seed(int(seed))
            if cuda_devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(int(seed))
            ids = model.generate(
                **batch, **sampling, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
            )
            tail = ids[0, batch["input_ids"].shape[1]:].tolist()
            results.append(decode_completion(tokenizer, tail, eos_ids))
    return results
