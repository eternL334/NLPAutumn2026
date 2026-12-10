import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from poetry_rl.models import (
    BASE_ID, BASE_REVISION, FINAL_GENERATION, GENERATION, QWEN_ID, QWEN_REVISION, SYSTEM_PROMPT, Generator,
    decode_completion, experiment_settings, generate, load_generator, messages,
    model_revision, resolve_experiment, stop_token_ids,
)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class GeneratorTests(unittest.TestCase):
    def test_adapter_detection_and_portable_metadata(self):
        self.assertEqual(resolve_experiment(None), (BASE_ID, "v1"))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for path, model_id, version in (
                (root / "legacy" / "adapter", BASE_ID, "v1"),
                (root / "new" / "adapter", QWEN_ID, "v2"),
            ):
                write(path / "adapter_config.json", {"base_model_name_or_path": model_id})
                self.assertEqual(resolve_experiment(path), (model_id, version))
            checkpoint = root / "new" / "checkpoints" / "checkpoint-25"
            write(checkpoint / "adapter_config.json", {"base_model_name_or_path": QWEN_ID,
                                                      "revision": QWEN_REVISION})
            run_meta = {"generator": [QWEN_ID, QWEN_REVISION], "reward": {"version": "v1"}}
            write(root / "new" / "manifest.json", run_meta)
            self.assertEqual(resolve_experiment(checkpoint), (QWEN_ID, "v1"))
            self.assertEqual(resolve_experiment(root / "new" / "adapter"), (QWEN_ID, "v1"))
            # A portable export can be copied into an unrelated run directory.
            from poetry_rl.reward import reward_spec

            for version in ("v2", "v3", "v4"):
                write(checkpoint / "poetry_experiment.json", {**run_meta, "reward": reward_spec(version)})
                self.assertEqual(resolve_experiment(checkpoint), (QWEN_ID, version))

    def test_prompt_from_profile_checkpoint_and_portable_export(self):
        from poetry_rl.training import load_profile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prompt = "Пиши стихами.\nВыведи только ответ."
            with patch("poetry_rl.training.CONFIG_DIR", root), patch("poetry_rl.training.PROFILES", ("example",)):
                write(root / "example.json", {})
                self.assertEqual(load_profile("example")[1], SYSTEM_PROMPT)
                write(root / "example.json", {"system_prompt_file": "prompt.txt"})
                (root / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
                self.assertEqual(load_profile("example")[1], prompt)
            ckpt = root / "checkpoints" / "checkpoint-25"
            write(ckpt / "adapter_config.json", {"base_model_name_or_path": QWEN_ID})
            self.assertEqual(experiment_settings(ckpt)[2], SYSTEM_PROMPT)
            meta = {"generator": [QWEN_ID, QWEN_REVISION], "system_prompt": prompt}
            write(root / "manifest.json", meta)
            self.assertEqual(experiment_settings(ckpt)[2], prompt)
            with self.assertRaisesRegex(ValueError, "saved prompt"):
                load_generator(ckpt, system_prompt=SYSTEM_PROMPT)
            write(ckpt / "poetry_experiment.json", meta)
            (root / "manifest.json").unlink()
            self.assertEqual(experiment_settings(ckpt)[2], prompt)

    def test_generate_uses_saved_prompt_and_explicit_experiment_override(self):
        import torch
        from transformers import BatchEncoding
        from unittest.mock import Mock

        tokenizer = Mock(eos_token_id=1, pad_token_id=0)
        tokenizer.apply_chat_template.return_value = BatchEncoding({"input_ids": torch.tensor([[2]])})
        model = Mock(generation_config=SimpleNamespace(eos_token_id=1))
        model.parameters.side_effect = lambda: iter([torch.empty(1)])
        model.generate.return_value = torch.tensor([[2, 3, 1]])
        generator = Generator(model, tokenizer, "Сообщение из адаптера")
        for overrides, expected in (({}, generator.system_prompt), ({"system_prompt": "Эксперимент"}, "Эксперимент")):
            generate(generator, ["Тема"], [42], **overrides)
            self.assertEqual(tokenizer.apply_chat_template.call_args.args[0], messages("Тема", expected))
        for sampling in (FINAL_GENERATION, GENERATION):
            generate(generator, ["Тема"], [42], generation_kwargs=sampling)
            self.assertEqual({k: model.generate.call_args.kwargs[k] for k in sampling}, sampling)
            self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"])

    def test_paired_evaluation_loads_both_policies_with_same_prompt(self):
        from poetry_rl.evaluation import _key, _run_generation

        with tempfile.TemporaryDirectory() as temp, patch("poetry_rl.evaluation.load_generator") as load, \
                patch("poetry_rl.evaluation.generate", return_value=["Стих"]):
            root = Path(temp)
            expected = {}
            for policy in ("base", "adapter"):
                row = {"policy": policy, "id": "test", "topic": "Тема", "seed": 42}
                expected[_key(row)] = row
            adapter = root / "adapter"
            prompt = "Промпт обучения"
            _run_generation(root, adapter, QWEN_ID, expected, prompt)
            self.assertEqual([c.args[0] for c in load.call_args_list], [None, adapter])
            self.assertEqual([c.kwargs["system_prompt"] for c in load.call_args_list], [prompt, prompt])

    def test_inconsistent_model_identity_is_rejected_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            adapter = root / "adapter"
            write(adapter / "adapter_config.json", {"base_model_name_or_path": BASE_ID, "revision": BASE_REVISION})
            with self.assertRaises(ValueError):
                load_generator(adapter, QWEN_ID)
            write(root / "manifest.json", {"generator": [QWEN_ID, QWEN_REVISION]})
            with self.assertRaises(ValueError):
                resolve_experiment(adapter)
            for bad in ({"generator": [BASE_ID, "main"]},
                        {"generator": [BASE_ID, BASE_REVISION], "reward": {"version": "unrecognized"}},
                        {"generator": [BASE_ID, BASE_REVISION], "reward": {"version": "v1", "formula": "R=0"}},
                        {"generator": [BASE_ID, BASE_REVISION], "reward": {"version": "v2", "weights": {"H": 1.0}}}):
                write(adapter / "poetry_experiment.json", bad)
                with self.assertRaises(ValueError):
                    resolve_experiment(adapter)
            write(adapter / "adapter_config.json", {"base_model_name_or_path": QWEN_ID, "revision": "main"})
            with self.assertRaises(ValueError):
                resolve_experiment(adapter)
            with self.assertRaises(ValueError):
                model_revision("Qwen/unknown")

    def test_all_supported_end_tokens_are_respected(self):
        tokenizer = SimpleNamespace(eos_token_id=1, pad_token_id=0,
                                    decode=lambda ids, **kwargs: ids)
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[1, 2]))
        ends = stop_token_ids(model, tokenizer)
        self.assertEqual(ends, [1, 2])
        self.assertEqual(decode_completion(tokenizer, [7, 0, 3, 2, 5], ends), [7, 3])

    def test_official_multimodal_checkpoint_loads_only_text_and_roundtrips_lora(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration

        config = Qwen3_5Config(
            text_config=dict(vocab_size=16, hidden_size=32, intermediate_size=64, head_dim=16,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                             linear_num_key_heads=2, linear_num_value_heads=2,
                             linear_key_head_dim=8, linear_value_head_dim=8,
                             layer_types=["linear_attention", "full_attention"],
                             pad_token_id=0, eos_token_id=1, tie_word_embeddings=True),
            vision_config=dict(depth=1, hidden_size=32, out_hidden_size=32, intermediate_size=64,
                               num_heads=2, num_position_embeddings=16),
            tie_word_embeddings=True,
        )
        with tempfile.TemporaryDirectory() as temp, chdir(temp), patch("torch.cuda.is_available", return_value=False):
            # The pinned Hub ID resolves locally to a full-format checkpoint for this test.
            snapshot = Path(QWEN_ID)
            reference = Qwen3_5ForConditionalGeneration(config)
            reference.save_pretrained(snapshot)
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "<unk>": 2}, unk_token="<unk>")),
                pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
            )
            tokenizer.save_pretrained(snapshot)
            generator = load_generator(model_id=QWEN_ID)
            self.assertEqual(type(generator.model).__name__, "Qwen3_5ForCausalLM")
            self.assertFalse(any("visual" in name for name, _ in generator.model.named_modules()))
            self.assertEqual(generator.tokenizer.padding_side, "left")
            # CPU inference must still work when the CUDA delta-rule and convolution packages are installed.
            with torch.inference_mode():
                tokens = torch.tensor([[2, 3, 4, 5]])
                prompt = generator.model(input_ids=tokens[:, :-1], use_cache=True)
                decoded = generator.model(input_ids=tokens[:, -1:], past_key_values=prompt.past_key_values)
                full = generator.model(input_ids=tokens, use_cache=False)
            self.assertTrue(torch.isfinite(decoded.logits).all())
            torch.testing.assert_close(decoded.logits[:, -1], full.logits[:, -1], rtol=1e-4, atol=1e-5)
            expected = reference.model.language_model.state_dict()
            actual = generator.model.model.state_dict()
            self.assertEqual(expected.keys(), actual.keys())
            for key, tensor in expected.items():
                torch.testing.assert_close(actual[key], tensor, rtol=0, atol=0)
            torch.testing.assert_close(generator.model.lm_head.weight, reference.lm_head.weight, rtol=0, atol=0)
            adapter = Path(temp) / "adapter"
            lora = get_peft_model(generator.model, LoraConfig(
                r=2, task_type="CAUSAL_LM", target_modules="all-linear", revision=QWEN_REVISION,
            ))
            with torch.no_grad():
                for name, param in lora.named_parameters():
                    if "lora_B" in name:
                        param.fill_(0.25)
            lora.save_pretrained(adapter)
            from poetry_rl.training import _save_adapter_metadata

            prompt = "Проверь созвучия строк."
            _save_adapter_metadata(adapter, QWEN_ID, "v2", prompt)
            reloaded = load_generator(adapter)
            self.assertEqual(reloaded.system_prompt, prompt)
            current = dict(reloaded.model.named_parameters())
            trained = {k: v for k, v in lora.named_parameters() if "lora_B" in k}
            self.assertTrue(trained)
            for key, param in trained.items():
                torch.testing.assert_close(current[key], param, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
