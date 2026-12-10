import hashlib
import json
import tempfile
import unittest
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from poetry_rl import sft
from poetry_rl.sft_snapshot import write_snapshot


class SFTDurabilityTests(unittest.TestCase):
    def test_committed_checkpoint_history_restores_missing_validation_tail(self):
        state = {"global_step": 1, "log_history": [
            {"step": 1, "loss": 1.5}, {"step": 1, "eval_loss": 2.0, "eval_token_nll": 2.1},
        ]}
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "metrics.jsonl"
            path.write_bytes(b'{"step":1,"loss":1.5}\n{"step":1,"eval_loss":2.')
            sft._restore_sft_metrics(path, state)
            self.assertEqual(sft._read_rows(path), state["log_history"])
            path.write_bytes(b'{"step":1,"loss":99.0}\n')
            with self.assertRaisesRegex(ValueError, "differs from checkpoint"):
                sft._restore_sft_metrics(path, state)

    def test_final_update_survives_loss_of_eval_and_then_of_export(self):
        """Exercise actual Trainer callbacks on a tiny CPU model, including both recovery paths."""
        import torch
        import trl
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
            root = Path(work)
            run = root / "sft"
            directory = root / "corpus"
            directory.mkdir()
            for name, poem in (("train", "стих"), ("validation", "слово")):
                row = dict(id=name, author_id=name, topic="тема", poem=poem)
                (directory / (name + ".jsonl")).write_text(json.dumps(row) + "\n")
            model_id = "Qwen/Qwen3.5-4B"
            cfg = dict(generator=model_id, max_steps=1, save_steps=1, seed=3, reward_version="v2",
                       micro_batch=1, gradient_accumulation=1, warmup_steps=0)
            vocab = {s: i for i, s in enumerate(["<pad>", "<unk>", "<e>", "<a>", "стих", "тема", "слово"])}
            words = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
            words.pre_tokenizer = Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=words, eos_token="<e>", pad_token="<pad>",
                                          unk_token="<unk>", additional_special_tokens=["<a>"])
            tok.chat_template = ("{% for m in messages %}{% if m.role == 'assistant' %}<a>{% endif %}"
                                 "{{ m.content }}<e>{% endfor %}{% if add_generation_prompt %}<a>{% endif %}")
            base = root / "base"
            LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1)).save_pretrained(base)
            stack.enter_context(patch.object(sft, "open_run", side_effect=lambda *a, **k: nullcontext(Mock())))
            loader = stack.enter_context(patch.object(sft, "load_generator", side_effect=lambda **k: SimpleNamespace(
                model=LlamaForCausalLM.from_pretrained(base), tokenizer=tok)))
            original_config = trl.SFTConfig
            stack.enter_context(patch.object(trl, "SFTConfig", side_effect=lambda **k:
                original_config(**(k | dict(use_cpu=True, bf16=False, gradient_checkpointing=False,
                                            disable_tqdm=True, dataloader_pin_memory=False)))))
            stack.enter_context(patch.object(torch.cuda, "is_bf16_supported", return_value=True))
            stack.enter_context(patch.object(torch.cuda, "reset_peak_memory_stats"))
            def authorize_cpu_trial():
                # The production device check is first; Trainer itself runs on CPU.
                sequence = iter([True])
                return patch.object(torch.cuda, "is_available", side_effect=lambda: next(sequence, False))

            def interrupted_save(*args):
                write_snapshot(*args)
                raise InterruptedError("before validation")

            with authorize_cpu_trial(), patch("poetry_rl.sft_snapshot.write_snapshot", side_effect=interrupted_save):
                with self.assertRaisesRegex(InterruptedError, "before validation"):
                    sft.train_sft(cfg, run, directory)
            snapshot = run / "final-snapshot"
            self.assertTrue((snapshot / "snapshot.json").is_file())
            self.assertFalse((snapshot / "evaluation.json").exists())
            self.assertFalse((run / "checkpoints" / "checkpoint-1").exists())
            with authorize_cpu_trial(), patch.object(sft, "_publish_sft", side_effect=InterruptedError("before export")):
                with self.assertRaisesRegex(InterruptedError, "before export"):
                    sft.train_sft(cfg, run, directory, resume=snapshot)
            self.assertTrue((snapshot / "evaluation.json").is_file())
            self.assertFalse((run / "summary.json").exists())
            with (run / "metrics.jsonl").open("rb+") as f:
                f.truncate(10)
            loads = loader.call_count
            with patch.object(torch.cuda, "is_initialized", side_effect=AssertionError("CPU publication requested CUDA")):
                result = sft.train_sft(cfg, run, directory, resume=snapshot)
            self.assertEqual(loader.call_count, loads)
            self.assertFalse((run / "teardown.json").exists())
            self.assertEqual(result["steps"], 1)
            self.assertGreater(result["validation_token_nll"], 0)
            self.assertNotEqual(result["initial_adapter_digest"], result["final_adapter_digest"])
            expected = hashlib.sha256((snapshot / "adapter_model.safetensors").read_bytes()).hexdigest()
            self.assertEqual(expected, result["adapter_sha256"])
            self.assertEqual(result, json.loads((run / "summary.json").read_text()))
            self.assertEqual(len(sft._read_rows(run / "metrics.jsonl")), 2)

            completed = root / "continuous"
            finished = False
            models = []

            def observed_loader(**kwargs):
                model = LlamaForCausalLM.from_pretrained(base)
                models.append(weakref.ref(model))
                return SimpleNamespace(model=model, tokenizer=tok)

            def events():
                return list(json.loads((completed / "teardown.json").read_text())["events"])

            @contextmanager
            def tracked(*args):
                nonlocal finished
                yield Mock()
                self.assertEqual(events(), ["adapter_published", "trainer_finished"])
                finished = True

            def synchronize():
                self.assertEqual(events()[-1], "trackio_finished")
                self.assertIsNotNone(models[0]())

            def empty_cache():
                if finished:
                    self.assertEqual(events()[-1], "training_objects_released")
                    self.assertIsNone(models[0]())

            loader.side_effect = observed_loader
            # Run the real Trainer on CPU; expose the simulated CUDA context only
            # once Trackio has returned, to exercise both explicit teardown calls.
            with (authorize_cpu_trial(), patch.object(sft, "open_run", side_effect=tracked),
                  patch.object(torch.cuda, "is_initialized", side_effect=lambda: finished),
                  patch.object(torch.cuda, "synchronize", side_effect=synchronize),
                  patch.object(torch.cuda, "empty_cache", side_effect=empty_cache)):
                outcome = sft.train_sft(cfg | {"max_steps": 2, "epochs": 2}, completed, directory)
            self.assertEqual(events(), ["adapter_published", "trainer_finished", "trackio_finished",
                                        "cuda_synchronized", "training_objects_released", "cuda_cache_released"])
            self.assertEqual(outcome["steps"], 2)
            first = completed / "checkpoints" / "checkpoint-1"
            self.assertTrue((first / "optimizer.pt").is_file())
            self.assertTrue((first / "poetry_experiment.json").is_file())
            self.assertFalse((first.parent / "checkpoint-2").exists())
            self.assertEqual(outcome, json.loads((completed / "summary.json").read_text()))
