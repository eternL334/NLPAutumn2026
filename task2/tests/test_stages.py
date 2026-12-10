"""Regression cases for completion-only labels and SFT-reference GRPO resume."""
from pathlib import Path
import tempfile
import unittest

from poetry_rl.sft import encode_poem
from poetry_rl.training import _policy_trainer_class, _trainable_digest, grpo_batch_settings, load_profile


class StagesTest(unittest.TestCase):
    def test_completion_and_eos_only_and_padding_ignored(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

        vocab = {s: i for i, s in enumerate(["<pad>", "<unk>", "<e>", "<a>", "стих", "тема", "слово"])}
        raw = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        raw.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<e>", pad_token="<pad>",
                                      unk_token="<unk>", additional_special_tokens=["<a>"])
        tok.chat_template = ("{% for m in messages %}{% if m.role == 'assistant' %}<a>{% endif %}"
                             "{{ m.content }}<e>{% endfor %}{% if add_generation_prompt %}<a>{% endif %}")
        data = [encode_poem({"id": "k", "topic": "тема", "poem": s}, tok, "стих")
                for s in ["слово", "слово слово"]]
        batch = DataCollatorForLanguageModeling(pad_token_id=tok.pad_token_id)(data)
        labels = batch["labels"].tolist()
        self.assertEqual([x for x in labels[0] if x != -100], [vocab["слово"], tok.eos_token_id])
        self.assertEqual(labels[0][-1], -100)
        self.assertEqual(labels[1][-3:], [vocab["слово"], vocab["слово"], tok.eos_token_id])
        with self.assertRaisesRegex(ValueError, "fit and roundtrip"):
            encode_poem({"id": "long", "topic": "тема", "poem": " ".join(["слово"] * 320)}, tok, "стих")

    def test_policy_checkpoint_restores_default_without_changing_shared_reference(self):
        import torch
        from datasets import Dataset
        from peft import get_peft_model, LoraConfig, PeftModel
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        from trl import GRPOConfig

        torch.manual_seed(77)
        base_config = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                  num_attention_heads=2, num_key_value_heads=1, pad_token_id=0, eos_token_id=1)
        words = Tokenizer(WordLevel({"<pad>": 0, "<e>": 1, "<u>": 2}, unk_token="<u>"))
        token = PreTrainedTokenizerFast(tokenizer_object=words, eos_token="<e>", pad_token="<pad>", unk_token="<u>")
        token.chat_template = "{{ messages[0].content }}"
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            backbone = LlamaForCausalLM(base_config)
            backbone.save_pretrained(d / "base")
            model = get_peft_model(backbone,
                                   LoraConfig(task_type="CAUSAL_LM", r=2, target_modules=["q_proj"]))
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if "lora_B" in name:
                        parameter.fill_(0.25)
            model.save_pretrained(d / "sft")

            dataset = Dataset.from_dict({"prompt": ["стих"] * 8, "id": list(range(8))})
            config, _ = load_profile("qwen35-poetree-v4")
            batch = grpo_batch_settings(config)
            self.assertEqual(batch, {"micro_batch": 4, "gradient_accumulation": 4, "group_size": 4})

            def trainer(run_dir, recorded_prompts, resumed_step=0):
                backbone = LlamaForCausalLM.from_pretrained(d / "base")
                agent = PeftModel.from_pretrained(backbone, d / "sft", is_trainable=True)
                args = GRPOConfig(output_dir=str(run_dir), use_cpu=True, bf16=False, fp16=False,
                                  per_device_train_batch_size=batch["micro_batch"],
                                  gradient_accumulation_steps=batch["gradient_accumulation"],
                                  num_generations=batch["group_size"],
                                  generation_batch_size=batch["micro_batch"] * batch["gradient_accumulation"],
                                  beta=0.04, report_to="none",
                                  gradient_checkpointing=False, max_steps=8, max_completion_length=4,
                                  save_steps=1, logging_steps=1, disable_tqdm=True, remove_unused_columns=False)

                def reward(completions, id, **kwargs):
                    self.assertEqual(len(id), 16)
                    prompts = id[::4]
                    self.assertEqual(len(set(prompts)), 4)
                    self.assertEqual(id, [prompt for prompt in prompts for _ in range(4)])
                    recorded_prompts.append(prompts)
                    return [float(i % 4) for i in range(len(completions))]

                return _policy_trainer_class(resumed_step=resumed_step)(
                    model=agent, args=args, processing_class=token, train_dataset=dataset, reward_funcs=reward)

            uninterrupted_prompts = []
            continuous = trainer(d / "continuous", uninterrupted_prompts)
            ref_hash = _trainable_digest(continuous.model, reference=True)
            self.assertEqual(ref_hash, _trainable_digest(continuous.model))
            self.assertIsNone(continuous.ref_model)
            continuous.train()
            final_policy = _trainable_digest(continuous.model)
            self.assertNotEqual(final_policy, ref_hash)
            self.assertEqual(len(uninterrupted_prompts), 8)
            for start in range(0, 8, 2):
                self.assertCountEqual(uninterrupted_prompts[start] + uninterrupted_prompts[start + 1], range(8))
            self.assertNotEqual(uninterrupted_prompts[:2], uninterrupted_prompts[2:4])

            # Resume on an epoch boundary as well as partway through the next epoch.
            for step in (4, 5):
                with self.subTest(step=step):
                    checkpoint = d / "continuous" / f"checkpoint-{step}"
                    self.assertFalse((checkpoint / "ref").exists())
                    for file in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                        self.assertTrue((checkpoint / file).is_file())
                    resumed_prompts = []
                    fresh = trainer(d / f"resume-{step}", resumed_prompts, resumed_step=step)
                    fresh.train(resume_from_checkpoint=str(checkpoint))
                    self.assertEqual(fresh.state.global_step, 8)
                    self.assertEqual(fresh.lr_scheduler.last_epoch, 8)
                    self.assertEqual(resumed_prompts, uninterrupted_prompts[step:])
                    self.assertEqual(_trainable_digest(fresh.model), final_policy)
                    self.assertEqual(_trainable_digest(fresh.model, reference=True), ref_hash)
                    self.assertFalse(any(p.requires_grad and ".ref." in n for n, p in fresh.model.named_parameters()))
