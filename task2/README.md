# Русские четверостишия

Домашнее задание № 2, уровень 3. Qwen3.5-4B пишет четверостишие по теме. Можно задать ямб или хорей и одну из трёх схем рифмовки — ABAB, AABB или ABBA.

[Ноутбук](notebooks/demo.ipynb) · [Модель](https://huggingface.co/eternl/qwen35-4b-russian-poetry) · [Trackio](https://huggingface.co/spaces/eternl/russian-poetry-training) · [Результаты](SUBMISSION.md)

## Попробовать

В Linux с Python 3.12 выполните из каталога `task2`

```bash
bash scripts/setup.sh
```

Откройте ноутбук в Jupyter или VS Code, выберите ядро из `.venv` и впишите тему в последнюю ячейку. При первом запуске база и адаптер скачаются с Hugging Face. Генерация работает на GPU с BF16 и на CPU с FP32.

То же из терминала

```bash
.venv/bin/python -m poetry_rl generate --adapter eternl/qwen35-4b-russian-poetry \
  --sampling final --topic "Часовщик узнаёт старые часы по звуку из соседней комнаты"
```

## Обучение

| Этап | Данные | Шаги | LR |
|---|---|---:|---:|
| SFT на форму | 32 000 четверостиший PoeTree, один проход | 2 000 | 2e−5 |
| SFT по теме | 4 800 строф с темами, два прохода | 600 | 1e−5 |
| GRPO | 2 000 тем, по четыре ответа за проход, два прохода | 1 000 | 1e−5 |

Обучение шло на одной RTX 5080 с BF16 и LoRA ранга 16 (alpha 32). За шаг SFT модель видела 16 строф, за шаг GRPO — четыре темы по четыре ответа. Штраф KL относительно тематического SFT-адаптера — 0,04. [Данные](data/poetree-v4/README.md) · [Профиль](configs/qwen35-poetree-v4.json) · [Код SFT](poetry_rl/sft.py) · [Код GRPO](poetry_rl/training.py) · [Награда](results/submission-v4/reward.md) · [Логи](results/submission-v4/training-metrics.md)

Чтобы повторить обучение и затем пересчитать финальный тест, выполните

```bash
.venv/bin/python -m poetry_rl pipeline --profile qwen35-poetree-v4 --output-dir artifacts/reproduce-v4
.venv/bin/python -m poetry_rl evaluate-final --run-dir artifacts/reproduce-v4 --split test
```
