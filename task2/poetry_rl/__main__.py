"""Command-line entry points. Run from task2 with python -m poetry_rl."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def emit(value, destination=None):
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    if destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


def main(argv=None):
    from .models import BASE_ID, QWEN_ID
    from .reward import REWARD_VERSIONS
    from .training import PROFILES
    from .pipeline import PIPELINE_PROFILES

    pipeline_profiles = tuple(profile for profile in PIPELINE_PROFILES if profile in PROFILES)

    parser = argparse.ArgumentParser(description="Русские стихотворения на заданную тему")
    commands = parser.add_subparsers(dest="command", required=True)
    checks = commands.add_parser("controls", help="проверить ранжирование 32 контрольных пар")
    checks.add_argument("--out", type=Path)
    checks.add_argument("--reward-version", choices=REWARD_VERSIONS, default="v1")
    score = commands.add_parser("score", help="разобрать и оценить один ответ")
    score.add_argument("--topic", required=True)
    score.add_argument("--file", type=Path, help="UTF-8 файл. По умолчанию текст читается из stdin.")
    score.add_argument("--out", type=Path)
    score.add_argument("--reward-version", choices=REWARD_VERSIONS, default="v1")
    score.add_argument("--metre", choices=("ямб", "хорей"), help="целевой размер v4")
    score.add_argument("--scheme", choices=("ABAB", "AABB", "ABBA"), help="целевая схема v4")
    score.add_argument("--seed", type=int, default=42, help="выбор формы v4, если она не задана")
    train = commands.add_parser("train", help="обучить LoRA и выбрать адаптер на validation")
    train.add_argument("--profile", choices=PROFILES, default="pilot4" if "pilot4" in PROFILES else "qwen35-poetree-v4")
    train.add_argument("--output-dir", type=Path)
    train.add_argument("--data-dir", type=Path, help="каталог готовых GRPO-сплитов (по умолчанию из профиля)")
    train.add_argument("--resume", type=Path, help="путь к checkpoint-N этого запуска")
    train.add_argument("--initial-adapter", type=Path, help="обучаемый SFT-адаптер и исходная политика для KL")
    pipeline = commands.add_parser("pipeline", help="SFT → GRPO → парная оценка трёх моделей")
    pipeline.add_argument("--profile", choices=pipeline_profiles, default="qwen35-poetree-v4")
    pipeline.add_argument("--output-dir", type=Path)
    pipeline.add_argument("--data-dir", type=Path, default=ROOT / "data")
    pipeline.add_argument("--resume", action="store_true", help="продолжить последний незавершённый этап")
    pipeline.add_argument("--stop-after-sft-diagnostic", action="store_true",
                          help="завершить запуск после валидационных генераций тематического SFT")
    sft = commands.add_parser("sft", help="обучить адаптер на парах «тема — стихотворение»")
    sft.add_argument("--profile", choices=pipeline_profiles, required=True)
    sft.add_argument("--output-dir", type=Path, required=True)
    sft.add_argument("--data-dir", type=Path, help="каталог корпуса SFT (по умолчанию из профиля)")
    sft.add_argument("--resume", type=Path)
    sft.add_argument("--stage", choices=("form", "topic"), default="topic")
    sft.add_argument("--initial-adapter", type=Path, help="адаптер формы для тематического SFT")
    diagnostic = commands.add_parser("diagnose-sft", help="pass@4 по размеченным формам после тематического SFT")
    diagnostic.add_argument("--adapter", type=Path, required=True)
    diagnostic.add_argument("--data-dir", type=Path, required=True)
    diagnostic.add_argument("--out", type=Path, required=True)
    diagnostic.add_argument("--limit", type=int)
    diagnostic.add_argument("--seed", type=int, default=42)
    review = commands.add_parser("pipeline-review", help="обработать слепую разметку трёх вариантов")
    review.add_argument("directory", type=Path)
    review.add_argument("ratings", type=Path)
    tracking = commands.add_parser("trackio-import", help="показать завершённый запуск из JSON-логов в Trackio")
    tracking.add_argument("directory", type=Path, help="директория запуска, например results/pilot")
    evaluate = commands.add_parser("evaluate", help="парное сравнение базовой модели и адаптера")
    evaluate.add_argument("--split", choices=["validation", "test"], required=True)
    evaluate.add_argument("--adapter", type=Path, required=True)
    evaluate.add_argument("--output-dir", required=True, type=Path)
    evaluate.add_argument("--data-dir", type=Path, default=ROOT / "data")
    evaluate.add_argument("--limit", type=int)
    evaluate.add_argument("--seeds", type=int, nargs="+")
    final = commands.add_parser("evaluate-final", help="сравнить базу, SFT и GRPO при финальном семплинге")
    final.add_argument("--split", choices=("validation", "test"), default="test")
    final.add_argument("--run-dir", type=Path, default=ROOT / "artifacts" / "qwen35-poetree-v4")
    final.add_argument("--output-dir", type=Path)
    gen = commands.add_parser("generate", help="получить стихотворение на свою тему")
    gen.add_argument("--topic", required=True)
    gen.add_argument("--adapter", help="каталог LoRA или репозиторий адаптера на Hugging Face")
    base = gen.add_mutually_exclusive_group()
    base.add_argument("--model-id", choices=[BASE_ID, QWEN_ID], help="исходная модель для генерации")
    base.add_argument("--profile", choices=PROFILES, help="использовать базовую модель и системный промпт профиля")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--sampling", choices=("training", "final"), default="training",
                     help="использовать параметры обучения или финального сравнения")
    args = parser.parse_args(argv)
    if args.command == "pipeline":
        from .pipeline import run_pipeline

        output = args.output_dir or ROOT / "artifacts" / args.profile
        run_pipeline(args.profile, output, args.data_dir, args.resume,
                     stop_after_diagnostic=args.stop_after_sft_diagnostic)
        print(output / ("sft-diagnostic.json" if args.stop_after_sft_diagnostic else "summary.json"))
    elif args.command == "sft":
        from .pipeline import sft_config
        from .sft import train_sft
        from .training import load_profile

        cfg, _ = load_profile(args.profile)
        corpus = ROOT / "data" / cfg.get("corpus", "poetree")
        if "sft_form" in cfg:
            corpus = corpus / args.stage
        emit(train_sft(sft_config(args.profile, args.stage), args.output_dir, args.data_dir or corpus,
                       args.resume, args.initial_adapter))
    elif args.command == "diagnose-sft":
        from .data import load_split
        from .evaluation import diagnose_sft

        validation = load_split(args.data_dir, "validation")
        if args.limit is not None and not 1 <= args.limit <= len(validation):
            parser.error("--limit exceeds the diagnostic validation split or is not positive")
        report = diagnose_sft(args.adapter, validation[:args.limit], args.out, args.seed)
        emit({key: value for key, value in report.items() if key != "samples"})
    elif args.command == "pipeline-review":
        from .evaluation import import_pipeline_reviews

        emit(import_pipeline_reviews(args.directory, args.ratings))
    elif args.command == "trackio-import":
        from .tracking import import_run

        print(import_run(args.directory))
    elif args.command == "generate":
        from .models import FINAL_GENERATION, generate, load_generator
        from .reward import extract_poem

        model_id, system_prompt = args.model_id, None
        kwargs = {}
        if args.profile:
            from .forms import choose_form
            from .training import load_profile

            cfg, system_prompt = load_profile(args.profile)
            model_id = cfg.get("generator", BASE_ID)
            if cfg.get("target_forms"):
                kwargs["forms"] = [choose_form(args.topic, args.seed)]
        generator = load_generator(args.adapter, model_id=model_id, system_prompt=system_prompt)
        sampling = FINAL_GENERATION if args.sampling == "final" else None
        raw = generate(generator, [args.topic], [args.seed], generation_kwargs=sampling, **kwargs)[0]
        print(extract_poem(raw))
    elif args.command == "train":
        from .training import load_profile, train

        output = args.output_dir or ROOT / "artifacts" / args.profile
        cfg, _ = load_profile(args.profile)
        if args.data_dir is None and "corpus" in cfg:
            from tempfile import TemporaryDirectory
            from .pipeline import prepare_prompts

            data = ROOT / "data"
            with TemporaryDirectory() as tmp:
                prompts = Path(tmp)
                prepare_prompts(data, data / cfg["corpus"], prompts, cfg["seed"])
                emit(train(args.profile, output, prompts, args.resume, initial_adapter=args.initial_adapter))
        else:
            emit(train(args.profile, output, args.data_dir or ROOT / "data", args.resume,
                       initial_adapter=args.initial_adapter))
    elif args.command == "evaluate":
        from .evaluation import evaluate

        evaluate(args.split, args.adapter, args.output_dir, args.data_dir, args.limit, args.seeds)
        print(args.output_dir / "summary.json")
    elif args.command == "evaluate-final":
        from .evaluation import evaluate_pipeline
        from .models import FINAL_GENERATION

        run = args.run_dir
        output = args.output_dir or run / ("evaluation-cool" if args.split == "test" else "validation-cool")
        evaluate_pipeline(args.split, run / "sft/adapter", run / "grpo/adapter", output, run / "prompts",
                          run / "sft-trained-stanzas.jsonl", seeds=(42, 73), generation_kwargs=FINAL_GENERATION)
        print(output / "summary.json")
    else:
        from .judge import load_judge
        from .prosody import make_accentizer

        if args.command == "controls":
            from .controls import run_controls

            result = run_controls(make_accentizer(), load_judge(), reward_version=args.reward_version)
            emit(result, args.out)
            print(json.dumps(result["dimensions"], ensure_ascii=False), file=sys.stderr)
            return 0 if result["passed"] else 1
        from .reward import score_batch

        if (args.metre is None) != (args.scheme is None) or (args.metre and args.reward_version != "v4"):
            parser.error("--metre and --scheme apply together with --reward-version v4")
        kwargs = {}
        if args.reward_version == "v4":
            from .forms import choose_form

            kwargs["forms"] = [(args.metre, args.scheme) if args.metre else choose_form(args.topic, args.seed)]
        raw = args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
        result = score_batch([args.topic], [raw], make_accentizer(), load_judge(),
                             reward_version=args.reward_version, **kwargs)
        emit(result[0], args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
