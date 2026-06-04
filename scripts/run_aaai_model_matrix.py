from __future__ import annotations

import argparse
import csv
import re
from copy import deepcopy
from pathlib import Path

from scripts.aaai_utils import load_config, root_path
from scripts.run_aaai_experiment import run_aaai_experiment


ALL_MODELS = [
    "doubao-seed-2.0-pro",
    "doubao-seed-2.0-lite",
    "doubao-seed-2.0-code",
    "doubao-seed-code",
    "deepseek-v3.2",
    "glm-5.1",
    "glm-4.7",
    "kimi-k2.6",
    "kimi-k2.5",
    "minimax-m2.7",
    "minimax-m2.5",
]

PAPER_MODELS = [
    "doubao-seed-2.0-pro",
    "doubao-seed-2.0-lite",
    "deepseek-v3.2",
    "glm-5.1",
    "kimi-k2.6",
]

MAIN_MODEL = ["doubao-seed-2.0-pro"]

MODEL_GROUPS = {
    "all": ALL_MODELS,
    "paper": PAPER_MODELS,
    "main": MAIN_MODEL,
}


def _safe_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model).strip("_")


def _expand_models(values: list[str]) -> list[str]:
    expanded: list[str] = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            expanded.extend(MODEL_GROUPS.get(item, [item]))

    deduped: list[str] = []
    for model in expanded:
        if model not in deduped:
            deduped.append(model)
    return deduped


def _read_main_results(run_dir: Path, model: str) -> list[dict]:
    path = run_dir / "main_results.csv"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["target_model"] = model
        row["run_dir"] = str(run_dir)
    return rows


def _write_summary(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "target_model",
        "method",
        "clean_acc",
        "seen_adv_acc",
        "unseen_adv_acc",
        "asr",
        "clean_drop",
        "tokens",
        "active_patch_count",
        "run_dir",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AAAI APPE experiments across target models.")
    parser.add_argument("--config", default="config/appe_aaai.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["full", "smoke", "real-smoke", "real-medium", "final"], default="real-smoke")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["main"],
        help="Model names or groups: main, paper, all. Comma-separated values are accepted.",
    )
    parser.add_argument("--provider", default="volc")
    parser.add_argument("--output-dir", default="outputs/appe_model_matrix")
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    models = _expand_models(args.models)
    if not models:
        raise ValueError("No models selected.")

    base_config = load_config(args.config, seed=args.seed, mode=args.mode)
    root = root_path(args.output_dir) / args.mode / f"seed_{args.seed}"
    root.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    for model in models:
        config = deepcopy(base_config)
        model_cfg = config.setdefault("model", {})
        if args.mode != "smoke":
            model_cfg["backend"] = "real"
        model_cfg["provider"] = args.provider
        model_cfg["target_model"] = model
        model_cfg["role"] = "eval"
        model_cfg["max_output_tokens"] = args.max_output_tokens

        model_dir = root / _safe_name(model)
        config.setdefault("data", {})["split_dir"] = str(model_dir / "splits")
        print(f"[ModelMatrix] target_model={model} output_dir={model_dir}", flush=True)
        if args.dry_run:
            continue

        run_dir = run_aaai_experiment(
            config,
            mode=args.mode,
            output_dir=model_dir,
            run_baselines=not args.skip_baselines,
            run_ablation=not args.skip_ablation,
        )
        summary_rows.extend(_read_main_results(run_dir, model))

    if not args.dry_run:
        summary_path = root / "model_matrix_main_results.csv"
        _write_summary(summary_path, summary_rows)
        print(f"[ModelMatrix] summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
