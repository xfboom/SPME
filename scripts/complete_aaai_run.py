from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.aggregate_aaai_results import aggregate_aaai_results
from scripts.aaai_utils import root_path
from scripts.run_aaai_ablation import normalize_variant_names, run_aaai_ablation
from scripts.run_aaai_baselines import normalize_method_names, run_aaai_baselines


def _load_run_config(run_dir: Path) -> dict:
    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing run config: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def _load_appe_metrics(run_dir: Path) -> dict | None:
    metrics_path = run_dir / "appe_final_metrics.json"
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _update_model_matrix_summary(run_dir: Path, config: dict) -> None:
    main_path = run_dir / "main_results.csv"
    if not main_path.exists():
        return

    target_model = str(config.get("model", {}).get("target_model") or config.get("model", {}).get("model") or "")
    if not target_model:
        target_model = "unknown"

    seed_dir = run_dir.parent.parent
    summary_path = seed_dir / "model_matrix_main_results.csv"
    with main_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["target_model"] = target_model
        row["run_dir"] = str(run_dir)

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
    existing_rows = []
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8", newline="") as f:
            existing_rows = list(csv.DictReader(f))
    existing_rows = [row for row in existing_rows if row.get("run_dir") != str(run_dir)]

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in existing_rows:
            writer.writerow({column: row.get(column, "") for column in columns})
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})
    print(f"[CompleteRun] updated model matrix summary: {summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete an existing AAAI/APPE run without rerunning APPE full.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--baselines",
        nargs="*",
        default=["core"],
        help="Baseline methods to run. Use core, all, or aliases such as base,long,full_rewrite.",
    )
    parser.add_argument(
        "--ablation-variants",
        nargs="*",
        default=[],
        help="Ablation variants to run. Use all or aliases such as no_ontology,no_meta,single.",
    )
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--update-matrix-summary", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_dir = root_path(args.run_dir)
    config = _load_run_config(run_dir)
    appe_metrics = _load_appe_metrics(run_dir)
    baseline_methods = [] if args.skip_baselines else normalize_method_names(args.baselines)
    ablation_variants_requested = bool(args.ablation_variants)
    ablation_variants = normalize_variant_names(args.ablation_variants) if ablation_variants_requested else []

    print(f"[CompleteRun] run_dir={run_dir}", flush=True)
    print(f"[CompleteRun] target_model={config.get('model', {}).get('target_model')}", flush=True)
    print(f"[CompleteRun] split_dir={config.get('data', {}).get('split_dir')}", flush=True)
    if args.dry_run:
        print(f"[CompleteRun] dry-run baselines={baseline_methods if baseline_methods is not None else 'all'}", flush=True)
        print(
            f"[CompleteRun] dry-run ablation_variants={ablation_variants if ablation_variants is not None else 'all'}",
            flush=True,
        )
        return

    if not args.skip_baselines:
        run_aaai_baselines(
            config,
            output_dir=run_dir,
            appe_metrics=appe_metrics,
            methods=baseline_methods,
        )

    if ablation_variants_requested:
        run_aaai_ablation(
            config,
            output_dir=run_dir,
            full_metrics=appe_metrics,
            variants=ablation_variants,
        )

    aggregate_aaai_results(run_dir)
    if args.update_matrix_summary:
        _update_model_matrix_summary(run_dir, config)


if __name__ == "__main__":
    main()
