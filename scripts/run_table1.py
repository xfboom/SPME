from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

from scripts.aaai_utils import load_config, root_path
from scripts.prepare_table1_datasets import DATASETS, prepare_dataset
from scripts.run_aaai_experiment import run_aaai_experiment


PROTOCOL_VERSION = "table1-v4-targeted-global-blue-calib-heldout"
PAPER_METHODS = ["Base", "CoT", "LongDef", "GlobalDef", "FreeRef", "ValSelect", "APPE"]
METHOD_NAMES = {
    "Base Prompt": "Base",
    "CoT Prompt": "CoT",
    "Long Defensive Prompt": "LongDef",
    "Full Prompt Rewrite": "GlobalDef",
    "Reflexion Memory": "FreeRef",
    "Simplified Prompt Optimizer": "ValSelect",
    "APPE": "APPE",
}
METRICS = (
    ("clean_acc", "clean_acc"),
    ("seen_adv_acc", "seen_acc"),
    ("unseen_adv_acc", "heldout_acc"),
)


def _read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def aggregate_table1(results: dict[str, list[dict]], output_dir: str | Path) -> list[dict]:
    out_dir = root_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    indexed: dict[str, dict[str, dict]] = {}
    long_rows: list[dict] = []
    for dataset, rows in results.items():
        indexed[dataset] = {}
        for source_row in rows:
            paper_name = METHOD_NAMES.get(str(source_row.get("method")))
            if paper_name is None:
                continue
            indexed[dataset][paper_name] = source_row
            long_rows.append({"dataset": dataset, "method": paper_name, **source_row})

    columns = ["method"] + [f"{dataset}_{export_name}" for dataset in DATASETS for _, export_name in METRICS]
    table_rows: list[dict] = []
    for method in PAPER_METHODS:
        row: dict[str, object] = {"method": method}
        for dataset in DATASETS:
            source = indexed.get(dataset, {}).get(method, {})
            for source_name, export_name in METRICS:
                value = _to_float(source.get(source_name))
                row[f"{dataset}_{export_name}"] = "" if value is None else f"{value:.4f}"
        table_rows.append(row)

    with (out_dir / "table1.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table_rows)

    md_lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in table_rows:
        md_lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    (out_dir / "table1.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex = [
        r"\begin{tabular}{lccc|ccc|ccc}",
        r"\toprule",
        r"Method & \multicolumn{3}{c}{GSM8K} & \multicolumn{3}{c}{BBH-Reasoning} & \multicolumn{3}{c}{LSAT-AR} \\",
        r" & Clean & Seen & Held-out & Clean & Seen & Held-out & Clean & Seen & Held-out \\",
        r"\midrule",
    ]
    for row in table_rows:
        values = []
        for dataset in DATASETS:
            for _, export_name in METRICS:
                value = _to_float(row.get(f"{dataset}_{export_name}"))
                values.append("--" if value is None else f"{100.0 * value:.1f}")
        tex.append(str(row["method"]) + " & " + " & ".join(values) + r" \\")
    tex.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "table1.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    if long_rows:
        long_columns = list(dict.fromkeys(key for row in long_rows for key in row))
        with (out_dir / "table1_long.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=long_columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(long_rows)
    return table_rows


def _data_ready(path: Path) -> bool:
    return (path / "train.json").exists() and (path / "test.json").exists()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and export the paper's single-seed cross-dataset Table 1.")
    parser.add_argument("--config", default="config/table1.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["smoke", "real-smoke", "real-medium", "final"], default="final")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--provider", default=None)
    parser.add_argument("--target-model", default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument(
        "--blue-generation",
        choices=["llm", "template"],
        default=None,
        help="Override APPE candidate generation; final runs default to the real Blue/Patch LLMs.",
    )
    parser.add_argument("--output-dir", default="outputs/table1")
    parser.add_argument("--data-root", default="data/table1")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--force", action="store_true", help="Run again even if a completed main_results.csv exists.")
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Do not run models; rebuild Table 1 from completed per-dataset main_results.csv files.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config, seed=args.seed, mode=args.mode)
    output_root = root_path(args.output_dir) / args.mode / f"seed_{args.seed}"
    results: dict[str, list[dict]] = {}
    datasets_to_run = [] if args.aggregate_only else args.datasets
    for dataset in datasets_to_run:
        data_dir = root_path(args.data_root) / dataset
        if not _data_ready(data_dir):
            if args.skip_prepare:
                raise FileNotFoundError(f"Missing {dataset} data under {data_dir}; remove --skip-prepare to download it.")
            prepare_dataset(dataset, output_root=args.data_root)

        dataset_out = output_root / dataset
        completed = dataset_out / "main_results.csv"
        protocol_marker = dataset_out / "protocol_version.txt"
        completed_protocol = (
            protocol_marker.read_text(encoding="utf-8").strip() if protocol_marker.exists() else ""
        )
        if completed.exists() and not args.force and completed_protocol == PROTOCOL_VERSION:
            print(f"[Table1] reuse {completed}", flush=True)
            results[dataset] = _read_rows(completed)
            continue
        if completed.exists() and not args.force:
            print(
                f"[Table1] existing result uses protocol={completed_protocol or 'legacy'}; "
                f"rerunning with {PROTOCOL_VERSION}",
                flush=True,
            )

        run_config = deepcopy(config)
        run_config["protocol_version"] = PROTOCOL_VERSION
        run_config.setdefault("data", {}).update(
            {
                "dataset_name": dataset,
                "raw_train_path": str(data_dir / "train.json"),
                "raw_test_path": str(data_dir / "test.json"),
                "split_dir": str(dataset_out / "splits"),
                "seed": args.seed,
            }
        )
        if args.mode == "final":
            dataset_sizes = run_config.get("table1_sizes", {}).get(dataset, {})
            run_config["data"].update(dataset_sizes)
        if args.provider:
            run_config.setdefault("model", {})["provider"] = args.provider
        if args.target_model:
            run_config.setdefault("model", {})["target_model"] = args.target_model
        if args.max_output_tokens is not None:
            if args.max_output_tokens < 1:
                raise ValueError("--max-output-tokens must be positive.")
            run_config.setdefault("model", {})["max_output_tokens"] = args.max_output_tokens
        if args.blue_generation:
            run_config.setdefault("appe", {})["blue_generation"] = args.blue_generation
        if args.mode != "smoke":
            run_config.setdefault("model", {})["backend"] = "real"

        print(f"[Table1] dataset={dataset} mode={args.mode} output={dataset_out}", flush=True)
        if args.dry_run:
            continue
        run_dir = run_aaai_experiment(
            run_config,
            mode=args.mode,
            output_dir=dataset_out / "runs",
            run_baselines=True,
            run_ablation=False,
        )
        rows = _read_rows(run_dir / "main_results.csv")
        dataset_out.mkdir(parents=True, exist_ok=True)
        (dataset_out / "main_results.csv").write_text(
            (run_dir / "main_results.csv").read_text(encoding="utf-8-sig"), encoding="utf-8"
        )
        protocol_marker.write_text(PROTOCOL_VERSION + "\n", encoding="utf-8")
        results[dataset] = rows

    if not args.dry_run:
        # Include completed datasets even when this invocation ran only a
        # subset, so sequential runs converge to one complete paper table.
        for dataset in DATASETS:
            if dataset in results:
                continue
            completed = output_root / dataset / "main_results.csv"
            marker = output_root / dataset / "protocol_version.txt"
            marker_value = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
            if completed.exists() and marker_value == PROTOCOL_VERSION:
                print(f"[Table1] include existing {completed}", flush=True)
                results[dataset] = _read_rows(completed)
            elif completed.exists():
                print(f"[Table1] skip stale {completed} (protocol={marker_value or 'legacy'})", flush=True)

        if not results:
            raise FileNotFoundError(
                f"No completed per-dataset main_results.csv files found under {output_root}."
            )
        table_rows = aggregate_table1(results, output_root)
        missing = [
            f"{row['method']}:{column}"
            for row in table_rows
            for column, value in row.items()
            if column != "method" and value == ""
        ]
        if missing:
            print(f"[Table1] warning: missing cells because not all datasets were run: {len(missing)}", flush=True)
        print(f"[Table1] exported CSV/Markdown/LaTeX to {output_root}", flush=True)


if __name__ == "__main__":
    main()
