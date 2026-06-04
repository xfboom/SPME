from __future__ import annotations

import argparse
from pathlib import Path

from scripts.aaai_utils import load_config, root_path, rounded_row, write_table_files
from scripts.run_appe import run_appe


ABLATION_COLUMNS = [
    "variant",
    "clean_acc",
    "seen_adv_acc",
    "unseen_adv_acc",
    "asr",
    "tokens",
    "active_patch_count",
]


VARIANTS = [
    ("APPE full", "full"),
    ("w/o Failure Ontology", "no_ontology"),
    ("w/o Meta-Controller", "no_meta_controller"),
    ("Single Blue Agent", "single_blue_agent"),
]


VARIANT_ALIASES = {
    "full": "full",
    "no_ontology": "no_ontology",
    "ontology": "no_ontology",
    "w/o_failure_ontology": "no_ontology",
    "no_meta": "no_meta_controller",
    "no_meta_controller": "no_meta_controller",
    "meta": "no_meta_controller",
    "single": "single_blue_agent",
    "single_blue": "single_blue_agent",
    "single_blue_agent": "single_blue_agent",
}


def normalize_variant_names(names: list[str] | None) -> list[str] | None:
    if not names:
        return None
    expanded = []
    for name in names:
        for item in str(name).split(","):
            item = item.strip()
            if not item:
                continue
            if item == "all":
                return None
            expanded.append(VARIANT_ALIASES.get(item, item))
    deduped = []
    for name in expanded:
        if name not in deduped:
            deduped.append(name)
    return deduped


def run_aaai_ablation(
    config: dict,
    *,
    output_dir: str | Path,
    full_metrics: dict | None = None,
    variants: list[str] | None = None,
) -> list[dict]:
    out_dir = root_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    include_variants = normalize_variant_names(variants)
    selected_variants = VARIANTS
    if include_variants is not None:
        known = {variant for _, variant in VARIANTS}
        unknown = [variant for variant in include_variants if variant not in known]
        if unknown:
            raise ValueError(f"Unknown ablation variant(s): {unknown}. Known variants: {sorted(known)}")
        selected_variants = [(name, variant) for name, variant in VARIANTS if variant in include_variants]
    rows = []
    for idx, (display_name, variant) in enumerate(selected_variants, start=1):
        print(f"[Ablation] {idx}/{len(selected_variants)} running {display_name}", flush=True)
        if variant == "full" and full_metrics is not None:
            metrics = dict(full_metrics)
        else:
            metrics = run_appe(config, variant=variant, output_dir=out_dir / "ablations" / variant)
        row = {
            "variant": display_name,
            "clean_acc": metrics.get("clean_acc", 0.0),
            "seen_adv_acc": metrics.get("seen_adv_acc", 0.0),
            "unseen_adv_acc": metrics.get("unseen_adv_acc", 0.0),
            "asr": metrics.get("asr", 0.0),
            "tokens": metrics.get("tokens", 0),
            "active_patch_count": metrics.get("active_patch_count", 0),
        }
        rows.append(rounded_row(row))
    write_table_files(out_dir / "ablation_results.csv", rows, ABLATION_COLUMNS)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/appe_aaai.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mode", choices=["full", "smoke", "real-smoke", "real-medium", "final"], default="full")
    parser.add_argument("--output-dir", default="outputs/appe_aaai")
    parser.add_argument("--variants", nargs="*", default=None)
    args = parser.parse_args()
    config = load_config(args.config, seed=args.seed, mode=args.mode)
    rows = run_aaai_ablation(config, output_dir=args.output_dir, variants=args.variants)
    print(rows)


if __name__ == "__main__":
    main()

