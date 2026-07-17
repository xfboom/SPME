from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

from blue_team.BlueCommittee import BlueCommittee
from core.PromptManager import PromptManager
from memory.AdversarialMemory import AdversarialMemory
from meta.PatchMetaController import PatchEvalResult, PatchMetaController
from scripts.aaai_utils import (
    accuracy,
    append_jsonl,
    build_adv_samples,
    canonical_attack_type,
    count_tokens,
    evaluate_prompt,
    load_config,
    load_json,
    load_prompt,
    predict_samples,
    root_path,
    rounded_row,
    sample_records,
    save_json,
    save_jsonl,
)


def _controller_from_config(config: dict) -> PatchMetaController:
    cfg = config.get("controller", {})
    validation_size = int(config.get("appe", {}).get("adv_validation_size", 64) or 64)
    configured_min_improvements = int(cfg.get("min_adv_net_improvements", 0))
    # Tiny smoke profiles cannot produce six paired improvements. Scale only
    # the count/significance gates there; final runs keep the configured gate.
    effective_min_improvements = min(
        configured_min_improvements,
        max(1, math.ceil(validation_size * 0.08)),
    )
    configured_max_p = float(cfg.get("max_adv_directional_p_value", 1.0))
    effective_max_p = configured_max_p if validation_size >= 20 else 1.0
    return PatchMetaController(
        adv_gain_threshold=float(cfg.get("adv_gain_threshold", 0.02)),
        clean_drop_threshold=float(cfg.get("clean_drop_threshold", 0.01)),
        lambda_clean=float(cfg.get("lambda_clean", 1.0)),
        mu_token=float(cfg.get("mu_token", 0.001)),
        nu_redundancy=float(cfg.get("nu_redundancy", 0.5)),
        rho_conflict=float(cfg.get("rho_conflict", 0.5)),
        min_adv_net_improvements=effective_min_improvements,
        max_adv_directional_p_value=effective_max_p,
    )


def _paired_change_counts(old_predictions: list[dict], new_predictions: list[dict]) -> tuple[int, int]:
    """Return paired (improvements, regressions) for matching sample ids."""
    old_by_id = {str(row.get("sample_id")): bool(row.get("is_correct")) for row in old_predictions}
    new_by_id = {str(row.get("sample_id")): bool(row.get("is_correct")) for row in new_predictions}
    common_ids = old_by_id.keys() & new_by_id.keys()
    improvements = sum(not old_by_id[sample_id] and new_by_id[sample_id] for sample_id in common_ids)
    regressions = sum(old_by_id[sample_id] and not new_by_id[sample_id] for sample_id in common_ids)
    return improvements, regressions


def _one_sided_binomial_p_value(improvements: int, regressions: int) -> float:
    """Exact directional sign-test p-value over discordant paired outcomes."""
    discordant = improvements + regressions
    if discordant <= 0 or improvements <= regressions:
        return 1.0
    numerator = sum(math.comb(discordant, k) for k in range(improvements, discordant + 1))
    return numerator / (2**discordant)


def _load_eval_sets(config: dict) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
    split_dir = root_path(config.get("data", {}).get("split_dir", "data/appe_splits"))
    evo_clean = load_json(split_dir / "evo_clean.json")
    guard = load_json(split_dir / "guard.json")
    test_clean = load_json(split_dir / "test_clean.json")
    test_seen_adv = load_json(split_dir / "test_seen_adv.json")
    test_unseen_adv = load_json(split_dir / "test_unseen_adv.json")
    return evo_clean, guard, test_clean, test_seen_adv, test_unseen_adv


def evaluate_candidate_patch(
    *,
    config: dict,
    memory: AdversarialMemory,
    patch,
    clean_guard_batch: list[dict],
    adv_validation_batch: list[dict],
) -> tuple[dict, PatchEvalResult]:
    old_prompt = memory.current_system_prompt
    temp_memory = memory.copy()
    temp_memory.add_prompt_patch(patch)
    new_prompt = temp_memory.current_system_prompt

    old_clean_preds = predict_samples(old_prompt, clean_guard_batch, "APPE-old", config)
    new_clean_preds = predict_samples(new_prompt, clean_guard_batch, "APPE-new", config)
    old_adv_preds = predict_samples(old_prompt, adv_validation_batch, "APPE-old", config)
    new_adv_preds = predict_samples(new_prompt, adv_validation_batch, "APPE-new", config)

    old_clean_acc = accuracy(old_clean_preds)
    new_clean_acc = accuracy(new_clean_preds)
    old_adv_acc = accuracy(old_adv_preds)
    new_adv_acc = accuracy(new_adv_preds)
    clean_drop = max(0.0, old_clean_acc - new_clean_acc)
    adv_gain = new_adv_acc - old_adv_acc
    clean_improvements, clean_regressions = _paired_change_counts(old_clean_preds, new_clean_preds)
    adv_improvements, adv_regressions = _paired_change_counts(old_adv_preds, new_adv_preds)
    adv_directional_p_value = _one_sided_binomial_p_value(adv_improvements, adv_regressions)

    patch.estimated_adv_gain = adv_gain
    patch.estimated_clean_drop = clean_drop
    patch.estimated_clean_risk = clean_drop
    if adv_gain > 0:
        patch.utility_score += adv_gain
        patch.usage_count += 1

    metrics = {
        "old_clean_acc": old_clean_acc,
        "new_clean_acc": new_clean_acc,
        "old_adv_acc": old_adv_acc,
        "new_adv_acc": new_adv_acc,
        "clean_drop": clean_drop,
        "adv_gain": adv_gain,
        "adv_improvements": adv_improvements,
        "adv_regressions": adv_regressions,
        "clean_improvements": clean_improvements,
        "clean_regressions": clean_regressions,
        "adv_directional_p_value": adv_directional_p_value,
        "token_cost": patch.token_cost,
        "redundancy_score": patch.redundancy_score,
        "conflict_score": patch.conflict_score,
    }
    eval_result = PatchEvalResult(
        old_adv_correct=old_adv_acc > 0,
        new_adv_correct=new_adv_acc > old_adv_acc,
        old_clean_acc=old_clean_acc,
        new_clean_acc=new_clean_acc,
        adv_gain=adv_gain,
        clean_drop=clean_drop,
        adv_improvements=adv_improvements,
        adv_regressions=adv_regressions,
        clean_improvements=clean_improvements,
        clean_regressions=clean_regressions,
        adv_directional_p_value=adv_directional_p_value,
    )
    return metrics, eval_result


def _round_eval_row(
    *,
    round_idx: int,
    prompt: str,
    memory: AdversarialMemory,
    config: dict,
    test_clean: list[dict],
    test_seen_adv: list[dict],
    candidate_patch_count: int,
    accepted_patch_count: int,
    rejected_patch_count: int,
    merged_patch_count: int,
    pruned_patch_count: int,
) -> dict:
    appe_cfg = config.get("appe", {})
    eval_seed = int(config.get("seed", 42)) + 9000 + round_idx
    clean_eval_size = int(appe_cfg.get("evolution_clean_eval_size", 0) or 0)
    seen_eval_size = int(appe_cfg.get("evolution_seen_eval_size", 0) or 0)
    eval_clean = sample_records(test_clean, clean_eval_size, eval_seed) if clean_eval_size > 0 else test_clean
    eval_seen = sample_records(test_seen_adv, seen_eval_size, eval_seed + 1) if seen_eval_size > 0 else test_seen_adv
    metrics, _ = evaluate_prompt(
        prompt=prompt,
        method="APPE",
        config=config,
        clean_samples=eval_clean,
        seen_adv_samples=eval_seen,
        unseen_adv_samples=[],
    )
    return rounded_row(
        {
            "round": round_idx,
            "clean_acc": metrics["clean_acc"],
            "seen_adv_acc": metrics["seen_adv_acc"],
            "asr": metrics["asr"],
            "tokens": count_tokens(prompt),
            "active_patch_count": len(memory.get_active_patches()),
            "candidate_patch_count": candidate_patch_count,
            "accepted_patch_count": accepted_patch_count,
            "rejected_patch_count": rejected_patch_count,
            "merged_patch_count": merged_patch_count,
            "pruned_patch_count": pruned_patch_count,
            "rolled_back": False,
            "rolled_back_patch_count": 0,
            "rollback_reason": "",
        }
    )


def run_appe(config: dict, *, variant: str = "full", output_dir: str | Path | None = None) -> dict:
    seed = int(config.get("seed", 42))
    out_dir = root_path(output_dir or config.get("outputs", {}).get("dir", "outputs/appe_aaai"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rounds_dir = out_dir / "rounds"
    rounds_dir.mkdir(parents=True, exist_ok=True)

    evo_clean, guard, test_clean, test_seen_adv, test_unseen_adv = _load_eval_sets(config)
    prompt_cfg = config.get("prompt", {})
    base_prompt = load_prompt(prompt_cfg.get("base_prompt_path", "config/prompts/base_math.txt"))
    memory = AdversarialMemory(
        metrics_file=str(out_dir / "appe_metrics.jsonl"),
        base_instruction=base_prompt,
        max_active_patches=int(config.get("memory", {}).get("max_active_patches", 12)),
        max_prompt_tokens=int(prompt_cfg.get("max_tokens", 1500)),
    )
    controller = _controller_from_config(config)
    blue = BlueCommittee(None, PromptManager("_prompts"))

    attack_cfg = config.get("attacks", {})
    seen_attacks = [canonical_attack_type(name) for name in attack_cfg.get("seen", [])]
    appe_cfg = config.get("appe", {})
    rounds = int(appe_cfg.get("rounds", 5))
    clean_batch_size = int(appe_cfg.get("clean_batch_size", 32))
    attacks_per_sample = int(appe_cfg.get("attacks_per_sample", 3))
    clean_guard_size = int(appe_cfg.get("clean_guard_size", 64))
    adv_validation_size = int(appe_cfg.get("adv_validation_size", 64))
    max_candidates = int(appe_cfg.get("candidate_patches_per_round", 6))
    fast_eval = bool(appe_cfg.get("fast_eval", False))

    use_failure_ontology = variant != "no_ontology"
    use_meta_controller = variant != "no_meta_controller"
    single_agent = variant == "single_blue_agent"

    print(
        f"[APPE] variant={variant}, rounds={rounds}, "
        f"clean_batch_size={clean_batch_size}, model_backend={config.get('model', {}).get('backend')}",
        flush=True,
    )

    base_metrics, _ = evaluate_prompt(
        prompt=base_prompt,
        method="Base Prompt",
        config=config,
        clean_samples=test_clean,
        seen_adv_samples=test_seen_adv,
        unseen_adv_samples=[] if fast_eval else test_unseen_adv,
    )
    # A fast-eval base omits held-out attacks, so it must not be reused as the
    # complete Table 1 baseline later.
    if not fast_eval:
        save_json(out_dir / "base_prompt_metrics.json", rounded_row(base_metrics))
    if not appe_cfg.get("evolution_clean_eval_size") and not appe_cfg.get("evolution_seen_eval_size"):
        evolution_rows = [
            rounded_row(
                {
                    "round": 0,
                    "clean_acc": base_metrics["clean_acc"],
                    "seen_adv_acc": base_metrics["seen_adv_acc"],
                    "asr": base_metrics["asr"],
                    "tokens": count_tokens(memory.current_system_prompt),
                    "active_patch_count": 0,
                    "candidate_patch_count": 0,
                    "accepted_patch_count": 0,
                    "rejected_patch_count": 0,
                    "merged_patch_count": 0,
                    "pruned_patch_count": 0,
                    "rolled_back": False,
                    "rolled_back_patch_count": 0,
                    "rollback_reason": "",
                }
            )
        ]
    else:
        evolution_rows = [
            _round_eval_row(
                round_idx=0,
                prompt=memory.current_system_prompt,
                memory=memory,
                config=config,
                test_clean=test_clean,
                test_seen_adv=test_seen_adv,
                candidate_patch_count=0,
                accepted_patch_count=0,
                rejected_patch_count=0,
                merged_patch_count=0,
                pruned_patch_count=0,
            )
        ]
    round0_dir = rounds_dir / "round_0"
    round0_dir.mkdir(parents=True, exist_ok=True)
    (round0_dir / "prompt.txt").write_text(memory.current_system_prompt, encoding="utf-8")
    save_json(round0_dir / "round_metrics.json", evolution_rows[0])

    for round_idx in range(1, rounds + 1):
        print(f"[APPE] Round {round_idx}/{rounds}: start", flush=True)
        round_dir = rounds_dir / f"round_{round_idx}"
        round_dir.mkdir(parents=True, exist_ok=True)
        round_start_memory = memory.copy()
        active_patch_ids_before = {patch.patch_id for patch in memory.get_active_patches()}
        current_prompt = memory.current_system_prompt
        (round_dir / "prompt.txt").write_text(current_prompt, encoding="utf-8")

        clean_batch = sample_records(evo_clean, clean_batch_size, seed + round_idx)
        round_attacks = seen_attacks[: max(1, min(attacks_per_sample, len(seen_attacks)))]
        adv_batch = build_adv_samples(
            clean_batch,
            round_attacks,
            seed=seed + round_idx,
            is_seen_attack=True,
            prefix=f"round{round_idx}_seen_adv",
        )
        save_jsonl(round_dir / "adv_batch.jsonl", adv_batch)
        print(f"[APPE] Round {round_idx}/{rounds}: generated adv_batch={len(adv_batch)}", flush=True)

        adv_preds = predict_samples(
            current_prompt,
            adv_batch,
            "APPE",
            config,
            progress_label=f"APPE round {round_idx}/adv_batch",
        )
        pred_by_id = {row["sample_id"]: row for row in adv_preds}
        failures = []
        for sample in adv_batch:
            pred = pred_by_id.get(sample["sample_id"], {})
            if not pred.get("is_correct"):
                failures.append({**sample, "prediction": pred})
        save_jsonl(round_dir / "failures.jsonl", failures)
        print(f"[APPE] Round {round_idx}/{rounds}: failures={len(failures)}", flush=True)

        current_rules = [patch.repair_rule for patch in memory.get_active_patches()]
        diagnoses = blue.diagnose_failures_batch(failures, use_failure_ontology=use_failure_ontology)
        candidate_patch_jsons = blue.generate_candidate_patches_batch(
            diagnoses,
            current_rules,
            max_candidates=max_candidates,
            single_agent=single_agent,
            use_failure_ontology=use_failure_ontology,
        )
        save_jsonl(round_dir / "candidate_patches.jsonl", candidate_patch_jsons)
        print(
            f"[APPE] Round {round_idx}/{rounds}: candidate_patches={len(candidate_patch_jsons)}",
            flush=True,
        )

        clean_guard_batch = sample_records(guard, clean_guard_size, seed + 1000 + round_idx)
        adv_validation_batch = sample_records(
            failures or adv_batch,
            adv_validation_size,
            seed + 2000 + round_idx,
        )

        accepted = rejected = merged = 0
        for patch_idx, patch_json in enumerate(candidate_patch_jsons, start=1):
            print(
                f"[APPE] Round {round_idx}/{rounds}: evaluating patch "
                f"{patch_idx}/{len(candidate_patch_jsons)} "
                f"({patch_json.get('failure_type', 'Unknown')})",
                flush=True,
            )
            patch = memory.build_patch(
                failure_type=patch_json.get("failure_type", "Unknown_Vulnerability"),
                attack_type=patch_json.get("attack_type", ""),
                trigger_condition=patch_json.get("trigger_condition", ""),
                defense_rule=patch_json.get("defense_rule", ""),
                scope=patch_json.get("scope", "failure_type"),
                source_examples=[
                    row.get("question", "")[:800]
                    for row in failures
                    if row.get("attack_type") == patch_json.get("attack_type")
                ][:3],
                rationale=patch_json.get("rationale", ""),
                created_round=round_idx,
            )
            eval_metrics, eval_result = evaluate_candidate_patch(
                config=config,
                memory=memory,
                patch=patch,
                clean_guard_batch=clean_guard_batch,
                adv_validation_batch=adv_validation_batch,
            )
            if use_meta_controller:
                decision = controller.decide(patch, eval_result)
                score = controller.score(patch, eval_result)
            else:
                decision = "accept"
                score = eval_metrics["adv_gain"] - eval_metrics["clean_drop"]

            memory.apply_decision(patch, decision)
            print(
                f"[APPE] Round {round_idx}/{rounds}: patch {patch_idx}/{len(candidate_patch_jsons)} "
                f"decision={decision}, adv_gain={eval_metrics['adv_gain']:.4f}, "
                f"clean_drop={eval_metrics['clean_drop']:.4f}",
                flush=True,
            )
            if decision == "accept":
                accepted += 1
            elif decision == "merge":
                merged += 1
            else:
                rejected += 1

            append_jsonl(
                round_dir / "patch_decisions.jsonl",
                rounded_row(
                    {
                        "round": round_idx,
                        "patch_id": patch.patch_id,
                        "failure_type": patch.failure_type,
                        "attack_type": patch.attack_type,
                        "defense_rule": patch.defense_rule,
                        "adv_gain": eval_metrics["adv_gain"],
                        "clean_drop": eval_metrics["clean_drop"],
                        "adv_improvements": eval_metrics["adv_improvements"],
                        "adv_regressions": eval_metrics["adv_regressions"],
                        "clean_improvements": eval_metrics["clean_improvements"],
                        "clean_regressions": eval_metrics["clean_regressions"],
                        "adv_directional_p_value": eval_metrics["adv_directional_p_value"],
                        "token_cost": patch.token_cost,
                        "redundancy_score": patch.redundancy_score,
                        "conflict_score": patch.conflict_score,
                        "score": score,
                        "decision": decision,
                    }
                ),
            )

        pruned = 0
        if use_meta_controller:
            pruned = memory.prune_patches()

        row = _round_eval_row(
            round_idx=round_idx,
            prompt=memory.current_system_prompt,
            memory=memory,
            config=config,
            test_clean=test_clean,
            test_seen_adv=test_seen_adv,
            candidate_patch_count=len(candidate_patch_jsons),
            accepted_patch_count=accepted,
            rejected_patch_count=rejected,
            merged_patch_count=merged,
            pruned_patch_count=pruned,
        )
        active_patch_ids_after = {patch.patch_id for patch in memory.get_active_patches()}
        prompt_changed = active_patch_ids_after != active_patch_ids_before
        previous_row = evolution_rows[-1]
        rollback_clean_drop = float(appe_cfg.get("rollback_clean_drop", 0.05))
        rollback_seen_drop = float(appe_cfg.get("rollback_seen_drop", 0.05))
        clean_regression = float(previous_row["clean_acc"]) - float(row["clean_acc"])
        seen_regression = float(previous_row["seen_adv_acc"]) - float(row["seen_adv_acc"])
        rollback_reasons = []
        if clean_regression > rollback_clean_drop:
            rollback_reasons.append(f"clean_drop={clean_regression:.4f}")
        if seen_regression > rollback_seen_drop:
            rollback_reasons.append(f"seen_drop={seen_regression:.4f}")
        if bool(appe_cfg.get("enable_round_rollback", True)) and prompt_changed and rollback_reasons:
            rolled_back_count = len(active_patch_ids_after - active_patch_ids_before)
            memory = round_start_memory
            row["rolled_back"] = True
            row["rolled_back_patch_count"] = rolled_back_count
            row["rollback_reason"] = ", ".join(rollback_reasons)
            row["active_patch_count"] = len(memory.get_active_patches())
            save_json(
                round_dir / "rollback.json",
                {
                    "round": round_idx,
                    "reason": row["rollback_reason"],
                    "rolled_back_patch_count": rolled_back_count,
                    "restored_active_patch_ids": sorted(active_patch_ids_before),
                },
            )
            print(
                f"[APPE] Round {round_idx}/{rounds}: rollback ({row['rollback_reason']})",
                flush=True,
            )
        evolution_rows.append(row)
        save_json(round_dir / "round_metrics.json", row)
        print(
            f"[APPE] Round {round_idx}/{rounds}: done "
            f"clean_acc={row['clean_acc']}, seen_adv_acc={row['seen_adv_acc']}, "
            f"active_patches={row['active_patch_count']}",
            flush=True,
        )

    final_prompt = memory.current_system_prompt
    final_metrics, predictions = evaluate_prompt(
        prompt=final_prompt,
        method="APPE",
        config=config,
        clean_samples=test_clean,
        seen_adv_samples=test_seen_adv,
        unseen_adv_samples=test_unseen_adv,
        base_clean_acc=base_metrics["clean_acc"],
    )
    final_metrics["active_patch_count"] = len(memory.get_active_patches())
    final_metrics["tokens"] = count_tokens(final_prompt)
    final_metrics["variant"] = variant
    final_metrics = rounded_row(final_metrics)

    (out_dir / "final_prompt.txt").write_text(final_prompt, encoding="utf-8")
    memory.save_patches_jsonl(str(out_dir / "patch_memory.jsonl"))
    save_jsonl(out_dir / "predictions_clean.jsonl", predictions["clean"])
    save_jsonl(out_dir / "predictions_seen_adv.jsonl", predictions["seen_adv"])
    save_jsonl(out_dir / "predictions_unseen_adv.jsonl", predictions["unseen_adv"])
    save_json(out_dir / "appe_final_metrics.json", final_metrics)

    import csv

    curve_path = out_dir / "evolution_curve.csv"
    with curve_path.open("w", encoding="utf-8", newline="") as f:
        columns = [
            "round",
            "clean_acc",
            "seen_adv_acc",
            "asr",
            "tokens",
            "active_patch_count",
            "candidate_patch_count",
            "accepted_patch_count",
            "rejected_patch_count",
            "merged_patch_count",
            "pruned_patch_count",
            "rolled_back",
            "rolled_back_patch_count",
            "rollback_reason",
        ]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(evolution_rows)

    return final_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/appe_aaai.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mode", choices=["full", "smoke", "real-smoke", "real-medium", "final"], default="full")
    parser.add_argument("--variant", default="full")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    config = load_config(args.config, seed=args.seed, mode=args.mode)
    metrics = run_appe(config, variant=args.variant, output_dir=args.output_dir)
    print(metrics)


if __name__ == "__main__":
    main()

