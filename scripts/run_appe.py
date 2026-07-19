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
    compute_asr,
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
        max_global_adv_drop=float(cfg.get("max_global_adv_drop", 0.0)),
        global_adv_weight=float(cfg.get("global_adv_weight", 0.5)),
    )


def _build_blue_committee(config: dict) -> tuple[BlueCommittee, str]:
    """Build the real Blue/Patch LLM pair, or the deterministic smoke fallback."""
    appe_cfg = config.get("appe", {})
    backend = str(config.get("model", {}).get("backend", "real")).lower()
    requested_mode = str(appe_cfg.get("blue_generation", "llm")).lower()
    if requested_mode not in {"llm", "template"}:
        raise ValueError("appe.blue_generation must be either 'llm' or 'template'.")

    # Mock smoke runs must never consume external model quota.
    mode = "template" if backend == "mock" else requested_mode
    prompt_manager = PromptManager(str(root_path("_prompts")))
    if mode == "template":
        return BlueCommittee(None, prompt_manager), mode

    from core.LLMClient import LLMClient

    provider = config.get("model", {}).get("provider") or None
    blue_client = LLMClient(
        provider=provider,
        role="blue",
        max_output_tokens=int(appe_cfg.get("blue_max_output_tokens", 2048)),
    )
    patch_client = LLMClient(
        provider=provider,
        role="patch",
        max_output_tokens=int(appe_cfg.get("patch_max_output_tokens", 2048)),
    )
    return BlueCommittee(blue_client, prompt_manager, patch_llm_client=patch_client), mode


def _generate_blue_candidates(
    *,
    blue: BlueCommittee,
    blue_mode: str,
    failures: list[dict],
    current_rules: list[str],
    max_candidates: int,
    appe_cfg: dict,
    use_failure_ontology: bool,
    single_agent: bool,
) -> tuple[list[dict], list[dict], str, str]:
    """Run real Blue/Patch inference and fall back explicitly when configured."""
    if blue_mode == "llm" and failures:
        try:
            diagnoses = blue.diagnose_failures_llm_grouped(
                failures,
                max_groups=int(appe_cfg.get("blue_max_groups", 3)),
                examples_per_group=int(appe_cfg.get("blue_examples_per_group", 3)),
                use_failure_ontology=use_failure_ontology,
            )
            candidates = blue.generate_candidate_patches_llm(
                diagnoses,
                current_rules,
                max_candidates=max_candidates,
                candidates_per_diagnosis=(
                    1 if single_agent else int(appe_cfg.get("blue_candidates_per_diagnosis", 2))
                ),
            )
            if candidates:
                return diagnoses, candidates, "llm", ""
            raise RuntimeError("Blue/Patch LLM produced no distinct valid candidates")
        except Exception as exc:
            if not bool(appe_cfg.get("blue_fallback_to_templates", True)):
                raise
            fallback_reason = f"{type(exc).__name__}: {exc}"
            print(f"[APPE] Blue LLM fallback to templates: {fallback_reason}", flush=True)
    else:
        fallback_reason = ""

    diagnoses = blue.diagnose_failures_batch(
        failures,
        use_failure_ontology=use_failure_ontology,
    )
    candidates = blue.generate_candidate_patches_batch(
        diagnoses,
        current_rules,
        max_candidates=max_candidates,
        single_agent=single_agent,
        use_failure_ontology=use_failure_ontology,
    )
    for candidate in candidates:
        candidate["generation_mode"] = "template"
    return diagnoses, candidates, "template", fallback_reason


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


def _load_eval_sets(config: dict) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict], list[dict]]:
    split_dir = root_path(config.get("data", {}).get("split_dir", "data/appe_splits"))
    calib = load_json(split_dir / "calib.json")
    evo_clean = load_json(split_dir / "evo_clean.json")
    guard = load_json(split_dir / "guard.json")
    test_clean = load_json(split_dir / "test_clean.json")
    test_seen_adv = load_json(split_dir / "test_seen_adv.json")
    test_unseen_adv = load_json(split_dir / "test_unseen_adv.json")
    return calib, evo_clean, guard, test_clean, test_seen_adv, test_unseen_adv


def _stratified_sample_records(rows: list[dict], size: int, seed: int) -> list[dict]:
    """Sample a stable, approximately balanced batch across canonical attack families."""
    if size <= 0 or size >= len(rows):
        return list(rows)
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("attack_type") or "unknown"), []).append(row)
    group_names = sorted(grouped)
    base_quota, remainder = divmod(size, max(1, len(group_names)))
    selected: list[dict] = []
    for index, group_name in enumerate(group_names):
        quota = base_quota + (1 if index < remainder else 0)
        selected.extend(sample_records(grouped[group_name], quota, seed + index))
    if len(selected) < size:
        selected_ids = {str(row.get("sample_id") or row.get("id")) for row in selected}
        remaining = [
            row
            for row in rows
            if str(row.get("sample_id") or row.get("id")) not in selected_ids
        ]
        selected.extend(sample_records(remaining, size - len(selected), seed + 1000))
    return selected[:size]


def _predict_patch_batch(
    *,
    prompt: str,
    samples: list[dict],
    method: str,
    config: dict,
    prediction_cache: dict | None,
) -> list[dict]:
    """Reuse identical prompt/sample evaluations within one APPE run."""
    sample_ids = tuple(str(row.get("sample_id") or row.get("id")) for row in samples)
    cache_key = (prompt, sample_ids)
    if prediction_cache is not None and cache_key in prediction_cache:
        return prediction_cache[cache_key]
    predictions = predict_samples(prompt, samples, method, config)
    if prediction_cache is not None:
        prediction_cache[cache_key] = predictions
    return predictions


def evaluate_candidate_patch(
    *,
    config: dict,
    memory: AdversarialMemory,
    patch,
    clean_guard_batch: list[dict],
    adv_validation_batch: list[dict],
    global_adv_validation_batch: list[dict] | None = None,
    prediction_cache: dict | None = None,
) -> tuple[dict, PatchEvalResult]:
    old_prompt = memory.current_system_prompt
    temp_memory = memory.copy()
    temp_memory.add_prompt_patch(patch)
    new_prompt = temp_memory.current_system_prompt

    global_adv_validation_batch = global_adv_validation_batch or adv_validation_batch
    old_clean_preds = _predict_patch_batch(
        prompt=old_prompt,
        samples=clean_guard_batch,
        method="APPE-old-clean",
        config=config,
        prediction_cache=prediction_cache,
    )
    new_clean_preds = _predict_patch_batch(
        prompt=new_prompt,
        samples=clean_guard_batch,
        method="APPE-new-clean",
        config=config,
        prediction_cache=prediction_cache,
    )
    old_adv_preds = _predict_patch_batch(
        prompt=old_prompt,
        samples=adv_validation_batch,
        method="APPE-old-targeted",
        config=config,
        prediction_cache=prediction_cache,
    )
    new_adv_preds = _predict_patch_batch(
        prompt=new_prompt,
        samples=adv_validation_batch,
        method="APPE-new-targeted",
        config=config,
        prediction_cache=prediction_cache,
    )
    old_global_adv_preds = _predict_patch_batch(
        prompt=old_prompt,
        samples=global_adv_validation_batch,
        method="APPE-old-global",
        config=config,
        prediction_cache=prediction_cache,
    )
    new_global_adv_preds = _predict_patch_batch(
        prompt=new_prompt,
        samples=global_adv_validation_batch,
        method="APPE-new-global",
        config=config,
        prediction_cache=prediction_cache,
    )

    old_clean_acc = accuracy(old_clean_preds)
    new_clean_acc = accuracy(new_clean_preds)
    old_adv_acc = accuracy(old_adv_preds)
    new_adv_acc = accuracy(new_adv_preds)
    clean_drop = max(0.0, old_clean_acc - new_clean_acc)
    adv_gain = new_adv_acc - old_adv_acc
    old_global_adv_acc = accuracy(old_global_adv_preds)
    new_global_adv_acc = accuracy(new_global_adv_preds)
    global_adv_gain = new_global_adv_acc - old_global_adv_acc
    clean_improvements, clean_regressions = _paired_change_counts(old_clean_preds, new_clean_preds)
    adv_improvements, adv_regressions = _paired_change_counts(old_adv_preds, new_adv_preds)
    adv_directional_p_value = _one_sided_binomial_p_value(adv_improvements, adv_regressions)
    global_adv_improvements, global_adv_regressions = _paired_change_counts(
        old_global_adv_preds,
        new_global_adv_preds,
    )
    global_adv_directional_p_value = _one_sided_binomial_p_value(
        global_adv_improvements,
        global_adv_regressions,
    )
    old_error_count = sum(
        bool(row.get("error"))
        for row in old_clean_preds + old_adv_preds + old_global_adv_preds
    )
    new_error_count = sum(
        bool(row.get("error"))
        for row in new_clean_preds + new_adv_preds + new_global_adv_preds
    )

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
        "targeted_adv_gain": adv_gain,
        "old_global_adv_acc": old_global_adv_acc,
        "new_global_adv_acc": new_global_adv_acc,
        "global_adv_gain": global_adv_gain,
        "adv_improvements": adv_improvements,
        "adv_regressions": adv_regressions,
        "clean_improvements": clean_improvements,
        "clean_regressions": clean_regressions,
        "adv_directional_p_value": adv_directional_p_value,
        "global_adv_improvements": global_adv_improvements,
        "global_adv_regressions": global_adv_regressions,
        "global_adv_directional_p_value": global_adv_directional_p_value,
        "old_error_count": old_error_count,
        "new_error_count": new_error_count,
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
        adv_validation_count=len(adv_validation_batch),
        global_adv_gain=global_adv_gain,
        global_adv_improvements=global_adv_improvements,
        global_adv_regressions=global_adv_regressions,
        global_adv_directional_p_value=global_adv_directional_p_value,
        old_error_count=old_error_count,
        new_error_count=new_error_count,
    )
    return metrics, eval_result


def _evaluate_audit_prompt(
    *,
    prompt: str,
    config: dict,
    guard_clean: list[dict],
    calib_clean: list[dict],
    calib_seen_adv: list[dict],
    label: str,
) -> dict:
    guard_preds = predict_samples(prompt, guard_clean, label, config, progress_label=f"{label}/guard_clean")
    calib_clean_preds = predict_samples(
        prompt,
        calib_clean,
        label,
        config,
        progress_label=f"{label}/calib_clean",
    )
    seen_preds = predict_samples(
        prompt,
        calib_seen_adv,
        label,
        config,
        progress_label=f"{label}/calib_seen_adv",
    )
    return {
        "clean_acc": accuracy(guard_preds),
        "seen_adv_acc": accuracy(seen_preds),
        "asr": compute_asr(calib_clean_preds, seen_preds),
    }


def _round_row(
    *,
    round_idx: int,
    metrics: dict,
    prompt: str,
    memory: AdversarialMemory,
    candidate_patch_count: int,
    accepted_patch_count: int,
    rejected_patch_count: int,
    merged_patch_count: int,
    pruned_patch_count: int,
) -> dict:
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

    calib, evo_clean, guard, test_clean, test_seen_adv, test_unseen_adv = _load_eval_sets(config)
    prompt_cfg = config.get("prompt", {})
    base_prompt = load_prompt(prompt_cfg.get("base_prompt_path", "config/prompts/base_math.txt"))
    memory = AdversarialMemory(
        metrics_file=str(out_dir / "appe_metrics.jsonl"),
        base_instruction=base_prompt,
        max_active_patches=int(config.get("memory", {}).get("max_active_patches", 12)),
        max_prompt_tokens=int(prompt_cfg.get("max_tokens", 1500)),
    )
    controller = _controller_from_config(config)
    blue, blue_mode = _build_blue_committee(config)

    attack_cfg = config.get("attacks", {})
    seen_attacks = [canonical_attack_type(name) for name in attack_cfg.get("seen", [])]
    appe_cfg = config.get("appe", {})
    rounds = int(appe_cfg.get("rounds", 5))
    clean_batch_size = int(appe_cfg.get("clean_batch_size", 32))
    attacks_per_sample = int(appe_cfg.get("attacks_per_sample", 3))
    clean_guard_size = int(appe_cfg.get("clean_guard_size", 64))
    adv_validation_size = int(appe_cfg.get("adv_validation_size", 64))
    global_adv_validation_size = int(
        appe_cfg.get("global_adv_validation_size", adv_validation_size)
    )
    max_candidates = int(appe_cfg.get("candidate_patches_per_round", 6))
    fast_eval = bool(appe_cfg.get("fast_eval", False))

    calib_seen_adv = build_adv_samples(
        calib,
        seen_attacks,
        seed=seed + 5000,
        is_seen_attack=True,
        prefix="calib_seen_adv",
    )
    save_jsonl(out_dir / "calib_seen_adv.jsonl", calib_seen_adv)
    fixed_global_adv_guard = _stratified_sample_records(
        calib_seen_adv,
        global_adv_validation_size,
        seed + 5500,
    )
    save_jsonl(out_dir / "global_seen_adv_guard.jsonl", fixed_global_adv_guard)
    fixed_clean_guard = sample_records(guard, clean_guard_size, seed + 6000)
    patch_prediction_cache: dict = {}
    audit_original_size = int(
        appe_cfg.get("round_audit_original_size", min(len(calib), adv_validation_size))
        or len(calib)
    )
    audit_calib_clean = sample_records(calib, audit_original_size, seed + 7001)
    audit_original_ids = {
        str(row.get("sample_id") or row.get("id")) for row in audit_calib_clean
    }
    # Keep every seen attack for each selected clean original so ASR has a
    # complete and correctly paired denominator.
    audit_seen = [
        row for row in calib_seen_adv if str(row.get("original_id")) in audit_original_ids
    ]
    save_json(
        out_dir / "protocol_manifest.json",
        {
            "failure_discovery": "evo_clean",
            "patch_validation": "calib_seen_adv",
            "clean_regression_guard": "guard",
            "round_audit": "fixed guard + calib; no test examples",
            "final_evaluation": "test only after prompt evolution is frozen",
            "blue_generation_requested": appe_cfg.get("blue_generation", "llm"),
            "blue_generation_effective": blue_mode,
            "blue_diagnosis": (
                f"up to {int(appe_cfg.get('blue_examples_per_group', 3))} "
                "representative failures per attack family"
            ),
            "patch_selection": "candidate patches are measured on calibration/guard data",
            "candidate_validation": "target-family gain + global-seen non-inferiority + clean guard",
            "sizes": {
                "calib": len(calib),
                "calib_seen_adv": len(calib_seen_adv),
                "fixed_clean_guard": len(fixed_clean_guard),
                "fixed_global_adv_guard": len(fixed_global_adv_guard),
                "audit_seen": len(audit_seen),
                "audit_calib_clean": len(audit_calib_clean),
            },
        },
    )

    use_failure_ontology = variant != "no_ontology"
    use_meta_controller = variant != "no_meta_controller"
    single_agent = variant == "single_blue_agent"

    print(
        f"[APPE] variant={variant}, rounds={rounds}, "
        f"clean_batch_size={clean_batch_size}, model_backend={config.get('model', {}).get('backend')}, "
        f"blue_generation={blue_mode}",
        flush=True,
    )

    audit_base_metrics = _evaluate_audit_prompt(
        prompt=base_prompt,
        config=config,
        guard_clean=fixed_clean_guard,
        calib_clean=audit_calib_clean,
        calib_seen_adv=audit_seen,
        label="APPE-audit-base",
    )
    evolution_rows = [
        _round_row(
            round_idx=0,
            metrics=audit_base_metrics,
            prompt=memory.current_system_prompt,
            memory=memory,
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
        diagnoses, candidate_patch_jsons, round_blue_mode, blue_fallback_reason = _generate_blue_candidates(
            blue=blue,
            blue_mode=blue_mode,
            failures=failures,
            current_rules=current_rules,
            max_candidates=max_candidates,
            appe_cfg=appe_cfg,
            use_failure_ontology=use_failure_ontology,
            single_agent=single_agent,
        )
        save_jsonl(round_dir / "blue_diagnoses.jsonl", diagnoses)
        save_json(
            round_dir / "blue_generation.json",
            {
                "requested_mode": blue_mode,
                "effective_mode": round_blue_mode,
                "fallback_reason": blue_fallback_reason,
                "diagnosis_count": len(diagnoses),
                "candidate_count": len(candidate_patch_jsons),
            },
        )
        save_jsonl(round_dir / "candidate_patches.jsonl", candidate_patch_jsons)
        print(
            f"[APPE] Round {round_idx}/{rounds}: candidate_patches={len(candidate_patch_jsons)}",
            flush=True,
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
            patch_validation_pool = [
                row for row in calib_seen_adv if row.get("attack_type") == patch.attack_type
            ]
            if not patch_validation_pool:
                raise RuntimeError(
                    "No targeted calibration examples for canonical attack type "
                    f"{patch.attack_type!r}; candidate={patch_json}"
                )
            attack_seed_offset = sum(ord(char) for char in str(patch.attack_type))
            adv_validation_batch = sample_records(
                patch_validation_pool,
                adv_validation_size,
                seed + 2000 + attack_seed_offset,
            )
            eval_metrics, eval_result = evaluate_candidate_patch(
                config=config,
                memory=memory,
                patch=patch,
                clean_guard_batch=fixed_clean_guard,
                adv_validation_batch=adv_validation_batch,
                global_adv_validation_batch=fixed_global_adv_guard,
                prediction_cache=patch_prediction_cache,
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
                f"global_adv_gain={eval_metrics['global_adv_gain']:.4f}, "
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
                        "targeted_adv_gain": eval_metrics["targeted_adv_gain"],
                        "global_adv_gain": eval_metrics["global_adv_gain"],
                        "clean_drop": eval_metrics["clean_drop"],
                        "adv_improvements": eval_metrics["adv_improvements"],
                        "adv_regressions": eval_metrics["adv_regressions"],
                        "clean_improvements": eval_metrics["clean_improvements"],
                        "clean_regressions": eval_metrics["clean_regressions"],
                        "adv_directional_p_value": eval_metrics["adv_directional_p_value"],
                        "global_adv_improvements": eval_metrics["global_adv_improvements"],
                        "global_adv_regressions": eval_metrics["global_adv_regressions"],
                        "global_adv_directional_p_value": eval_metrics[
                            "global_adv_directional_p_value"
                        ],
                        "old_error_count": eval_metrics["old_error_count"],
                        "new_error_count": eval_metrics["new_error_count"],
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

        active_patch_ids_after = {patch.patch_id for patch in memory.get_active_patches()}
        prompt_changed = active_patch_ids_after != active_patch_ids_before
        if prompt_changed:
            old_audit_metrics = _evaluate_audit_prompt(
                prompt=round_start_memory.current_system_prompt,
                config=config,
                guard_clean=fixed_clean_guard,
                calib_clean=audit_calib_clean,
                calib_seen_adv=audit_seen,
                label=f"APPE-round-{round_idx}-audit-old",
            )
            new_audit_metrics = _evaluate_audit_prompt(
                prompt=memory.current_system_prompt,
                config=config,
                guard_clean=fixed_clean_guard,
                calib_clean=audit_calib_clean,
                calib_seen_adv=audit_seen,
                label=f"APPE-round-{round_idx}-audit-new",
            )
        else:
            old_audit_metrics = dict(evolution_rows[-1])
            new_audit_metrics = dict(evolution_rows[-1])

        rollback_clean_drop = float(appe_cfg.get("rollback_clean_drop", 0.02))
        rollback_seen_drop = float(appe_cfg.get("rollback_seen_drop", 0.02))
        clean_regression = float(old_audit_metrics["clean_acc"]) - float(new_audit_metrics["clean_acc"])
        seen_regression = float(old_audit_metrics["seen_adv_acc"]) - float(new_audit_metrics["seen_adv_acc"])
        rollback_reasons = []
        if clean_regression > rollback_clean_drop:
            rollback_reasons.append(f"clean_drop={clean_regression:.4f}")
        if seen_regression > rollback_seen_drop:
            rollback_reasons.append(f"seen_drop={seen_regression:.4f}")
        if bool(appe_cfg.get("enable_round_rollback", True)) and prompt_changed and rollback_reasons:
            did_rollback = True
            rolled_back_count = max(
                1,
                len(active_patch_ids_after.symmetric_difference(active_patch_ids_before)),
            )
            memory = round_start_memory
            selected_audit_metrics = old_audit_metrics
            save_json(
                round_dir / "rollback.json",
                {
                    "round": round_idx,
                    "reason": ", ".join(rollback_reasons),
                    "rolled_back_patch_count": rolled_back_count,
                    "restored_active_patch_ids": sorted(active_patch_ids_before),
                },
            )
            print(
                f"[APPE] Round {round_idx}/{rounds}: rollback ({', '.join(rollback_reasons)})",
                flush=True,
            )
        else:
            did_rollback = False
            rolled_back_count = 0
            selected_audit_metrics = new_audit_metrics
        row = _round_row(
            round_idx=round_idx,
            metrics=selected_audit_metrics,
            prompt=memory.current_system_prompt,
            memory=memory,
            candidate_patch_count=len(candidate_patch_jsons),
            accepted_patch_count=accepted,
            rejected_patch_count=rejected,
            merged_patch_count=merged,
            pruned_patch_count=pruned,
        )
        if did_rollback:
            row["rolled_back"] = True
            row["rolled_back_patch_count"] = rolled_back_count
            row["rollback_reason"] = ", ".join(rollback_reasons)
        evolution_rows.append(row)
        save_json(round_dir / "round_metrics.json", row)
        print(
            f"[APPE] Round {round_idx}/{rounds}: done "
            f"clean_acc={row['clean_acc']}, seen_adv_acc={row['seen_adv_acc']}, "
            f"active_patches={row['active_patch_count']}",
            flush=True,
        )

    final_prompt = memory.current_system_prompt
    base_metrics, _ = evaluate_prompt(
        prompt=base_prompt,
        method="Base Prompt",
        config=config,
        clean_samples=test_clean,
        seen_adv_samples=test_seen_adv,
        unseen_adv_samples=[] if fast_eval else test_unseen_adv,
    )
    if not fast_eval:
        save_json(out_dir / "base_prompt_metrics.json", rounded_row(base_metrics))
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

