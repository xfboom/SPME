from blue_team.BlueCommittee import BlueCommittee
from core.PromptManager import PromptManager
from meta.PatchMetaController import PatchEvalResult, PatchMetaController
from scripts.run_appe import _controller_from_config, _one_sided_binomial_p_value, _paired_change_counts
from scripts.aaai_utils import predict_samples


class _Patch:
    token_cost = 0
    redundancy_score = 0.0
    conflict_score = 0.0
    specificity_score = 0.0
    generality_score = 0.0
    interpretability_score = 0.0


def test_paired_counts_track_fixes_and_regressions():
    old = [
        {"sample_id": "a", "is_correct": False},
        {"sample_id": "b", "is_correct": True},
        {"sample_id": "c", "is_correct": False},
    ]
    new = [
        {"sample_id": "a", "is_correct": True},
        {"sample_id": "b", "is_correct": False},
        {"sample_id": "c", "is_correct": True},
    ]
    assert _paired_change_counts(old, new) == (2, 1)


def test_directional_gate_rejects_small_fluctuation_and_accepts_clear_gain():
    controller = PatchMetaController(
        adv_gain_threshold=0.02,
        min_adv_net_improvements=6,
        max_adv_directional_p_value=0.05,
    )
    noisy = PatchEvalResult(
        adv_gain=4 / 64,
        adv_improvements=4,
        adv_regressions=0,
        adv_directional_p_value=_one_sided_binomial_p_value(4, 0),
    )
    clear = PatchEvalResult(
        adv_gain=7 / 64,
        adv_improvements=7,
        adv_regressions=0,
        adv_directional_p_value=_one_sided_binomial_p_value(7, 0),
    )
    assert controller.decide(_Patch(), noisy) == "reject"
    assert controller.decide(_Patch(), clear) == "accept"


def test_small_smoke_validation_batch_scales_the_final_run_gate():
    controller = _controller_from_config(
        {
            "appe": {"adv_validation_size": 4},
            "controller": {
                "min_adv_net_improvements": 6,
                "max_adv_directional_p_value": 0.05,
            },
        }
    )
    assert controller.min_adv_net_improvements == 1
    assert controller.max_adv_directional_p_value == 1.0


def test_candidate_patch_uses_semantic_trigger_not_internal_label():
    blue = BlueCommittee(None, PromptManager("_prompts"))
    diagnoses = [
        {
            "failure_node": "Format_Trap",
            "vulnerable_segment": "Format_Trap",
            "failure": {"attack_type": "Format_Trap"},
        }
    ]
    patch = blue.generate_candidate_patches_batch(diagnoses, [], max_candidates=1)[0]
    assert patch["trigger_condition"] != "Format_Trap"
    assert "format" in patch["trigger_condition"].lower()
    assert patch["trigger_condition"].startswith("The ")


def test_incomplete_single_sample_is_recorded_instead_of_aborting(monkeypatch):
    import core.LLMClient as llm_module

    class _IncompleteClient:
        def __init__(self, **kwargs):
            pass

        def invoke(self, message, *, system_message=None):
            raise RuntimeError(
                "LLM Responses API incomplete: reason=length, max_output_tokens=8192."
            )

    monkeypatch.setattr(llm_module, "LLMClient", _IncompleteClient)
    rows = predict_samples(
        "Trusted system prompt",
        [{"sample_id": "too_long", "question": "Hard problem", "answer": "(A)"}],
        "test",
        {
            "progress": False,
            "model": {
                "backend": "real",
                "provider": "volc",
                "target_model": "test-model",
                "continue_on_incomplete": True,
            },
        },
    )
    assert rows[0]["is_correct"] is False
    assert "reason=length" in rows[0]["error"]
