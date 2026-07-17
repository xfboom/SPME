import csv

from scripts.prepare_table1_datasets import normalize_bbh, normalize_gsm8k, normalize_lsat_ar
from scripts.run_table1 import aggregate_table1


def test_table1_dataset_normalizers():
    gsm = normalize_gsm8k(
        {"question": "How many?", "answer": "work\n#### 12"}, split="train", row_idx=3
    )
    assert gsm["answer"] == "12"

    bbh = normalize_bbh(
        {"inputs": "True and not False is", "targets": ["True"]},
        split="validation",
        row_idx=2,
        config="boolean_expressions",
    )
    assert bbh["answer"] == "True"
    assert bbh["source_config"] == "boolean_expressions"

    lsat = normalize_lsat_ar(
        {"context": "Rules", "question": "Which?", "answers": ["one", "two", "three"], "label": 1},
        split="test",
        row_idx=4,
    )
    assert lsat["answer"] == "(B)"
    assert "(B) two" in lsat["question"]


def test_table1_aggregator_maps_paper_method_names(tmp_path):
    rows = []
    source_names = [
        "Base Prompt",
        "CoT Prompt",
        "Long Defensive Prompt",
        "Full Prompt Rewrite",
        "Reflexion Memory",
        "Simplified Prompt Optimizer",
        "APPE",
    ]
    for idx, name in enumerate(source_names):
        rows.append(
            {
                "method": name,
                "clean_acc": str(0.9 - idx * 0.01),
                "seen_adv_acc": "0.5",
                "unseen_adv_acc": "0.4",
            }
        )
    table = aggregate_table1({name: rows for name in ("gsm8k", "bbh_reasoning", "lsat_ar")}, tmp_path)
    assert [row["method"] for row in table] == ["Base", "CoT", "LongDef", "GlobalDef", "FreeRef", "ValSelect", "APPE"]
    assert table[3]["gsm8k_clean_acc"] == "0.8700"
    assert table[3]["gsm8k_heldout_acc"] == "0.4000"
    with (tmp_path / "table1.csv").open(encoding="utf-8", newline="") as handle:
        exported = list(csv.DictReader(handle))
    assert len(exported) == 7
    assert "\\multicolumn{3}{c}{GSM8K}" in (tmp_path / "table1.tex").read_text(encoding="utf-8")
