# SPME / APPE

## Reproduce paper Table 1

Table 1 is the single-seed (`seed=42`) comparison on GSM8K, BBH-Reasoning, and LSAT-AR. The runner downloads and normalizes the public datasets, creates disjoint APPE splits, evaluates the six paper baselines plus APPE, and exports `table1.csv`, `table1.md`, and a paper-ready `table1.tex`.

Protocol v4 keeps the roles of the splits strict: `evo_clean` discovers failures, adversarial examples derived from `calib` validate patches, `guard` detects clean regressions, and the test split is evaluated only after prompt evolution is frozen. ValSelect also selects on calibration data, and held-out-specific rules are excluded from LongDef. In APPE, the `blue` model synthesizes each diagnosis from multiple failures and the independent `patch` model proposes structured candidate rules. Each candidate must improve its canonical target attack family while remaining non-inferior on a balanced global Seen guard and preserving clean accuracy.

BBH-Reasoning uses the BBH Boolean Expressions and Causal Judgement tasks plus the three Logical Deduction sizes. Because the public BBH and AGIEval LSAT-AR releases each have one evaluation pool, the preparation script performs a fixed pre-experiment partition (`seed=2024`) and then APPE applies the paper seed (`42`) only inside the resulting training pool. Dataset-specific split sizes are recorded in `config/table1.yaml`.

```powershell
python -m scripts.run_table1 --mode final --seed 42 --provider volc --target-model deepseek-v4
```

The `blue` and `patch` role models are configured independently in `config/model_config.py` (or overridden privately in `config/model_config_private.py`). A small real-backend check that exercises both LLM roles is:

```powershell
python -m scripts.run_table1 --mode real-smoke --seed 42 --datasets gsm8k --provider volc --target-model deepseek-v4-flash --blue-generation llm --skip-prepare --force
```

Each APPE round records the diagnoses in `blue_diagnoses.jsonl` and writes `blue_generation.json`; `effective_mode: llm` confirms that the real Blue/Patch path ran. The formal configs set `blue_fallback_to_templates: false`, so invalid or incomplete Blue/Patch output stops the run instead of silently mixing LLM and template candidates. Set it to `true` only when an explicit resilient fallback is desired.

Configure the provider key in `config/model_config_private.py` before a real run. To verify the complete pipeline without API cost, first prepare the datasets and then use the deterministic mock backend:

```powershell
python -m scripts.prepare_table1_datasets
python -m scripts.run_table1 --mode smoke --seed 42 --skip-prepare
```

Outputs are written under `outputs/table1/<mode>/seed_42/`. Existing completed per-dataset results are reused only when their `protocol_version.txt` matches the current protocol; legacy results are rerun automatically. Pass `--force` to rerun a matching result.
