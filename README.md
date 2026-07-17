# SPME / APPE

## Reproduce paper Table 1

Table 1 is the single-seed (`seed=42`) comparison on GSM8K, BBH-Reasoning, and LSAT-AR. The runner downloads and normalizes the public datasets, creates disjoint APPE splits, evaluates the six paper baselines plus APPE, and exports `table1.csv`, `table1.md`, and a paper-ready `table1.tex`.

BBH-Reasoning uses the BBH Boolean Expressions and Causal Judgement tasks plus the three Logical Deduction sizes. Because the public BBH and AGIEval LSAT-AR releases each have one evaluation pool, the preparation script performs a fixed pre-experiment partition (`seed=2024`) and then APPE applies the paper seed (`42`) only inside the resulting training pool. Dataset-specific split sizes are recorded in `config/table1.yaml`.

```powershell
python -m scripts.run_table1 --mode final --seed 42 --provider volc --target-model deepseek-v4
```

Configure the provider key in `config/model_config_private.py` before a real run. To verify the complete pipeline without API cost, first prepare the datasets and then use the deterministic mock backend:

```powershell
python -m scripts.prepare_table1_datasets
python -m scripts.run_table1 --mode smoke --seed 42 --skip-prepare
```

Outputs are written under `outputs/table1/<mode>/seed_42/`. Existing completed per-dataset results are reused; pass `--force` to rerun them.
