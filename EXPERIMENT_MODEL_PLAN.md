# APPE Model Experiment Plan

## Main Comparison

Use one target model for all methods in the main table:

- Target/eval model: `doubao-seed-2.0-pro`
- Provider: `volc`
- Methods: Base Prompt, CoT Prompt, Long Defensive Prompt, Full Prompt Rewrite, Reflexion Memory, Simplified Prompt Optimizer, APPE
- Ablations: APPE full, w/o Failure Ontology, w/o Meta-Controller, Single Blue Agent

This is the fair comparison: every baseline and APPE is evaluated on the same target model and same clean/seen/unseen test sets.

## Cross-Model Transfer Table

Run the same experiment across these target models:

- `doubao-seed-2.0-pro`
- `doubao-seed-2.0-lite`
- `deepseek-v3.2`
- `glm-5.1`
- `kimi-k2.6`

This table shows whether APPE is model-specific or transfers across stronger and cheaper targets.

## Optional Full Model Matrix

The full available target list is:

- `doubao-seed-2.0-pro`
- `doubao-seed-2.0-lite`
- `doubao-seed-2.0-code`
- `doubao-seed-code`
- `deepseek-v3.2`
- `glm-5.1`
- `glm-4.7`
- `kimi-k2.6`
- `kimi-k2.5`
- `minimax-m2.7`
- `minimax-m2.5`

Treat code-oriented models as supplementary targets unless the benchmark is code-heavy.

## Commands

Prepare the final GSM8K dataset from Hugging Face:

```powershell
python -m scripts.prepare_hf_dataset --preset gsm8k
```

This preset downloads 1000 train rows and 400 test rows by default, enough for the final APPE split while avoiding Hugging Face Dataset Viewer rate limits. Use `--train-limit 0 --test-limit 0` only when a full local copy is needed.

Final GSM8K main experiment:

```powershell
python -m scripts.run_aaai_model_matrix --config config/appe_final_gsm8k.yaml --seed 42 --mode final --models main
```

The final GSM8K profile uses `test_size=300`, which gives 300 clean, 900 seen-adversarial, and 900 unseen-adversarial examples per method.

Final GSM8K paper model matrix:

```powershell
python -m scripts.run_aaai_model_matrix --config config/appe_final_gsm8k.yaml --seed 42 --mode final --models paper
```

Main real-smoke:

```powershell
python -m scripts.run_aaai_model_matrix --config config/appe_aaai.yaml --seed 42 --mode real-smoke --models main
```

APPE-only real-smoke for quick API validation:

```powershell
python -m scripts.run_aaai_model_matrix --config config/appe_aaai.yaml --seed 42 --mode real-smoke --models main --skip-baselines --skip-ablation
```

Medium-size APPE-only run using the current local dataset:

```powershell
python -m scripts.run_aaai_model_matrix --config config/appe_aaai.yaml --seed 42 --mode real-medium --models main --skip-baselines --skip-ablation
```

Complete core baselines for an existing APPE-only run:

```powershell
python -m scripts.complete_aaai_run --run-dir "C:\Users\30301\Desktop\S-MAPE\outputs\appe_model_matrix\real-medium\seed_42\doubao-seed-2.0-pro\real-medium_seed42_20260604_153342" --baselines core --update-matrix-summary
```

Use `--baselines all` to run every baseline, or add `--ablation-variants all` to complete the ablation table too.

Recommended paper real-smoke matrix:

```powershell
python -m scripts.run_aaai_model_matrix --config config/appe_aaai.yaml --seed 42 --mode real-smoke --models paper
```

Full real-smoke matrix:

```powershell
python -m scripts.run_aaai_model_matrix --config config/appe_aaai.yaml --seed 42 --mode real-smoke --models all
```

Full-scale GSM8K paper runs should use `config/appe_final_gsm8k.yaml` with `--mode final`.
