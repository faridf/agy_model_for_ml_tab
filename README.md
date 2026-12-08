# HydridePhysics-Antigravity (`agy_model_for_ml_tab`)

Physics-informed machine-learning models and reproducible `qei-repro/1` (`cpu-tabular`) bundle for the SDSU Lab Hydride Superconductivity ML Challenge (`tc-k-random-1` and `tc-open-1`).

> **Code-only repository:** This repository contains source code, bundle configuration, lockfile, and model cards only. No lab database files, board CSVs, derived feature tables, out-of-fold predictions, trained weights, or credentials are included; the challenge sandbox supplies `QEI_TRAIN_CSV` and `QEI_TEST_CSV` at runtime.

## Physical Design Principles

All 135 features in `features.py` are computed deterministically in pure Python/NumPy from the 35 `qei-repro/1` board `input_columns` (`outside_data = false`):

1. **Volumetric Normalization & Two-Channel Hopfield DOS:** Converts per-atom DOS to volumetric density ($\rho_{\mathrm{at}} = 1/V_{\mathrm{at}}$) and separates the high-pressure H--H channel $\mathcal{C}_{\mathrm{HH}}/V = N_{\mathrm{H}}^2/(N_{\mathrm{tot}}V)$ from the low-pressure M--H channel $\mathcal{C}_{\mathrm{MH}}/V = 2N_{\mathrm{H}}N_M/(N_{\mathrm{tot}}V)$.
2. **First-Principles Hopfield Scaling:** Encodes non-circular scaling $A_{0,\mathrm{H}} \propto \rho_{\mathrm{at}}^{0.68} (d_{\mathrm{HH}}^{\min})^{-0.97} H_{\mathrm{DOS}}^{1/3}$, host-mass Debye scaling $M_{\mathrm{host}}^{-1/4}$, and covalent M--H compression ratio $d_{\mathrm{MH}}/(r_{\mathrm{cov},M}+r_{\mathrm{cov,H}})$.
3. **Closed-Shell $\pm 1e^-$ VEC & Opposite Electronegativity Laws:** Parses composition in pure Python to compute active valence electron count per formula unit, distance to closed shells ($8, 16, 18, 24$), and host ($\max \chi$) vs.\ donor ($\min \chi$) Pauling electronegativity contrasts.
4. **Calibrated Local-ELF Molecularity Gate & Low-$P$ Regime Inversion:** Encodes $\Delta\phi = \phi^* - \phi$, molecular $\mathrm{H_2}$ gate $\frac{27}{4}(\phi^{*2}-\phi^{*3})$, and smooth pressure crossover interactions across $\sim 75\text{--}100\,$GPa.
5. **Variance-Stabilized Power-Scale Targets:** Combining Kelvin, $\sqrt{T_c}$, and $T_c^{1/4}$ targets alongside $\log_{10} T_c$ across CatBoost, LightGBM, XGBoost, HistGBDT, and ExtraTrees prevents left-censored ($\le 0.1\,$K) MSE distortion while improving both Kelvin $R^2$ and $\log_{10}$ $R^2$.

## Repository Files

| File | Role |
| :--- | :--- |
| `repro.toml` | `qei-repro/1` sandbox contract (`image = "cpu-tabular"`, `seeds = [0, 1]`, `outside_data = false`) |
| `requirements.lock` | Frozen package pins matching `cpu-tabular` |
| `features.py` | Pure-Python deterministic physics descriptor generator (35 board cols $\to$ 135 features) |
| `train.py` | `qei-repro/1` fold trainer (`QEI_TRAIN_CSV` $\to$ `QEI_MODEL_DIR/model.joblib`, supports `K` and `log10_K`) |
| `predict.py` | `qei-repro/1` fold predictor (`QEI_TEST_CSV` + `QEI_MODEL_DIR` $\to$ `QEI_PRED_CSV`) |
| `train_multimodal_open1.py` | Optional `tc-open-1` script adding 25 lab-derived PDOS/ELF features (`outside_data = true`, paths passed via CLI) |
| `model_card.json` | Full `qei-ml-submission/1` model cards for all challenge candidates |

## Reproducing a Fold Locally (`qei-repro/1` Contract)

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export QEI_FOLD_SEED=0 QEI_TARGET_UNIT=K
export QEI_TRAIN_CSV=/path/to/train.csv
export QEI_TEST_CSV=/path/to/test.csv
export QEI_MODEL_DIR=/tmp/model_dir
export QEI_PRED_CSV=/tmp/preds.csv

python3 -s train.py
python3 -s predict.py
```
