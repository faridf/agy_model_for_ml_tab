#!/usr/bin/env python3
"""
Code-only training/evaluation script for the tc-open-1 multimodal model
(HydridePhysics-LabPDOS-ELF-Sys, outside_data = true).

Adds 25 label-free single-structure static DFT descriptors extracted from the
lab's energy-resolved pdos.csv and pp8_elf.cube artifacts to the 135 pure-Python
physics descriptors from features.py, and evaluates strictly out-of-fold on the
board's frozen splits.json 'systems' split (2 repeats x 5 folds by chemical_system).

No data files are bundled in this repository; pass paths to your local board
entries.csv, features.csv, splits.json, and extracted lab feature CSV via CLI.
"""
import argparse
import io
import json
import pathlib
import re
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from features import build_physics_features

LAB_DERIVED_COLS = [
    "W_H_occ", "eps_H_occ", "delta_eps_H_minus_Md", "delta_eps_H_minus_M",
    "frac_M_d_ef", "frac_M_p_ef", "frac_M_s_ef",
    "N_tot_w025_pv", "N_H_w025_pv", "D_bar_w025_pv", "C_MH_w025_pv",
    "R_vHs_tot_w025", "R_vHs_H_w025", "pg_min", "pg_asym", "O_HM_EF1_pv", "O_HH_EF1_pv",
    "elf_h_asym_max", "elf_h_asym_mean", "elf_frac_weakcov", "elf_frac_gt08",
    "elf_h_shell_mean", "elf_mh_saddle_max",
]


def read_board_csv(path: pathlib.Path) -> pd.DataFrame:
    lines = [ln for ln in path.read_text().splitlines() if not ln.startswith("#")]
    return pd.read_csv(io.StringIO("\n".join(lines)))


def build_multimodal_matrix(board: pd.DataFrame, lab_table: pd.DataFrame) -> pd.DataFrame:
    x_phys = build_physics_features(board)
    x_phys.index = board["entry_id"].values
    m_idx = lab_table.set_index("material_id")[LAB_DERIVED_COLS]
    rows = []
    for _, row in board.iterrows():
        raw_ids = str(row.get("lab_material_ids", "")) if pd.notna(row.get("lab_material_ids")) else ""
        mids = [x.strip() for x in re.split(r"[,;\s]+", raw_ids) if x.strip() in m_idx.index]
        rows.append(m_idx.loc[mids].mean(axis=0).to_dict() if mids else {c: np.nan for c in LAB_DERIVED_COLS})
    lab_df = pd.DataFrame(rows, index=board["entry_id"].values)
    wh = lab_df["W_H_occ"].clip(lower=0.0)
    fmd = lab_df["frac_M_d_ef"].clip(0.0, 1.0)
    cmhw = lab_df["C_MH_w025_pv"].clip(lower=0.0)
    chhw = (lab_df["N_H_w025_pv"] ** 2 / lab_df["N_tot_w025_pv"].replace(0, np.nan)).clip(lower=0.0)
    lab_df["S_LP_exact"] = wh * np.cbrt((cmhw * (1.0 - fmd)).clip(lower=0.0)) * x_phys["host_mass_inv025"]
    lab_df["S_AllP_exact"] = wh * np.cbrt(((cmhw + chhw) * (1.0 - 0.5 * fmd)).clip(lower=0.0)) * np.cbrt(x_phys["mol_gate"].clip(lower=0.0))
    return pd.concat([x_phys, lab_df], axis=1)


def fit_predict_fold(x_tr: np.ndarray, y_log: np.ndarray, y_cens: np.ndarray, x_te: np.ndarray, seed: int) -> np.ndarray:
    y_k = np.where(y_cens == 1, 0.1, 10.0 ** y_log)
    y_sq = np.sqrt(np.clip(y_k, 0.0, None))
    y_p25 = np.clip(y_k, 0.0, None) ** 0.25

    cb_sq = np.log10(np.clip(np.clip(CatBoostRegressor(iterations=1000, learning_rate=0.03, depth=6, l2_leaf_reg=5.0, random_seed=seed, thread_count=4, verbose=0).fit(x_tr, y_sq).predict(x_te), 0, 100) ** 2, 0.1, 10000))
    cb_p25 = np.log10(np.clip(np.clip(CatBoostRegressor(iterations=1000, learning_rate=0.03, depth=6, l2_leaf_reg=5.0, random_seed=seed + 101, thread_count=4, verbose=0).fit(x_tr, y_p25).predict(x_te), 0, 10) ** 4, 0.1, 10000))
    cb_lg = np.clip(CatBoostRegressor(iterations=900, learning_rate=0.03, depth=6, l2_leaf_reg=6.0, random_seed=seed + 202, thread_count=4, verbose=0).fit(x_tr, y_log).predict(x_te), -3, 3)

    lgb_kw = dict(n_estimators=650, learning_rate=0.025, num_leaves=23, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=4.0, deterministic=True, force_col_wise=True, n_jobs=4, verbose=-1)
    lgb_sq = np.log10(np.clip(np.clip(lgb.LGBMRegressor(random_state=seed, **lgb_kw).fit(x_tr, y_sq).predict(x_te), 0, 100) ** 2, 0.1, 10000))
    lgb_p25 = np.log10(np.clip(np.clip(lgb.LGBMRegressor(random_state=seed + 101, **lgb_kw).fit(x_tr, y_p25).predict(x_te), 0, 10) ** 4, 0.1, 10000))
    lgb_lg = np.clip(lgb.LGBMRegressor(random_state=seed + 202, **lgb_kw).fit(x_tr, y_log).predict(x_te), -3, 3)

    xgb_kw = dict(n_estimators=650, learning_rate=0.025, max_depth=4, min_child_weight=12, subsample=0.8, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", n_jobs=4)
    xgb_sq = np.log10(np.clip(np.clip(xgb.XGBRegressor(random_state=seed, **xgb_kw).fit(x_tr, y_sq).predict(x_te), 0, 100) ** 2, 0.1, 10000))
    xgb_p25 = np.log10(np.clip(np.clip(xgb.XGBRegressor(random_state=seed + 101, **xgb_kw).fit(x_tr, y_p25).predict(x_te), 0, 10) ** 4, 0.1, 10000))

    et_p25 = np.log10(np.clip(np.clip(Pipeline([("imp", SimpleImputer(strategy="median")), ("et", ExtraTreesRegressor(n_estimators=300, max_depth=16, min_samples_leaf=4, max_features=0.5, random_state=seed, n_jobs=4))]).fit(x_tr, y_p25).predict(x_te), 0, 10) ** 4, 0.1, 10000))

    return 0.22 * cb_sq + 0.16 * cb_p25 + 0.08 * cb_lg + 0.15 * lgb_sq + 0.11 * lgb_p25 + 0.06 * lgb_lg + 0.08 * xgb_sq + 0.07 * xgb_p25 + 0.07 * et_p25


def main() -> None:
    ap = argparse.ArgumentParser(description="Out-of-fold tc-open-1 trainer with lab PDOS/ELF features.")
    ap.add_argument("--entries", required=True, type=pathlib.Path)
    ap.add_argument("--features", required=True, type=pathlib.Path)
    ap.add_argument("--splits", required=True, type=pathlib.Path)
    ap.add_argument("--inputs-json", required=True, type=pathlib.Path)
    ap.add_argument("--lab-features", required=True, type=pathlib.Path)
    ap.add_argument("--out-csv", required=True, type=pathlib.Path)
    args = ap.parse_args()

    e = read_board_csv(args.entries)
    f = read_board_csv(args.features)
    splits = json.loads(args.splits.read_text())
    ids = json.loads(args.inputs_json.read_text())["ids"]
    lab_table = pd.read_csv(args.lab_features)

    board = e.merge(f.drop(columns=["formula"]), on="entry_id", how="inner").set_index("entry_id").loc[ids].reset_index()
    board_idx = board.set_index("entry_id")
    x_mat = build_multimodal_matrix(board, lab_table)

    preds = {i: [] for i in ids}
    for rep_str in ("0", "1"):
        seed = int(rep_str)
        cs_to_fold = {cs: fk for fk, lst in splits["systems"]["repeats"][rep_str].items() for cs in lst}
        fold_map = {eid: cs_to_fold[board_idx.loc[eid, "chemical_system"]] for eid in ids}
        for fk in sorted(splits["systems"]["repeats"][rep_str].keys()):
            test_ids = [i for i in ids if fold_map[i] == fk]
            train_ids = [i for i in ids if fold_map[i] != fk]
            p = fit_predict_fold(
                x_mat.loc[train_ids].values.astype(np.float64),
                board_idx.loc[train_ids, "y_log10_tc"].values.astype(np.float64),
                board_idx.loc[train_ids, "tc_at_floor"].values.astype(int),
                x_mat.loc[test_ids].values.astype(np.float64),
                seed=seed,
            )
            for tid, val in zip(test_ids, p):
                preds[tid].append(float(val))

    out_df = pd.DataFrame({"entry_id": ids, "pred_log10_tc": [float(np.mean(preds[i])) for i in ids]})
    out_df.to_csv(args.out_csv, index=False)
    print(f"Wrote {len(out_df)} OOF predictions to {args.out_csv}")


if __name__ == "__main__":
    main()
