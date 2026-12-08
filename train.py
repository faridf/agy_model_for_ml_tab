#!/usr/bin/env python3
"""
qei-repro/1 training script for HydridePhysics-Antigravity.

Follows the exact qei-repro/1 contract:
- Reads QEI_TRAIN_CSV in exact row order (never re-sorts).
- Uses exclusively the 35 sandbox input_columns + pure-Python physics features
  from features.py (outside_data = false, zero external data).
- Seeds every random source deterministically from QEI_FOLD_SEED.
- Supports both QEI_TARGET_UNIT == "K" (tc-k-random-1) and "log10_K" (tc-open-1).
- Saves trained models under QEI_MODEL_DIR.
"""
import os
import pathlib
import random
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from features import build_physics_features


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def main() -> None:
    train_csv = pathlib.Path(os.environ["QEI_TRAIN_CSV"])
    model_dir = pathlib.Path(os.environ["QEI_MODEL_DIR"])
    unit = os.environ.get("QEI_TARGET_UNIT", "K").strip()
    seed = int(os.environ.get("QEI_FOLD_SEED", "0"))

    model_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(seed)

    # Read QEI_TRAIN_CSV strictly in canonical order without re-sorting
    df = pd.read_csv(train_csv)
    X_df = build_physics_features(df)
    feature_names = list(X_df.columns)
    X = X_df.values.astype(np.float64)
    y = df["y"].values.astype(np.float64)
    y_cens = df["y_censored"].values.astype(int) if "y_censored" in df.columns else np.zeros(len(df), dtype=int)

    if unit == "K":
        y_k = np.clip(y, 0.0, 10000.0)
        y_sqrt = np.sqrt(np.clip(y_k, 0.0, None))
        y_log = np.log10(np.clip(y_k, 0.1, None))

        # CatBoost (K + sqrt-K): strongest single-family learners in Kelvin
        cb_k = CatBoostRegressor(
            iterations=1000, learning_rate=0.032, depth=6, l2_leaf_reg=4.0,
            random_seed=seed, thread_count=4, verbose=0,
        ).fit(X, y_k)
        cb_sq = CatBoostRegressor(
            iterations=1000, learning_rate=0.032, depth=6, l2_leaf_reg=4.0,
            random_seed=seed + 101, thread_count=4, verbose=0,
        ).fit(X, y_sqrt)

        # LightGBM (K + sqrt-K + log10-K, deterministic)
        lgb_kw = dict(
            n_estimators=700, learning_rate=0.028, num_leaves=31, min_child_samples=12,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.68, reg_alpha=0.5, reg_lambda=2.5,
            deterministic=True, force_col_wise=True, n_jobs=4, verbose=-1,
        )
        lgb_k = lgb.LGBMRegressor(random_state=seed, **lgb_kw).fit(X, y_k)
        lgb_sq = lgb.LGBMRegressor(random_state=seed + 101, **lgb_kw).fit(X, y_sqrt)
        lgb_lg = lgb.LGBMRegressor(random_state=seed + 202, **lgb_kw).fit(X, y_log)

        # XGBoost (K + sqrt-K, deterministic hist)
        xgb_kw = dict(
            n_estimators=700, learning_rate=0.028, max_depth=5, min_child_weight=8,
            subsample=0.8, colsample_bytree=0.68, reg_alpha=0.5, reg_lambda=2.5,
            tree_method="hist", n_jobs=4,
        )
        xgb_k = xgb.XGBRegressor(random_state=seed, **xgb_kw).fit(X, y_k)
        xgb_sq = xgb.XGBRegressor(random_state=seed + 101, **xgb_kw).fit(X, y_sqrt)

        # HistGradientBoosting (sqrt-K) for additional tree-algorithm diversity
        hgb_sq = HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.032, max_leaf_nodes=31, min_samples_leaf=12,
            l2_regularization=2.5, random_state=seed,
        ).fit(X, y_sqrt)

        artifact = {
            "unit": unit,
            "feature_names": feature_names,
            "models": {
                "cb_k": cb_k, "cb_sq": cb_sq,
                "lgb_k": lgb_k, "lgb_sq": lgb_sq, "lgb_lg": lgb_lg,
                "xgb_k": xgb_k, "xgb_sq": xgb_sq,
                "hgb_sq": hgb_sq,
            },
            # Fixed physics-balanced dual-scale weights (K + sqrt-K + small log10 anchor)
            "weights": {
                "cb_k": 0.25, "cb_sq": 0.25,
                "lgb_k": 0.10, "lgb_sq": 0.14, "lgb_lg": 0.04,
                "xgb_k": 0.09, "xgb_sq": 0.08,
                "hgb_sq": 0.05,
            },
        }
    elif unit == "log10_K":
        # Variance-stabilized sqrt(Tc) training avoids MSE distortion from -1.0 floor points
        # while blending with direct log10 models for balanced calibration across all decades
        y_log = np.clip(y, -3.0, 3.0)
        y_k = np.where(y_cens == 1, 0.1, 10.0 ** y_log)
        y_sqrt = np.sqrt(np.clip(y_k, 0.0, None))
        y_p025 = np.clip(y_k, 0.0, None) ** 0.25

        cb_sq = CatBoostRegressor(
            iterations=1000, learning_rate=0.03, depth=6, l2_leaf_reg=5.0,
            random_seed=seed, thread_count=4, verbose=0,
        ).fit(X, y_sqrt)
        cb_p25 = CatBoostRegressor(
            iterations=1000, learning_rate=0.03, depth=6, l2_leaf_reg=5.0,
            random_seed=seed + 101, thread_count=4, verbose=0,
        ).fit(X, y_p025)
        cb_lg = CatBoostRegressor(
            iterations=900, learning_rate=0.03, depth=6, l2_leaf_reg=6.0,
            random_seed=seed + 202, thread_count=4, verbose=0,
        ).fit(X, y_log)

        lgb_kw = dict(
            n_estimators=650, learning_rate=0.025, num_leaves=23, min_child_samples=15,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=4.0,
            deterministic=True, force_col_wise=True, n_jobs=4, verbose=-1,
        )
        lgb_sq = lgb.LGBMRegressor(random_state=seed, **lgb_kw).fit(X, y_sqrt)
        lgb_p25 = lgb.LGBMRegressor(random_state=seed + 101, **lgb_kw).fit(X, y_p025)
        lgb_lg = lgb.LGBMRegressor(random_state=seed + 202, **lgb_kw).fit(X, y_log)

        xgb_kw = dict(
            n_estimators=650, learning_rate=0.025, max_depth=4, min_child_weight=12,
            subsample=0.8, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", n_jobs=4,
        )
        xgb_sq = xgb.XGBRegressor(random_state=seed, **xgb_kw).fit(X, y_sqrt)
        xgb_p25 = xgb.XGBRegressor(random_state=seed + 101, **xgb_kw).fit(X, y_p025)

        et_p25 = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("et", ExtraTreesRegressor(n_estimators=300, max_depth=16, min_samples_leaf=4,
                                       max_features=0.5, random_state=seed, n_jobs=4)),
        ]).fit(X, y_p025)

        artifact = {
            "unit": unit,
            "feature_names": feature_names,
            "models": {
                "cb_sq": cb_sq, "cb_p25": cb_p25, "cb_lg": cb_lg,
                "lgb_sq": lgb_sq, "lgb_p25": lgb_p25, "lgb_lg": lgb_lg,
                "xgb_sq": xgb_sq, "xgb_p25": xgb_p25, "et_p25": et_p25,
            },
            "weights": {
                "cb_sq": 0.22, "cb_p25": 0.16, "cb_lg": 0.08,
                "lgb_sq": 0.15, "lgb_p25": 0.11, "lgb_lg": 0.06,
                "xgb_sq": 0.08, "xgb_p25": 0.07, "et_p25": 0.07,
            },
        }
    else:
        raise ValueError(f"Unsupported QEI_TARGET_UNIT: {unit}")

    joblib.dump(artifact, model_dir / "model.joblib", compress=3)


if __name__ == "__main__":
    main()
