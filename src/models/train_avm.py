"""Train Hybrid Hanoi Apartment AVM (LightGBM + Quantile Intervals + Comps + SHAP).

Uses an out-of-time (temporal) split so evaluation mirrors real-world valuation:
training on historical listings and evaluating on the most recent 20% of listings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.config import DATA_PROCESSED_DIR, MODELS_DIR
from src.features.avm_features import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    CompsEngine,
    build_features,
    compute_recency_weights,
)


def compute_avm_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute industry-standard AVM metrics (MdAPE, MAPE, PPE5, PPE10, MAE, RMSE, R2)."""
    ape = np.abs(y_true - y_pred) / np.maximum(y_true, 1e-6) * 100.0
    return {
        "mdape_pct": round(float(np.median(ape)), 2),
        "mape_pct": round(float(np.mean(ape)), 2),
        "mae_tr_m2": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse_tr_m2": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "ppe5_pct": round(float(np.mean(ape <= 5.0) * 100.0), 2),
        "ppe10_pct": round(float(np.mean(ape <= 10.0) * 100.0), 2),
    }


def _make_lgb_point(seed: int = 42) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=550,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        subsample_freq=1,
        min_child_samples=15,
        reg_alpha=0.2,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def _make_lgb_quantile(alpha: float, seed: int = 42) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=25,
        colsample_bytree=0.85,
        subsample=0.85,
        subsample_freq=1,
        min_child_samples=20,
        reg_alpha=0.2,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def train_pipeline(
    data_csv: Path | None = None,
    models_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run full out-of-time evaluation and save production AVM bundle."""
    csv_path = data_csv or (DATA_PROCESSED_DIR / "hanoi_apartments_clean.csv")
    out_dir = models_dir or MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    df["posted_date"] = pd.to_datetime(df["posted_date"])
    df = df.sort_values("posted_date").reset_index(drop=True)

    # 1. Temporal train/test split (80% past -> 20% most recent)
    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    # Fit causal CompsEngine on train_df only for leak-free evaluation
    eval_comps = CompsEngine(k_neighbors=10, half_life_days=90.0).fit(train_df)
    X_train, cat_levels = build_features(train_df, eval_comps, causal_comps=True)
    X_test, _ = build_features(test_df, eval_comps, causal_comps=False, category_levels=cat_levels)

    y_train_log = np.log(train_df["price_per_m2"].values)
    y_test = test_df["price_per_m2"].values
    w_train = compute_recency_weights(train_df["posted_date"], half_life_days=180.0)

    # Baseline 1: Comps-only (naive comparable average)
    comps_baseline_metrics = compute_avm_metrics(y_test, X_test["comps_weighted_price_m2"].values)

    # Hybrid AVM Point Model (LightGBM on log(price_per_m2))
    eval_point = _make_lgb_point()
    eval_point.fit(
        X_train,
        y_train_log,
        sample_weight=w_train,
        categorical_feature=CATEGORICAL_COLS,
    )
    y_pred_test = np.exp(eval_point.predict(X_test))
    avm_metrics = compute_avm_metrics(y_test, y_pred_test)

    # Quantile Models (P10 & P90) for 80% confidence interval
    eval_q10 = _make_lgb_quantile(0.10)
    eval_q90 = _make_lgb_quantile(0.90)
    eval_q10.fit(X_train, y_train_log, sample_weight=w_train, categorical_feature=CATEGORICAL_COLS)
    eval_q90.fit(X_train, y_train_log, sample_weight=w_train, categorical_feature=CATEGORICAL_COLS)

    y_low_test = np.exp(eval_q10.predict(X_test))
    y_high_test = np.exp(eval_q90.predict(X_test))
    coverage = float(np.mean((y_test >= y_low_test) & (y_test <= y_high_test)) * 100.0)
    avm_metrics["interval_80_coverage_pct"] = round(coverage, 2)

    # 2. Refit production models on 100% of clean data for live valuation
    full_comps = CompsEngine(k_neighbors=10, half_life_days=90.0).fit(df)
    X_full, full_cat_levels = build_features(df, full_comps, causal_comps=True)
    y_full_log = np.log(df["price_per_m2"].values)
    w_full = compute_recency_weights(df["posted_date"], half_life_days=180.0)

    prod_point = _make_lgb_point()
    prod_point.fit(X_full, y_full_log, sample_weight=w_full, categorical_feature=CATEGORICAL_COLS)

    prod_q10 = _make_lgb_quantile(0.10)
    prod_q90 = _make_lgb_quantile(0.90)
    prod_q10.fit(X_full, y_full_log, sample_weight=w_full, categorical_feature=CATEGORICAL_COLS)
    prod_q90.fit(X_full, y_full_log, sample_weight=w_full, categorical_feature=CATEGORICAL_COLS)

    # Top feature importances (gain)
    importances = prod_point.booster_.feature_importance(importance_type="gain")
    feat_imp = sorted(
        [{"feature": f, "gain": round(float(g), 1)} for f, g in zip(FEATURE_COLS, importances)],
        key=lambda x: x["gain"],
        reverse=True,
    )

    metrics_payload: Dict[str, Any] = {
        "dataset": {
            "total_clean_listings": int(len(df)),
            "train_size": int(len(train_df)),
            "test_size": int(len(test_df)),
            "projects_count": int(df["project_name"].nunique()),
            "districts_count": int(df["district"].nunique()),
            "sources": df["source"].value_counts().to_dict(),
            "date_min": df["posted_date"].min().strftime("%Y-%m-%d"),
            "date_max": df["posted_date"].max().strftime("%Y-%m-%d"),
        },
        "hybrid_avm_metrics": avm_metrics,
        "comps_baseline_metrics": comps_baseline_metrics,
        "top_feature_importance": feat_imp[:12],
    }

    bundle = {
        "point_model": prod_point,
        "q10_model": prod_q10,
        "q90_model": prod_q90,
        "comps_engine": full_comps,
        "category_levels": full_cat_levels,
        "feature_cols": FEATURE_COLS,
        "metrics": metrics_payload,
    }

    bundle_path = out_dir / "avm_bundle.joblib"
    metrics_path = out_dir / "metrics.json"
    joblib.dump(bundle, bundle_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    return metrics_payload


if __name__ == "__main__":
    summary = train_pipeline()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
