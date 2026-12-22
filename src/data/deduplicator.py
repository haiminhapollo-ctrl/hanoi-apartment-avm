"""Cross-source deduplication and outlier filtering for Hanoi apartment listings."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def clean_and_deduplicate(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean missing values, remove cross-source duplicates, and filter price outliers.

    Real estate listings from Batdongsan.com.vn and Facebook often suffer from:
      1. Brokers reposting the exact same apartment across both platforms.
      2. Fake/clickbait prices (e.g. 15 tr/m2 or 500 tr/m2) or unit typos.
      3. Out-of-range areas or missing core attributes.
    """
    stats: Dict[str, int] = {"raw_rows": len(df)}

    out = df.copy()
    out["posted_date"] = pd.to_datetime(out["posted_date"], errors="coerce")
    out = out.dropna(subset=["project_name", "area_m2", "price_per_m2", "posted_date"])
    out = out[(out["area_m2"] >= 24.0) & (out["area_m2"] <= 280.0)]
    out = out[(out["price_per_m2"] >= 25.0) & (out["price_per_m2"] <= 260.0)]
    stats["after_basic_validation"] = len(out)

    # Sort so Batdongsan (more structured) and newer posts win during deduplication
    source_rank = {"batdongsan": 0, "facebook": 1}
    out["_src_rank"] = out["source"].map(source_rank).fillna(2)
    out = out.sort_values(["posted_date", "_src_rank"], ascending=[False, True])

    # Cross-source fuzzy fingerprint:
    # same project + building + rounded area (1m2) + bedrooms + floor + price within ~2 tr/m2
    # posted within the same 21-day window
    out["_area_key"] = out["area_m2"].round(0).astype(int)
    out["_price_key"] = (out["price_per_m2"] / 2.0).round(0).astype(int)
    out["_time_bucket"] = (out["posted_date"].astype("int64") // (10**9 * 86400 * 21))

    dedup_cols = ["project_name", "building", "_area_key", "bedrooms", "floor", "_price_key", "_time_bucket"]
    out = out.drop_duplicates(subset=dedup_cols, keep="first")
    stats["after_deduplication"] = len(out)

    # Project-level robust outlier filtering (Modified Z-score using MAD)
    grp_size = out.groupby("project_name")["price_per_m2"].transform("size")
    grp_med = out.groupby("project_name")["price_per_m2"].transform("median")
    abs_dev = (out["price_per_m2"] - grp_med).abs()
    grp_mad = abs_dev.groupby(out["project_name"]).transform("median")
    mod_z = np.where(grp_mad > 1e-6, 0.6745 * abs_dev / grp_mad, 0.0)
    keep_mask = (grp_size < 8) | (mod_z <= 3.2)

    out = out.loc[keep_mask].drop(columns=["_src_rank", "_area_key", "_price_key", "_time_bucket"])
    out = out.sort_values("posted_date").reset_index(drop=True)
    stats["after_outlier_filter"] = len(out)
    stats["removed_duplicates"] = stats["after_basic_validation"] - stats["after_deduplication"]
    stats["removed_outliers"] = stats["after_deduplication"] - stats["after_outlier_filter"]

    return out, stats
