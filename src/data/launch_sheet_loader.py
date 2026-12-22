"""Importer for real developer/sales launch price sheets (bảng hàng mở bán CĐT).

Allows users to ingest a CSV exported from a sales agency's launch price sheet
(containing unit codes, areas, launch prices, launch dates, and layout flags)
and automatically compute the Intra-Project Unit Quality Index:
    unit_quality_index = unit_launch_price_m2 / building_median_launch_price_m2
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


COLUMN_ALIASES = {
    "project_name": ["project_name", "du_an", "dự án"],
    "building": ["building", "toa", "tòa", "block"],
    "axis_code": ["axis_code", "ma_can", "mã căn", "truc_can", "trục căn"],
    "area_m2": ["area_m2", "dien_tich", "diện tích", "dt_thong_thuy"],
    "launch_date": ["launch_date", "ngay_mo_ban", "ngày mở bán"],
    "launch_price_m2": ["launch_price_m2", "gia_mo_ban_m2", "giá mở bán/m2", "don_gia_cdt"],
    "launch_total_billion": ["launch_total_billion", "gia_mo_ban_ty", "giá gốc (tỷ)"],
    "near_trash_room": ["near_trash_room", "gan_phong_rac", "gần phòng rác"],
    "near_elevator": ["near_elevator", "gan_thang_may", "gần thang máy"],
    "corridor_facing": ["corridor_facing", "hanh_lang_dam", "hành lang đâm"],
    "units_per_floor": ["units_per_floor", "so_can_san", "căn/sàn"],
}


def _resolve_col(df: pd.DataFrame, canonical: str) -> str | None:
    lower_map = {c.strip().lower(): c for c in df.columns}
    for alias in COLUMN_ALIASES[canonical]:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def load_launch_sheet_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a developer launch price sheet CSV and compute unit_quality_index per building."""
    raw = pd.read_csv(csv_path)
    out_rows: List[Dict[str, Any]] = []

    col_map = {k: _resolve_col(raw, k) for k in COLUMN_ALIASES}
    required = ("project_name", "building", "axis_code", "area_m2")
    missing = [k for k in required if col_map[k] is None]
    if missing:
        raise ValueError(f"Launch sheet CSV missing required columns: {missing}")

    for _, r in raw.iterrows():
        area = float(r[col_map["area_m2"]])
        lp_m2 = None
        if col_map["launch_price_m2"] and pd.notna(r[col_map["launch_price_m2"]]):
            lp_m2 = float(r[col_map["launch_price_m2"]])
        elif col_map["launch_total_billion"] and pd.notna(r[col_map["launch_total_billion"]]) and area > 0:
            lp_m2 = round(float(r[col_map["launch_total_billion"]]) * 1000.0 / area, 2)

        if lp_m2 is None or lp_m2 <= 5.0:
            continue

        raw_axis = str(r[col_map["axis_code"]]).strip()
        axis_code = raw_axis.zfill(2) if raw_axis.isdigit() else raw_axis.upper()

        out_rows.append({
            "project_name": str(r[col_map["project_name"]]).strip(),
            "building": str(r[col_map["building"]]).strip(),
            "axis_code": axis_code,
            "area_m2": round(area, 1),
            "launch_date": str(r[col_map["launch_date"]]).strip() if col_map["launch_date"] and pd.notna(r[col_map["launch_date"]]) else "2020-01",
            "launch_price_m2": round(lp_m2, 2),
            "near_trash_room": int(r[col_map["near_trash_room"]]) if col_map["near_trash_room"] and pd.notna(r[col_map["near_trash_room"]]) else 0,
            "near_elevator": int(r[col_map["near_elevator"]]) if col_map["near_elevator"] and pd.notna(r[col_map["near_elevator"]]) else 0,
            "corridor_facing": int(r[col_map["corridor_facing"]]) if col_map["corridor_facing"] and pd.notna(r[col_map["corridor_facing"]]) else 0,
            "units_per_floor": int(r[col_map["units_per_floor"]]) if col_map["units_per_floor"] and pd.notna(r[col_map["units_per_floor"]]) else 18,
        })

    df = pd.DataFrame(out_rows)
    if df.empty:
        return df

    med = df.groupby(["project_name", "building"])["launch_price_m2"].transform("median")
    df["unit_quality_index"] = (df["launch_price_m2"] / med).round(4)
    return df
