"""Loader and normalizer for Batdongsan.com.vn apartment listing exports (CSV/JSON)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import PROJECT_BY_NAME
from src.data.facebook_parser import (
    _normalize_text,
    extract_direction,
    extract_furniture,
    extract_legal_status,
    extract_project,
    extract_view_type,
)


def _parse_bds_area(val: Any) -> Optional[float]:
    if pd.isna(val):
        return None
    if isinstance(val, (int, float)):
        return float(val) if 20.0 <= float(val) <= 350.0 else None
    m = re.search(r"(\d{2,3}(?:[.,]\d{1,2})?)", str(val))
    if not m:
        return None
    area = float(m.group(1).replace(",", "."))
    return round(area, 1) if 20.0 <= area <= 350.0 else None


def _parse_bds_price(price_val: Any, area_m2: Optional[float]) -> Dict[str, Optional[float]]:
    if pd.isna(price_val):
        return {"total_price_billion": None, "price_per_m2": None}
    s = _normalize_text(str(price_val))
    if "thoa thuan" in s or "lien he" in s or not s:
        return {"total_price_billion": None, "price_per_m2": None}

    # "75 triệu/m2"
    m_pm2 = re.search(r"(\d{2,3}(?:[.,]\d{1,2})?)\s*(?:tr|trieu)\s*/\s*m", s)
    if m_pm2:
        pm2 = float(m_pm2.group(1).replace(",", "."))
        tot = round(pm2 * area_m2 / 1000.0, 3) if area_m2 else None
        return {"total_price_billion": tot, "price_per_m2": round(pm2, 2)}

    # "4.85 tỷ"
    m_ty = re.search(r"(\d{1,2}(?:[.,]\d{1,3})?)\s*(?:ty|ti)", s)
    if m_ty:
        tot = float(m_ty.group(1).replace(",", "."))
        pm2 = round((tot * 1000.0) / area_m2, 2) if area_m2 else None
        return {"total_price_billion": round(tot, 3), "price_per_m2": pm2}

    # Numeric fallback (assume billion VND if <= 60)
    try:
        num = float(s.replace(",", "."))
        if 0.8 <= num <= 60.0 and area_m2:
            return {"total_price_billion": round(num, 3), "price_per_m2": round((num * 1000.0) / area_m2, 2)}
    except ValueError:
        pass

    return {"total_price_billion": None, "price_per_m2": None}


def load_bds_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load and normalize a Batdongsan.com.vn CSV export into canonical AVM schema.

    Supports both Vietnamese column names (tiêu đề, dự án, diện tích, giá...)
    and English column names (title, project_name, area_m2, price_text...).
    """
    df_raw = pd.read_csv(csv_path)
    records: List[Dict[str, Any]] = []

    for idx, row in df_raw.iterrows():
        title = str(row.get("title") or row.get("tieu_de") or "")
        desc = str(row.get("description") or row.get("mo_ta") or "")
        proj_raw = str(row.get("project_name") or row.get("du_an") or "")
        combined_norm = _normalize_text(f"{proj_raw} {title} {desc}")

        project_name = proj_raw if proj_raw in PROJECT_BY_NAME else extract_project(combined_norm)
        if not project_name or project_name not in PROJECT_BY_NAME:
            continue
        proj_info = PROJECT_BY_NAME[project_name]

        area_m2 = _parse_bds_area(row.get("area_m2") or row.get("dien_tich"))
        if area_m2 is None:
            continue

        price_info = _parse_bds_price(row.get("price_text") or row.get("gia"), area_m2)
        if price_info["price_per_m2"] is None:
            continue

        bedrooms_val = row.get("bedrooms") or row.get("so_phong_ngu")
        bedrooms = int(bedrooms_val) if pd.notna(bedrooms_val) else (1 if area_m2 < 52 else 2 if area_m2 < 85 else 3)

        bathrooms_val = row.get("bathrooms") or row.get("so_toilet")
        bathrooms = int(bathrooms_val) if pd.notna(bathrooms_val) else (1 if bedrooms == 1 else 2)

        floor_val = row.get("floor") or row.get("tang")
        floor = int(floor_val) if pd.notna(floor_val) else int(proj_info.max_floors * 0.5)

        direction_raw = str(row.get("balcony_direction") or row.get("huong_ban_cong") or "")
        direction = direction_raw if direction_raw in {
            "Đông Nam", "Nam", "Đông", "Đông Bắc", "Bắc", "Tây Nam", "Tây Bắc", "Tây"
        } else extract_direction(combined_norm)

        furniture_raw = str(row.get("furniture") or row.get("noi_that") or "")
        furniture = furniture_raw if furniture_raw in {
            "Nguyên bản CĐT", "Cơ bản", "Đầy đủ nội thất", "Nội thất cao cấp"
        } else extract_furniture(combined_norm)

        legal_raw = str(row.get("legal_status") or row.get("phap_ly") or "")
        legal_status = legal_raw if legal_raw in {
            "Sổ đỏ / Sổ hồng lâu dài", "Hợp đồng mua bán (chờ sổ)", "Sở hữu 50 năm"
        } else extract_legal_status(combined_norm)

        view_raw = str(row.get("view_type") or row.get("view") or "")
        view_type = view_raw if view_raw in {
            "View nội khu / công viên", "View hồ / sông", "View thành phố thoáng", "View đường lớn / chắn view"
        } else extract_view_type(combined_norm)

        is_corner_val = row.get("is_corner")
        is_corner = int(is_corner_val) if pd.notna(is_corner_val) else (1 if "can goc" in combined_norm else 0)

        building = str(row.get("building") or row.get("toa") or proj_info.buildings[0])
        axis_raw = row.get("axis_code") or row.get("ma_can")
        axis_code = str(axis_raw).strip() if pd.notna(axis_raw) and str(axis_raw).strip() else None

        from src.data.unit_inventory import get_building_meta, get_unit_axis_spec

        b_meta = get_building_meta(project_name, building)
        axis_spec = get_unit_axis_spec(project_name, building, axis_code) if axis_code else None

        near_trash = int(row["near_trash_room"]) if "near_trash_room" in row and pd.notna(row["near_trash_room"]) else (
            axis_spec["near_trash_room"] if axis_spec else (1 if "phong rac" in combined_norm else 0)
        )
        near_elev = int(row["near_elevator"]) if "near_elevator" in row and pd.notna(row["near_elevator"]) else (
            axis_spec["near_elevator"] if axis_spec else (1 if "thang may" in combined_norm else 0)
        )
        corr_face = int(row["corridor_facing"]) if "corridor_facing" in row and pd.notna(row["corridor_facing"]) else (
            axis_spec["corridor_facing"] if axis_spec else (1 if "hanh lang dam" in combined_norm else 0)
        )
        is_irreg = int(row["is_irregular_layout"]) if "is_irregular_layout" in row and pd.notna(row["is_irregular_layout"]) else (
            axis_spec["is_irregular_layout"] if axis_spec else 0
        )
        obstr_view = int(row["obstructed_inner_view"]) if "obstructed_inner_view" in row and pd.notna(row["obstructed_inner_view"]) else (
            axis_spec["obstructed_inner_view"] if axis_spec else 0
        )
        facing_constr = int(row["facing_active_construction"]) if "facing_active_construction" in row and pd.notna(row["facing_active_construction"]) else (
            axis_spec["facing_active_construction"] if axis_spec else 0
        )
        fut_block_p = float(row["future_blocking_prob"]) if "future_blocking_prob" in row and pd.notna(row["future_blocking_prob"]) else (
            float(axis_spec["future_blocking_prob"]) if axis_spec else 0.0
        )
        opp_max_fl = int(row["expected_opposite_max_floors"]) if "expected_opposite_max_floors" in row and pd.notna(row["expected_opposite_max_floors"]) else (
            int(axis_spec["expected_opposite_max_floors"]) if axis_spec else 0
        )
        opp_dist_m = float(row["opposite_building_distance_m"]) if "opposite_building_distance_m" in row and pd.notna(row["opposite_building_distance_m"]) else (
            float(axis_spec["opposite_building_distance_m"]) if axis_spec else 80.0
        )

        units_per_floor = int(row["units_per_floor"]) if "units_per_floor" in row and pd.notna(row["units_per_floor"]) else b_meta["units_per_floor"]
        elevators_count = int(row["elevators_count"]) if "elevators_count" in row and pd.notna(row["elevators_count"]) else b_meta["elevators_count"]
        passenger_elevators = int(row["passenger_elevators"]) if "passenger_elevators" in row and pd.notna(row["passenger_elevators"]) else b_meta["passenger_elevators"]
        total_units = int(row["total_units"]) if "total_units" in row and pd.notna(row["total_units"]) else b_meta["total_units"]
        basement_levels = int(row["basement_levels"]) if "basement_levels" in row and pd.notna(row["basement_levels"]) else b_meta["basement_levels"]
        walk_parking_m = float(row["walk_distance_to_parking_garage_m"]) if "walk_distance_to_parking_garage_m" in row and pd.notna(row["walk_distance_to_parking_garage_m"]) else b_meta["walk_distance_to_parking_garage_m"]
        mgmt_fee = float(row["management_fee_vnd_m2"]) if "management_fee_vnd_m2" in row and pd.notna(row["management_fee_vnd_m2"]) else b_meta["management_fee_vnd_m2"]
        lake_ratio = float(row["park_lake_phase_completed_ratio"]) if "park_lake_phase_completed_ratio" in row and pd.notna(row["park_lake_phase_completed_ratio"]) else b_meta["park_lake_phase_completed_ratio"]

        payment_raw = str(row.get("payment_plan") or "").strip()
        if payment_raw in {"Tiêu chuẩn", "Thanh toán sớm (TTS)", "Vay HTLS 0%"}:
            payment_plan = payment_raw
            htls_months = int(row["htls_months_remaining"]) if "htls_months_remaining" in row and pd.notna(row["htls_months_remaining"]) else (6 if payment_plan == "Vay HTLS 0%" else 0)
        else:
            from src.data.facebook_parser import extract_payment_plan
            payment_plan, htls_months = extract_payment_plan(combined_norm)

        launch_date = str(row["launch_date"]) if "launch_date" in row and pd.notna(row["launch_date"]) else b_meta["launch_date"]
        launch_price_m2 = float(row["launch_price_m2"]) if "launch_price_m2" in row and pd.notna(row["launch_price_m2"]) else (
            axis_spec["launch_price_m2"] if axis_spec else b_meta["launch_price_avg_m2"]
        )
        uqi = float(row["unit_quality_index"]) if "unit_quality_index" in row and pd.notna(row["unit_quality_index"]) else (
            axis_spec["unit_quality_index"] if axis_spec else round(launch_price_m2 / max(b_meta["launch_price_avg_m2"], 1.0), 4)
        )

        records.append({
            "listing_id": str(row.get("listing_id") or f"bds_{idx}"),
            "source": "batdongsan",
            "posted_date": str(row.get("posted_date") or row.get("ngay_dang") or "2026-12-01"),
            "project_name": project_name,
            "district": proj_info.district,
            "ward": proj_info.ward,
            "building": building,
            "axis_code": axis_code or "",
            "area_m2": area_m2,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "floor": floor,
            "balcony_direction": direction,
            "furniture": furniture,
            "legal_status": legal_status,
            "view_type": view_type,
            "payment_plan": payment_plan,
            "htls_months_remaining": htls_months,
            "is_corner": is_corner,
            "units_per_floor": units_per_floor,
            "elevators_count": elevators_count,
            "passenger_elevators": passenger_elevators,
            "total_units": total_units,
            "basement_levels": basement_levels,
            "walk_distance_to_parking_garage_m": walk_parking_m,
            "management_fee_vnd_m2": mgmt_fee,
            "park_lake_phase_completed_ratio": lake_ratio,
            "near_trash_room": near_trash,
            "near_elevator": near_elev,
            "corridor_facing": corr_face,
            "is_irregular_layout": is_irreg,
            "obstructed_inner_view": obstr_view,
            "facing_active_construction": facing_constr,
            "future_blocking_prob": fut_block_p,
            "expected_opposite_max_floors": opp_max_fl,
            "opposite_building_distance_m": opp_dist_m,
            "launch_date": launch_date,
            "launch_price_m2": launch_price_m2,
            "unit_quality_index": uqi,
            "total_price_billion": price_info["total_price_billion"],
            "price_per_m2": price_info["price_per_m2"],
        })

    return pd.DataFrame(records)


def load_facebook_jsonl(jsonl_path: str | Path) -> pd.DataFrame:
    """Load raw Facebook JSONL posts and parse them using the Vietnamese NLP parser."""
    from src.data.facebook_parser import parse_facebook_post
    from src.data.unit_inventory import get_building_meta, get_unit_axis_spec

    records: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            parsed = parse_facebook_post(
                raw_text=item.get("text", ""),
                posted_date=item.get("posted_date"),
                post_id=item.get("post_id"),
            )
            if parsed["project_name"] and parsed["area_m2"] and parsed["price_per_m2"]:
                b_meta = get_building_meta(parsed["project_name"], parsed["building"])
                axis_spec = (
                    get_unit_axis_spec(parsed["project_name"], parsed["building"], parsed["axis_code"])
                    if parsed.get("axis_code")
                    else None
                )
                parsed["axis_code"] = parsed.get("axis_code") or ""
                parsed["units_per_floor"] = b_meta["units_per_floor"]
                parsed["elevators_count"] = b_meta["elevators_count"]
                parsed["passenger_elevators"] = b_meta["passenger_elevators"]
                parsed["total_units"] = b_meta["total_units"]
                parsed["basement_levels"] = b_meta["basement_levels"]
                parsed["walk_distance_to_parking_garage_m"] = b_meta["walk_distance_to_parking_garage_m"]
                parsed["management_fee_vnd_m2"] = b_meta["management_fee_vnd_m2"]
                parsed["park_lake_phase_completed_ratio"] = b_meta["park_lake_phase_completed_ratio"]
                if axis_spec:
                    parsed["near_trash_room"] = max(parsed["near_trash_room"], axis_spec["near_trash_room"])
                    parsed["near_elevator"] = max(parsed["near_elevator"], axis_spec["near_elevator"])
                    parsed["corridor_facing"] = max(parsed["corridor_facing"], axis_spec["corridor_facing"])
                    parsed["is_irregular_layout"] = axis_spec["is_irregular_layout"]
                    parsed["obstructed_inner_view"] = axis_spec["obstructed_inner_view"]
                    parsed["facing_active_construction"] = axis_spec["facing_active_construction"]
                    parsed["future_blocking_prob"] = axis_spec["future_blocking_prob"]
                    parsed["expected_opposite_max_floors"] = axis_spec["expected_opposite_max_floors"]
                    parsed["opposite_building_distance_m"] = axis_spec["opposite_building_distance_m"]
                    parsed["launch_price_m2"] = axis_spec["launch_price_m2"]
                    parsed["unit_quality_index"] = axis_spec["unit_quality_index"]
                else:
                    # Infer reasonable launch_price_m2 when axis not explicitly mentioned
                    est_uqi = 1.0 + (0.04 if parsed["is_corner"] else 0.0) - (0.05 if parsed["near_trash_room"] else 0.0) - (0.02 if parsed["near_elevator"] else 0.0)
                    parsed["is_irregular_layout"] = 0
                    parsed["obstructed_inner_view"] = 0
                    parsed["facing_active_construction"] = 0
                    parsed["future_blocking_prob"] = 0.0
                    parsed["expected_opposite_max_floors"] = 0
                    parsed["opposite_building_distance_m"] = 80.0
                    parsed["launch_price_m2"] = round(b_meta["launch_price_avg_m2"] * est_uqi, 1)
                    parsed["unit_quality_index"] = round(est_uqi, 4)
                parsed["launch_date"] = b_meta["launch_date"]
                parsed.pop("raw_text", None)
                parsed.pop("parse_confidence", None)
                parsed.pop("discount_million_vnd", None)
                records.append(parsed)

    return pd.DataFrame(records)
