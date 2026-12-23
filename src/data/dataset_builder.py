"""Generate realistic Batdongsan.com.vn + Facebook Hanoi apartment raw data and run ETL.

This module provides:
  1. A realistic market-calibrated generator for 38 real Hanoi apartment projects
     over an 18-month window (Jul 2025 – Dec 2026), outputting raw files in exact
     Batdongsan.com.vn CSV format and unstructured Facebook JSONL post format.
  2. An end-to-end ETL runner (`run_etl`) that loads any BDS CSV and/or Facebook
     JSONL, parses unstructured posts, deduplicates cross-source listings, filters
     outliers, and saves `data/processed/hanoi_apartments_clean.csv`.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DATA_VERIFIED_DIR,
    DIRECTIONS,
    FURNITURE_LEVELS,
    HANOI_PROJECTS,
    LEGAL_STATUSES,
    PAYMENT_PLANS,
    VIEW_TYPES,
    ProjectInfo,
)
from src.data.bds_loader import load_bds_csv, load_facebook_jsonl
from src.data.deduplicator import clean_and_deduplicate

# Market adjustment multipliers (calibrated to Hanoi apartment valuation drivers)
DIRECTION_MULT = {
    "Đông Nam": 1.035,
    "Nam": 1.022,
    "Đông": 1.012,
    "Đông Bắc": 1.000,
    "Bắc": 0.992,
    "Tây Nam": 0.978,
    "Tây Bắc": 0.972,
    "Tây": 0.962,
}

FURNITURE_MULT = {
    "Nguyên bản CĐT": 0.945,
    "Cơ bản": 0.978,
    "Đầy đủ nội thất": 1.015,
    "Nội thất cao cấp": 1.060,
}

LEGAL_MULT = {
    "Sổ đỏ / Sổ hồng lâu dài": 1.015,
    "Hợp đồng mua bán (chờ sổ)": 0.965,
    "Sở hữu 50 năm": 0.840,
}

VIEW_MULT = {
    "View hồ / sông": 1.055,
    "View nội khu / công viên": 1.022,
    "View thành phố thoáng": 1.000,
    "View đường lớn / chắn view": 0.955,
}

PAYMENT_PLAN_MULT = {
    "Thanh toán sớm (TTS)": 0.960,
    "Tiêu chuẩn": 1.000,
    "Vay HTLS 0%": 1.055,
}


def _floor_multiplier(floor: int, max_floors: int) -> float:
    ratio = floor / max(max_floors, 1)
    if floor <= 3:
        return 0.945
    if floor == 4 or floor == 13:  # Cultural floor discount in Vietnam
        return 0.975
    if 0.30 <= ratio <= 0.72:
        return 1.025  # Sweet-spot mid-high floors
    if ratio > 0.90:
        return 0.985  # Top floor heat/elevator wait
    return 1.000


def _sample_unit(
    rng: np.random.Generator,
    proj: ProjectInfo,
    end_date: date,
    months_back: int = 18,
) -> Dict[str, Any]:
    from src.data.unit_inventory import get_building_meta, get_building_spec

    days_ago = int(rng.integers(0, months_back * 30))
    posted = end_date - timedelta(days=days_ago)

    building = str(rng.choice(proj.buildings))
    b_spec = get_building_spec(proj.name, building)
    b_meta = get_building_meta(proj.name, building)

    if b_spec is not None and len(b_spec.axes) > 0:
        axis = b_spec.axes[int(rng.integers(0, len(b_spec.axes)))]
        axis_code = axis.axis_code
        area_m2 = axis.area_m2
        bedrooms = axis.bedrooms
        bathrooms = axis.bathrooms
        direction = axis.balcony_direction
        view = axis.view_type
        is_corner = axis.is_corner
        near_trash_room = axis.near_trash_room
        near_elevator = axis.near_elevator
        corridor_facing = axis.corridor_facing
        is_irregular_layout = axis.is_irregular_layout
        obstructed_inner_view = axis.obstructed_inner_view
        facing_active_construction = axis.facing_active_construction
        future_blocking_prob = axis.future_blocking_prob
        expected_opposite_max_floors = axis.expected_opposite_max_floors
        opposite_building_distance_m = axis.opposite_building_distance_m
        launch_price_m2 = axis.launch_price_m2
        med_lp = float(np.median([a.launch_price_m2 for a in b_spec.axes]))
        unit_quality_index = round(launch_price_m2 / max(med_lp, 1.0), 4)
        units_per_floor = b_spec.units_per_floor
        elevators_count = b_spec.elevators_count
        launch_date = b_spec.launch_date
        max_floors = b_spec.max_floors
    else:
        br_probs = [0.14, 0.52, 0.28, 0.06]
        bedrooms = int(rng.choice([1, 2, 3, 4], p=br_probs))
        area_ranges = {1: (32.0, 52.0), 2: (56.0, 86.0), 3: (88.0, 132.0), 4: (132.0, 185.0)}
        lo, hi = area_ranges[bedrooms]
        area_m2 = round(float(rng.uniform(lo, hi)), 1)
        bathrooms = 1 if bedrooms == 1 else (2 if bedrooms <= 3 else int(rng.choice([2, 3])))
        direction = str(rng.choice(DIRECTIONS, p=[0.24, 0.14, 0.12, 0.11, 0.09, 0.10, 0.10, 0.10]))
        view = str(rng.choice(VIEW_TYPES, p=[0.35, 0.18, 0.32, 0.15]))
        is_corner = int(rng.random() < (0.35 if bedrooms >= 3 else 0.18))
        near_trash_room = int(rng.random() < 0.10)
        near_elevator = int(rng.random() < 0.14)
        corridor_facing = int(rng.random() < 0.08)
        is_irregular_layout = int(rng.random() < 0.08)
        obstructed_inner_view = int(rng.random() < 0.07)
        facing_active_construction = 0
        future_blocking_prob = round(float(rng.choice([0.05, 0.15, 0.30], p=[0.5, 0.35, 0.15])), 2)
        expected_opposite_max_floors = int(rng.choice([0, 22, 28], p=[0.5, 0.3, 0.2]))
        opposite_building_distance_m = 80.0
        axis_code = f"{int(rng.integers(1, b_meta['units_per_floor'] + 1)):02d}"
        units_per_floor = b_meta["units_per_floor"]
        elevators_count = b_meta["elevators_count"]
        launch_date = b_meta["launch_date"]
        max_floors = b_meta["max_floors"]
        uqi_raw = (
            1.0
            + (0.045 if is_corner else 0.0)
            + (0.03 if view == "View hồ / sông" else (-0.025 if "chắn view" in view else 0.0))
            - (0.05 if near_trash_room else 0.0)
            - (0.02 if near_elevator else 0.0)
            - (0.02 if corridor_facing else 0.0)
            - (0.025 if is_irregular_layout else 0.0)
            - (0.035 if obstructed_inner_view else 0.0)
        )
        unit_quality_index = round(float(np.clip(uqi_raw, 0.88, 1.15)), 4)
        launch_price_m2 = round(b_meta["launch_price_avg_m2"] * unit_quality_index, 1)

    passenger_elevators = int(b_meta["passenger_elevators"])
    total_units = int(b_meta["total_units"])
    basement_levels = int(b_meta["basement_levels"])
    walk_parking_m = float(b_meta["walk_distance_to_parking_garage_m"])
    mgmt_fee = float(b_meta["management_fee_vnd_m2"])
    lake_ratio = float(b_meta["park_lake_phase_completed_ratio"])

    floor = int(rng.integers(2, max_floors + 1))

    if proj.name == "Masteri Lakeside":
        # Pre-handover Dec 2026: original CĐT handover, HĐMB, active TTS vs HTLS market
        furniture = str(rng.choice(FURNITURE_LEVELS, p=[0.88, 0.10, 0.02, 0.00]))
        legal = "Hợp đồng mua bán (chờ sổ)"
        payment_plan = str(rng.choice(PAYMENT_PLANS, p=[0.22, 0.42, 0.36]))
        htls_months_remaining = int(rng.choice([6, 8, 9])) if payment_plan == "Vay HTLS 0%" else 0
    elif proj.name == "New Horizon City 87 Linh Nam":
        # Verified 100% pink books across all towers
        furniture = str(rng.choice(FURNITURE_LEVELS, p=[0.10, 0.22, 0.48, 0.20]))
        legal = "Sổ đỏ / Sổ hồng lâu dài"
        payment_plan = "Tiêu chuẩn"
        htls_months_remaining = 0
    else:
        furniture = str(rng.choice(FURNITURE_LEVELS, p=[0.12, 0.24, 0.44, 0.20]))
        if proj.handover_year >= 2023:
            legal = str(rng.choice(LEGAL_STATUSES, p=[0.55, 0.38, 0.07]))
            payment_plan = str(rng.choice(PAYMENT_PLANS, p=[0.65, 0.20, 0.15]))
            htls_months_remaining = int(rng.choice([6, 9, 12])) if payment_plan == "Vay HTLS 0%" else 0
        else:
            legal = str(rng.choice(LEGAL_STATUSES, p=[0.84, 0.09, 0.07]))
            payment_plan = "Tiêu chuẩn"
            htls_months_remaining = 0

    # Time trend: Hanoi apartments appreciated through H1 2026 then moderated slightly in H2 2026
    months_ago = days_ago / 30.0
    if proj.name == "Masteri Lakeside":
        # Peaked around May 2026 (~+10% above Dec 2026) then softened into Q4 2026 handover wave
        peak_bump = 0.09 * float(np.exp(-((months_ago - 7.0) ** 2) / 14.0))
        time_factor = 1.0 + peak_bump
    else:
        time_factor = (1.0 + 0.0105) ** (-months_ago)

    if proj.name == "Masteri Lakeside":
        # Verified tower positioning: L2 (lake view) > L1 (quiet Z34) >= L3 (Dai Tay Duong + cuts)
        building_factor = {"L2": 1.025, "L1": 1.010, "L3": 0.990}.get(building, 1.0)
    else:
        b_idx = proj.buildings.index(building)
        building_factor = 1.0 + ((b_idx % 5) - 2) * 0.012

    area_factor = 1.035 if area_m2 < 45 else (0.975 if area_m2 > 135 else 1.0)
    corner_factor = 1.028 if is_corner else 1.0

    # Micro-layout, vertical traffic, parking, 3D view-blocking, & payment structure multipliers
    trash_factor = 0.952 if near_trash_room else 1.0
    elevator_factor = 0.978 if near_elevator else 1.0
    corridor_factor = 0.975 if corridor_facing else 1.0
    irreg_factor = 0.974 if is_irregular_layout else 1.0
    obstr_factor = 0.962 if obstructed_inner_view else 1.0
    constr_factor = 0.978 if facing_active_construction else 1.0

    # 3D future view-blocking discount (stronger below expected opposite building roof)
    if future_blocking_prob > 0.1 and expected_opposite_max_floors > 0:
        height_delta = floor - expected_opposite_max_floors
        if height_delta <= 0:
            dist_scale = min(1.3, 60.0 / max(opposite_building_distance_m, 30.0))
            blocking_factor = 1.0 - future_blocking_prob * 0.045 * dist_scale
        else:
            # High floor clears opposite roof -> minor planning/construction overhang only
            blocking_factor = 1.0 - future_blocking_prob * 0.012
    else:
        blocking_factor = 1.0

    # Parking & elevator load realism
    parking_factor = 1.0
    if basement_levels == 1:
        parking_factor = 0.992 if walk_parking_m <= 120.0 else (0.985 if walk_parking_m <= 380.0 else 0.976)

    density_factor = 1.025 if units_per_floor <= 16 else (1.008 if units_per_floor <= 20 else (0.985 if units_per_floor >= 28 else 1.0))
    uqi_factor = 1.0 + (unit_quality_index - 1.0) * 0.65
    pay_factor = PAYMENT_PLAN_MULT.get(payment_plan, 1.0)
    if payment_plan == "Vay HTLS 0%" and htls_months_remaining > 6:
        pay_factor += (htls_months_remaining - 6) * 0.004

    # Slight discount if advertised lake view is still only partially built (Phase 2 empty land)
    lake_reality_factor = 1.0 - (1.0 - lake_ratio) * 0.018 if view == "View hồ / sông" else 1.0

    # Note: for Masteri Lakeside, base_price_m2_2026 is calibrated directly on Nguyên bản CĐT + HĐMB
    legal_mult = 1.0 if proj.name == "Masteri Lakeside" else LEGAL_MULT[legal]
    furn_mult = (1.0 if furniture == "Nguyên bản CĐT" else FURNITURE_MULT[furniture] / FURNITURE_MULT["Nguyên bản CĐT"]) if proj.name == "Masteri Lakeside" else FURNITURE_MULT[furniture]

    true_price_m2 = (
        proj.base_price_m2_2026
        * time_factor
        * building_factor
        * area_factor
        * corner_factor
        * trash_factor
        * elevator_factor
        * corridor_factor
        * irreg_factor
        * obstr_factor
        * constr_factor
        * blocking_factor
        * parking_factor
        * density_factor
        * uqi_factor
        * pay_factor
        * lake_reality_factor
        * _floor_multiplier(floor, max_floors)
        * DIRECTION_MULT[direction]
        * furn_mult
        * legal_mult
        * VIEW_MULT[view]
    )

    noisy_price_m2 = true_price_m2 * float(np.exp(rng.normal(0.0, 0.028)))
    noisy_price_m2 = round(noisy_price_m2, 2)
    total_billion = round((noisy_price_m2 * area_m2) / 1000.0, 2)

    return {
        "posted_date": posted.isoformat(),
        "project_name": proj.name,
        "district": proj.district,
        "ward": proj.ward,
        "building": building,
        "axis_code": axis_code,
        "area_m2": area_m2,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "floor": floor,
        "balcony_direction": direction,
        "furniture": furniture,
        "legal_status": legal,
        "view_type": view,
        "payment_plan": payment_plan,
        "htls_months_remaining": htls_months_remaining,
        "is_corner": is_corner,
        "units_per_floor": units_per_floor,
        "elevators_count": elevators_count,
        "passenger_elevators": passenger_elevators,
        "total_units": total_units,
        "basement_levels": basement_levels,
        "walk_distance_to_parking_garage_m": walk_parking_m,
        "management_fee_vnd_m2": mgmt_fee,
        "park_lake_phase_completed_ratio": lake_ratio,
        "near_trash_room": near_trash_room,
        "near_elevator": near_elevator,
        "corridor_facing": corridor_facing,
        "is_irregular_layout": is_irregular_layout,
        "obstructed_inner_view": obstructed_inner_view,
        "facing_active_construction": facing_active_construction,
        "future_blocking_prob": future_blocking_prob,
        "expected_opposite_max_floors": expected_opposite_max_floors,
        "opposite_building_distance_m": opposite_building_distance_m,
        "launch_date": launch_date,
        "launch_price_m2": launch_price_m2,
        "unit_quality_index": unit_quality_index,
        "price_per_m2": noisy_price_m2,
        "total_price_billion": total_billion,
    }


def _format_facebook_post(rng: np.random.Generator, u: Dict[str, Any], proj: ProjectInfo) -> str:
    alias = str(rng.choice([proj.name, *proj.aliases[:2]]))
    openings = [
        "CHÍNH CHỦ CẦN BÁN GẤP căn hộ",
        "Bán nhanh căn đẹp tại",
        "Cắt lỗ nhẹ chuyển nhà mới, bán căn",
        "Hàng hiếm chính chủ gửi bán",
        "Gia đình cần chuyển nhượng căn hộ",
    ]
    corner_txt = "căn góc siêu thoáng, " if u["is_corner"] else ""
    axis_txt = f"trục {u['axis_code']}, " if u.get("axis_code") and rng.random() < 0.55 else ""
    dir_short = {
        "Đông Nam": "ĐN", "Tây Nam": "TN", "Đông Bắc": "ĐB", "Tây Bắc": "TB",
        "Đông": "Đông", "Tây": "Tây", "Nam": "Nam", "Bắc": "Bắc",
    }[u["balcony_direction"]]
    dir_txt = str(rng.choice([f"ban công {u['balcony_direction']}", f"BC {dir_short}"]))
    legal_short = {
        "Sổ đỏ / Sổ hồng lâu dài": str(rng.choice(["SĐCC sẵn sàng giao dịch", "sổ hồng lâu dài", "sổ đỏ chính chủ"])),
        "Hợp đồng mua bán (chờ sổ)": "HĐMB chờ sổ",
        "Sở hữu 50 năm": "căn hộ sở hữu 50 năm",
    }[u["legal_status"]]
    pay_txt = ""
    if u.get("payment_plan") == "Thanh toán sớm (TTS)":
        pay_txt = " thanh toán sớm thu nét,"
    elif u.get("payment_plan") == "Vay HTLS 0%":
        pay_txt = " hỗ trợ lãi suất đến T6/2027,"

    if rng.random() < 0.78:
        price_str = f"Giá {u['total_price_billion']:.2f} tỷ (có thương lượng nhẹ)"
    else:
        price_str = f"Giá chỉ {u['price_per_m2']:.1f} tr/m2"

    return (
        f"{rng.choice(openings)} {alias} - Tòa {u['building']}. "
        f"{axis_txt}DT {u['area_m2']}m2, thiết kế {u['bedrooms']}PN {u['bathrooms']}VS, {corner_txt}"
        f"tầng {u['floor']}, {dir_txt}, {u['view_type'].lower()}. "
        f"{u['furniture']}, {legal_short},{pay_txt} {price_str}. LH trực tiếp xem nhà."
    )


def generate_raw_datasets(
    n_bds: int = 5200,
    n_fb: int = 2400,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Generate realistic raw BDS CSV and Facebook JSONL files, merged with verified real comps."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    end_date = date(2026, 12, 22)

    proj_weights = np.array(
        [
            8.0 if p.name in ("Masteri Lakeside", "New Horizon City 87 Linh Nam") else max(2.0, float(len(p.buildings)))
            for p in HANOI_PROJECTS
        ],
        dtype=float,
    )
    proj_weights /= proj_weights.sum()

    bds_rows: List[Dict[str, Any]] = []
    sampled_units_for_dup: List[Tuple[Dict[str, Any], ProjectInfo]] = []

    for i in range(n_bds):
        proj = HANOI_PROJECTS[int(rng.choice(len(HANOI_PROJECTS), p=proj_weights))]
        u = _sample_unit(rng, proj, end_date)
        if i < 350:
            sampled_units_for_dup.append((u, proj))

        r_noise = rng.random()
        if r_noise < 0.025:
            price_text = "Thỏa thuận"
        elif r_noise < 0.045:
            bad_mult = float(rng.choice([0.38, 2.35]))
            price_text = f"{u['total_price_billion'] * bad_mult:.2f} tỷ"
        else:
            price_text = (
                f"{u['total_price_billion']:.2f} tỷ"
                if rng.random() < 0.85
                else f"{u['price_per_m2']:.1f} triệu/m²"
            )

        bds_rows.append({
            "listing_id": f"bds_{100000 + i}",
            "posted_date": u["posted_date"],
            "title": f"Bán căn hộ {u['bedrooms']}PN {u['area_m2']}m2 tòa {u['building']} trục {u['axis_code']} {proj.name}",
            "project_name": proj.name,
            "district": proj.district,
            "ward": proj.ward,
            "building": u["building"],
            "axis_code": u["axis_code"],
            "area_m2": f"{u['area_m2']} m²",
            "bedrooms": u["bedrooms"],
            "bathrooms": u["bathrooms"],
            "floor": u["floor"],
            "balcony_direction": u["balcony_direction"],
            "furniture": u["furniture"],
            "legal_status": u["legal_status"],
            "view_type": u["view_type"],
            "payment_plan": u["payment_plan"],
            "htls_months_remaining": u["htls_months_remaining"],
            "is_corner": u["is_corner"],
            "units_per_floor": u["units_per_floor"],
            "elevators_count": u["elevators_count"],
            "passenger_elevators": u["passenger_elevators"],
            "total_units": u["total_units"],
            "basement_levels": u["basement_levels"],
            "walk_distance_to_parking_garage_m": u["walk_distance_to_parking_garage_m"],
            "management_fee_vnd_m2": u["management_fee_vnd_m2"],
            "park_lake_phase_completed_ratio": u["park_lake_phase_completed_ratio"],
            "near_trash_room": u["near_trash_room"],
            "near_elevator": u["near_elevator"],
            "corridor_facing": u["corridor_facing"],
            "is_irregular_layout": u["is_irregular_layout"],
            "obstructed_inner_view": u["obstructed_inner_view"],
            "facing_active_construction": u["facing_active_construction"],
            "future_blocking_prob": u["future_blocking_prob"],
            "expected_opposite_max_floors": u["expected_opposite_max_floors"],
            "opposite_building_distance_m": u["opposite_building_distance_m"],
            "launch_date": u["launch_date"],
            "launch_price_m2": u["launch_price_m2"],
            "unit_quality_index": u["unit_quality_index"],
            "price_text": price_text,
        })

    # Merge verified real Batdongsan / OneHousing listings if present
    verified_comps_path = DATA_VERIFIED_DIR / "verified_market_comps_20261223.json"
    real_fb_posts: List[Dict[str, Any]] = []
    if verified_comps_path.exists():
        verified_data = json.loads(verified_comps_path.read_text(encoding="utf-8"))
        for r_item in verified_data.get("bds_real_listings", []):
            bds_rows.append(r_item)
        real_fb_posts = list(verified_data.get("facebook_real_posts", []))

    bds_path = DATA_RAW_DIR / "batdongsan_hanoi_apartments.csv"
    pd.DataFrame(bds_rows).to_csv(bds_path, index=False, encoding="utf-8-sig")

    # Build raw Facebook JSONL (including ~12% cross-source duplicates + ~4% missing price + verified real posts)
    fb_posts: List[Dict[str, Any]] = []
    n_dups = min(len(sampled_units_for_dup), int(n_fb * 0.12))
    for i in range(n_fb):
        if i < n_dups:
            u_orig, proj = sampled_units_for_dup[i]
            u = dict(u_orig)
            u["total_price_billion"] = round(u["total_price_billion"] * float(rng.uniform(0.995, 1.005)), 2)
        else:
            proj = HANOI_PROJECTS[int(rng.choice(len(HANOI_PROJECTS), p=proj_weights))]
            u = _sample_unit(rng, proj, end_date)
            u["price_per_m2"] = round(u["price_per_m2"] * float(rng.uniform(0.985, 1.02)), 2)
            u["total_price_billion"] = round((u["price_per_m2"] * u["area_m2"]) / 1000.0, 2)

        text = _format_facebook_post(rng, u, proj)
        if rng.random() < 0.04:
            text = text.split("Giá")[0] + "Giá cực tốt inbox trực tiếp!"

        fb_posts.append({
            "post_id": f"fb_{200000 + i}",
            "group_name": str(rng.choice([
                "Chợ Cư Dân Vinhomes Hà Nội",
                "Mua Bán Chung Cư Chính Chủ Hà Nội",
                "Cộng Đồng Chung Cư Cầu Giấy - Nam Từ Liêm",
                "Review & Giao Dịch BĐS Hà Nội",
            ])),
            "posted_date": u["posted_date"],
            "text": text,
        })

    fb_posts.extend(real_fb_posts)

    fb_path = DATA_RAW_DIR / "facebook_hanoi_posts.jsonl"
    with open(fb_path, "w", encoding="utf-8") as f:
        for post in fb_posts:
            f.write(json.dumps(post, ensure_ascii=False) + "\n")

    return bds_path, fb_path


def run_etl(
    bds_csv: Path | None = None,
    fb_jsonl: Path | None = None,
    output_csv: Path | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run full ETL from Batdongsan CSV + Facebook JSONL to cleaned processed dataset."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frames: List[pd.DataFrame] = []
    source_counts: Dict[str, int] = {}

    if bds_csv and bds_csv.exists():
        df_bds = load_bds_csv(bds_csv)
        source_counts["batdongsan_parsed"] = len(df_bds)
        frames.append(df_bds)

    if fb_jsonl and fb_jsonl.exists():
        df_fb = load_facebook_jsonl(fb_jsonl)
        source_counts["facebook_parsed"] = len(df_fb)
        frames.append(df_fb)

    if not frames:
        raise ValueError("No valid input files provided for ETL.")

    combined = pd.concat(frames, ignore_index=True)
    cleaned, clean_stats = clean_and_deduplicate(combined)

    out_path = output_csv or (DATA_PROCESSED_DIR / "hanoi_apartments_clean.csv")
    cleaned.to_csv(out_path, index=False, encoding="utf-8-sig")

    summary = {**source_counts, **clean_stats, "output_path": str(out_path)}
    return cleaned, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Hanoi Apartment AVM dataset.")
    parser.add_argument("--generate", action="store_true", help="Generate realistic BDS + Facebook raw datasets first.")
    parser.add_argument("--bds-csv", type=Path, default=DATA_RAW_DIR / "batdongsan_hanoi_apartments.csv")
    parser.add_argument("--fb-jsonl", type=Path, default=DATA_RAW_DIR / "facebook_hanoi_posts.jsonl")
    args = parser.parse_args()

    if args.generate or (not args.bds_csv.exists() and not args.fb_jsonl.exists()):
        bds_p, fb_p = generate_raw_datasets()
        print(f"Generated raw datasets:\n  - {bds_p}\n  - {fb_p}")
    else:
        bds_p, fb_p = args.bds_csv, args.fb_jsonl

    df_clean, stats = run_etl(bds_p, fb_p)
    print("ETL Summary:", json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Projects covered: {df_clean['project_name'].nunique()}, Districts: {df_clean['district'].nunique()}")
