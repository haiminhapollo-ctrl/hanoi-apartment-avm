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

        records.append({
            "listing_id": str(row.get("listing_id") or f"bds_{idx}"),
            "source": "batdongsan",
            "posted_date": str(row.get("posted_date") or row.get("ngay_dang") or "2026-12-01"),
            "project_name": project_name,
            "district": proj_info.district,
            "ward": proj_info.ward,
            "building": str(row.get("building") or row.get("toa") or proj_info.buildings[0]),
            "area_m2": area_m2,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "floor": floor,
            "balcony_direction": direction,
            "furniture": furniture,
            "legal_status": legal_status,
            "view_type": view_type,
            "is_corner": is_corner,
            "total_price_billion": price_info["total_price_billion"],
            "price_per_m2": price_info["price_per_m2"],
        })

    return pd.DataFrame(records)


def load_facebook_jsonl(jsonl_path: str | Path) -> pd.DataFrame:
    """Load raw Facebook JSONL posts and parse them using the Vietnamese NLP parser."""
    from src.data.facebook_parser import parse_facebook_post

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
                parsed.pop("raw_text", None)
                parsed.pop("parse_confidence", None)
                records.append(parsed)

    return pd.DataFrame(records)
