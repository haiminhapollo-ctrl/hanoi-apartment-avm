"""Vietnamese NLP/Regex parser for raw Facebook real estate listing posts.

Converts unstructured Vietnamese apartment posts from Facebook groups/pages
(e.g., "Chính chủ bán gấp căn góc 2PN+1 68.5m2 tòa S2.05 Smart City, tầng trung,
BC Đông Nam, full nội thất cao cấp, SĐCC, giá 5.15 tỷ bao phí")
into the canonical structured schema used by the Hanoi Apartment AVM.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Optional

from src.config import HANOI_PROJECTS, PROJECT_BY_NAME


def _strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", _strip_accents(text).lower()).strip()


# Precompute project alias lookup sorted by longest alias first to avoid partial matches
_PROJECT_ALIAS_LIST = []
for _proj in HANOI_PROJECTS:
    _PROJECT_ALIAS_LIST.append((_normalize_text(_proj.name), _proj.name))
    for _alias in _proj.aliases:
        _PROJECT_ALIAS_LIST.append((_normalize_text(_alias), _proj.name))
_PROJECT_ALIAS_LIST.sort(key=lambda x: len(x[0]), reverse=True)


def extract_project(norm_text: str) -> Optional[str]:
    for alias, canonical_name in _PROJECT_ALIAS_LIST:
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", norm_text):
            return canonical_name
    return None


def extract_area_m2(text: str, norm_text: str) -> Optional[float]:
    # Matches patterns like: 72m2, 68,5 m², DT 85.2m2, diện tích 110 m2, 63m
    patterns = [
        r"(?:dt|dien tich|thong thuy|tim tuong)?\s*[:=]?\s*(\d{2,3}(?:[.,]\d{1,2})?)\s*(?:m2|m²|met vuong)",
        r"(?:dt|dien tich)\s*[:=]?\s*(\d{2,3}(?:[.,]\d{1,2})?)\s*m\b",
    ]
    for pat in patterns:
        m = re.search(pat, norm_text)
        if m:
            val = float(m.group(1).replace(",", "."))
            if 22.0 <= val <= 350.0:
                return round(val, 1)
    return None


def extract_bedrooms(norm_text: str) -> Optional[int]:
    if re.search(r"\bstudio\b", norm_text):
        return 1
    patterns = [
        r"(\d)\s*(?:pn|phong ngu|ngu|n)(?:\s*\+\s*1)?\b",
        r"(\d)\s*pn\s*\d\s*(?:vs|wc)",
    ]
    for pat in patterns:
        m = re.search(pat, norm_text)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 5:
                return val
    return None


def extract_bathrooms(norm_text: str) -> Optional[int]:
    m = re.search(r"(\d)\s*(?:vs|wc|ve sinh|phong tam|nha tam)\b", norm_text)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 4:
            return val
    return None


def extract_floor(norm_text: str, max_floors: int = 35) -> Optional[int]:
    # Explicit floor number: "tầng 18", "tang 22", "t15"
    m = re.search(r"(?:tang|floor)\s*[:#]?\s*(\d{1,2})\b", norm_text)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 60:
            return val
    # Floor range: "tầng 15-20" or "tầng 1x"
    m_x = re.search(r"tang\s*(\d)x\b", norm_text)
    if m_x:
        return int(m_x.group(1)) * 10 + 5
    # Qualitative floor mentions
    if re.search(r"tang\s*(?:trung|dep)", norm_text):
        return max(8, int(max_floors * 0.5))
    if re.search(r"tang\s*(?:cao|thoang)", norm_text):
        return max(18, int(max_floors * 0.78))
    if re.search(r"tang\s*thap", norm_text):
        return 5
    return None


def extract_direction(norm_text: str) -> str:
    # Prioritize balcony direction ("bc", "ban cong") if mentioned
    bc_match = re.search(
        r"(?:ban cong|bc|huong)\s*[:=]?\s*(dong nam|tay nam|dong bac|tay bac|dong|tay|nam|bac|dn|tn|db|tb)\b",
        norm_text,
    )
    mapping = {
        "dong nam": "Đông Nam",
        "dn": "Đông Nam",
        "tay nam": "Tây Nam",
        "tn": "Tây Nam",
        "dong bac": "Đông Bắc",
        "db": "Đông Bắc",
        "tay bac": "Tây Bắc",
        "tb": "Tây Bắc",
        "dong": "Đông",
        "tay": "Tây",
        "nam": "Nam",
        "bac": "Bắc",
    }
    if bc_match:
        return mapping.get(bc_match.group(1), "Đông Nam")
    for k in ("dong nam", "tay nam", "dong bac", "tay bac"):
        if re.search(rf"\b{k}\b", norm_text):
            return mapping[k]
    return "Đông Nam"


def extract_furniture(norm_text: str) -> str:
    if re.search(r"(?:noi that cao cap|full do xin|full noi that cao cap|do nhap khau|thiet ke dep)", norm_text):
        return "Nội thất cao cấp"
    if re.search(r"(?:full noi that|day du noi that|full do|xach vali|o ngay)", norm_text):
        return "Đầy đủ nội thất"
    if re.search(r"(?:nguyen ban|tho|ban giao cdt|chua o|chua sua)", norm_text):
        return "Nguyên bản CĐT"
    if re.search(r"(?:co ban|noi that co ban|ntcb|dieu hoa|tu bep)", norm_text):
        return "Cơ bản"
    return "Đầy đủ nội thất"


def extract_legal_status(norm_text: str) -> str:
    if re.search(r"(?:50\s*nam|thuong mai dich vu|tmdv|so huu co thoi han)", norm_text):
        return "Sở hữu 50 năm"
    if re.search(r"(?:hdmb|hop dong mua ban|cho so|chua co so|chuyen nhuong hd)", norm_text):
        return "Hợp đồng mua bán (chờ sổ)"
    if re.search(r"(?:so do|so hong|sdcc|shcc|lau dai|phap ly chuan|san so)", norm_text):
        return "Sổ đỏ / Sổ hồng lâu dài"
    return "Sổ đỏ / Sổ hồng lâu dài"


def extract_view_type(norm_text: str) -> str:
    if re.search(r"(?:view ho|view song|ho dieu hoa|ho tay|song hong|bien ho)", norm_text):
        return "View hồ / sông"
    if re.search(r"(?:view cong vien|view noi khu|view be boi|vuon nhat|cong vien)", norm_text):
        return "View nội khu / công viên"
    if re.search(r"(?:chan view|mat duong|duong lon|vanh dai)", norm_text):
        return "View đường lớn / chắn view"
    return "View thành phố thoáng"


def extract_price(norm_text: str, area_m2: Optional[float]) -> Dict[str, Optional[float]]:
    """Extract total price (billion VND) and price per m2 (million VND/m2)."""
    if re.search(r"(?:thoa thuan|inbox|ib gia|lien he gia|gia tot ib|\d[.,]x\s*ty)", norm_text):
        # Note: if an exact price also exists elsewhere, check before returning None
        pass

    total_billion: Optional[float] = None
    price_m2: Optional[float] = None

    # Pattern 1: "4 tỷ 850", "4 ty 8", "5 tỉ 25"
    m_compound = re.search(r"(\d{1,2})\s*(?:ty|ti)\s*(\d{1,3})\b", norm_text)
    if m_compound:
        b = int(m_compound.group(1))
        sub = m_compound.group(2)
        if len(sub) == 1:
            total_billion = b + int(sub) / 10.0
        elif len(sub) == 2:
            total_billion = b + int(sub) / 100.0
        else:
            total_billion = b + int(sub) / 1000.0

    # Pattern 2: "4.85 tỷ", "4,85 tỉ", "2.883 tỷ", "4.637 tỷ"
    if total_billion is None:
        m_dec = re.search(r"(\d{1,2}(?:[.,]\d{1,3})?)\s*(?:ty|ti)\b", norm_text)
        if m_dec:
            val = float(m_dec.group(1).replace(",", "."))
            if 0.8 <= val <= 80.0:
                total_billion = val

    # Pattern 3: "78 tr/m2", "78.5 triệu/m²"
    m_pm2 = re.search(r"(\d{2,3}(?:[.,]\d{1,2})?)\s*(?:tr|trieu)\s*/\s*(?:m2|m²|m)\b", norm_text)
    if m_pm2:
        val = float(m_pm2.group(1).replace(",", "."))
        if 20.0 <= val <= 350.0:
            price_m2 = val

    if total_billion is not None and area_m2 and price_m2 is None:
        price_m2 = round((total_billion * 1000.0) / area_m2, 2)
    elif price_m2 is not None and area_m2 and total_billion is None:
        total_billion = round((price_m2 * area_m2) / 1000.0, 3)

    return {
        "total_price_billion": round(total_billion, 3) if total_billion is not None else None,
        "price_per_m2": round(price_m2, 2) if price_m2 is not None else None,
    }


_BUILDING_ALIASES_BY_PROJECT = {
    "Masteri Lakeside": {
        "Z34": "L1",
        "THE LIBERTY": "L1",
        "LIBERTY": "L1",
        "U38A": "L3",
        "THE MAJESTY": "L3",
        "MAJESTY": "L3",
        "U38": "L2",
        "THE HARMONY": "L2",
        "HARMONY": "L2",
    }
}


def extract_building(text: str, project_name: Optional[str]) -> Optional[str]:
    if project_name and project_name in _BUILDING_ALIASES_BY_PROJECT:
        # Sort longest first so U38A matches before U38
        for alias, canonical in sorted(
            _BUILDING_ALIASES_BY_PROJECT[project_name].items(),
            key=lambda kv: len(kv[0]),
            reverse=True,
        ):
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", text, flags=re.IGNORECASE):
                return canonical
    if project_name and project_name in PROJECT_BY_NAME:
        for bld in PROJECT_BY_NAME[project_name].buildings:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(bld)}(?![A-Za-z0-9])", text, flags=re.IGNORECASE):
                return bld
    m = re.search(r"(?:tòa|toa|block|tháp|thap)\s+([A-Za-z0-9.\-]{1,8})", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def extract_payment_plan(norm_text: str) -> tuple[str, int]:
    """Extract payment plan (TTS vs HTLS vs Standard) and estimated remaining HTLS months."""
    if re.search(r"(?:htls|ho tro lai suat|an han|vay\s*70|vay\s*80|mien lai)", norm_text):
        htls_months = 6
        m_dt = re.search(r"(?:den|het|an han)\s*t?(\d{1,2})\s*/\s*(202\d)", norm_text)
        if m_dt:
            mm, yy = int(m_dt.group(1)), int(m_dt.group(2))
            htls_months = max(1, min(24, (yy - 2026) * 12 + (mm - 12)))
        return "Vay HTLS 0%", htls_months
    if re.search(r"(?:thanh toan som|tts|tra thang|thu net|tien mat)", norm_text):
        return "Thanh toán sớm (TTS)", 0
    return "Tiêu chuẩn", 0


def extract_discount_million(norm_text: str) -> float:
    m = re.search(r"(?:cat lo|giam|tang(?:\s*lai)?|chiet khau)\s*(?:sau\s*)?(\d{2,4})\s*(?:tr|trieu)\b", norm_text)
    if m:
        return float(m.group(1))
    return 0.0


def _extract_composite_unit_code(norm_text: str) -> tuple[Optional[int], Optional[str]]:
    """Extract floor & axis from composite unit codes like Z34.0603, U38A-3101, 1608, 2x11."""
    # Pattern A: Z34.0603 / U38A-3101 / L3-3101
    m_pref = re.search(r"(?:z34|u38a|u38|l1|l2|l3|n01)[.\-\s](\d{2})(\d{2}[a-b]?)\b", norm_text)
    if m_pref:
        fl = int(m_pref.group(1))
        ax = m_pref.group(2).upper()
        if 1 <= fl <= 55:
            return fl, ax
    # Pattern B: "ma 2x11" -> floor ~25, axis 11
    m_x = re.search(r"(?:ma|can)\s+(\d)x(\d{2}[a-b]?)\b", norm_text)
    if m_x:
        return int(m_x.group(1)) * 10 + 5, m_x.group(2).upper()
    # Pattern C: "can 3101" / "can ho 1608"
    m_4d = re.search(r"(?:can ho|can|ma can)\s*[:#]?\s*(\d{2})(\d{2}[a-b]?)\b", norm_text)
    if m_4d:
        fl = int(m_4d.group(1))
        ax = m_4d.group(2).upper()
        if 2 <= fl <= 55:
            return fl, ax
    return None, None


def parse_facebook_post(
    raw_text: str,
    posted_date: Optional[str] = None,
    post_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse a raw Vietnamese Facebook apartment listing into a structured dict."""
    norm_text = _normalize_text(raw_text)
    project_name = extract_project(norm_text)
    proj_info = PROJECT_BY_NAME.get(project_name) if project_name else None

    area_m2 = extract_area_m2(raw_text, norm_text)
    bedrooms = extract_bedrooms(norm_text)
    if bedrooms is None and area_m2 is not None:
        bedrooms = 1 if area_m2 < 52 else (2 if area_m2 < 85 else (3 if area_m2 < 130 else 4))

    bathrooms = extract_bathrooms(norm_text)
    if bathrooms is None and bedrooms is not None:
        bathrooms = 1 if bedrooms == 1 else (2 if bedrooms <= 3 else 3)

    max_floors = proj_info.max_floors if proj_info else 35
    comp_floor, comp_axis = _extract_composite_unit_code(norm_text)
    floor = extract_floor(norm_text, max_floors=max_floors)
    if floor is None and comp_floor is not None:
        floor = comp_floor

    direction = extract_direction(norm_text)
    furniture = extract_furniture(norm_text)
    legal_status = extract_legal_status(norm_text)
    view_type = extract_view_type(norm_text)
    payment_plan, htls_months_remaining = extract_payment_plan(norm_text)
    discount_million_vnd = extract_discount_million(norm_text)
    is_corner = 1 if re.search(r"\bcan goc\b|\bgoc\b", norm_text) else 0
    near_trash_room = 1 if re.search(r"(?:gan|canh|doi dien|sat)\s*(?:phong rac|nha rac)", norm_text) else 0
    near_elevator = 1 if re.search(r"(?:gan|canh|sat)\s*(?:thang may|sanh thang)", norm_text) else 0
    corridor_facing = 1 if re.search(r"(?:hanh lang dam|doi dien hanh lang|doi cua)", norm_text) else 0

    m_axis = re.search(r"(?:truc|can so|ma can)\s*[:#]?\s*([0-3]?\d[a-b]?)\b", norm_text)
    if comp_axis is not None:
        axis_code = comp_axis
    elif m_axis:
        axis_code = m_axis.group(1).upper().zfill(2) if m_axis.group(1).isdigit() else m_axis.group(1).upper()
    else:
        axis_code = None

    building = extract_building(raw_text, project_name)
    prices = extract_price(norm_text, area_m2)

    confidence_fields = [
        project_name is not None,
        area_m2 is not None,
        bedrooms is not None,
        floor is not None,
        prices["price_per_m2"] is not None,
    ]
    parse_confidence = round(sum(confidence_fields) / len(confidence_fields), 2)

    return {
        "listing_id": post_id or "fb_manual",
        "source": "facebook",
        "posted_date": posted_date,
        "project_name": project_name,
        "district": proj_info.district if proj_info else None,
        "ward": proj_info.ward if proj_info else None,
        "building": building or (proj_info.buildings[0] if proj_info else "Tòa A"),
        "axis_code": axis_code,
        "area_m2": area_m2,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "floor": floor if floor is not None else int(max_floors * 0.5),
        "balcony_direction": direction,
        "furniture": furniture,
        "legal_status": legal_status,
        "view_type": view_type,
        "payment_plan": payment_plan,
        "htls_months_remaining": htls_months_remaining,
        "discount_million_vnd": discount_million_vnd,
        "is_corner": is_corner,
        "near_trash_room": near_trash_room,
        "near_elevator": near_elevator,
        "corridor_facing": corridor_facing,
        "total_price_billion": prices["total_price_billion"],
        "price_per_m2": prices["price_per_m2"],
        "parse_confidence": parse_confidence,
        "raw_text": raw_text.strip(),
    }
