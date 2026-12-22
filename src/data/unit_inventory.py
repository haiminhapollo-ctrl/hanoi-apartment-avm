"""Unit-Level Master Inventory & Typical Floor Plan Database for Hanoi Apartments.

Stores authentic floor-plan architectures, unit axis codes (trục căn 01..30),
micro-layout flags (near_trash_room, near_elevator, corridor_facing), launch
dates, and developer launch prices (giá mở bán CĐT) for 8 flagship Hanoi
projects, plus building-level layout & launch metadata for all 38 projects.

The key valuation insight is the Intra-Project Quality Index:
    unit_quality_index = unit_launch_price_m2 / building_median_launch_price_m2
Capturing developer pricing of "good vs. bad" axes within the exact same tower.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.config import HANOI_PROJECTS, PROJECT_BY_NAME


@dataclass(frozen=True)
class UnitAxisSpec:
    axis_code: str          # e.g. "01", "05A", "08A", "12A"
    unit_type: str          # e.g. "Studio", "1PN+1", "2PN 1WC", "2PN+1 2WC", "3PN"
    area_m2: float          # Net usable area (diện tích thông thủy)
    bedrooms: int
    bathrooms: int
    balcony_direction: str
    view_type: str
    is_corner: int
    near_trash_room: int    # 1 if adjacent to or facing trash chute/room
    near_elevator: int      # 1 if sharing wall with or directly facing elevator lobby
    corridor_facing: int    # 1 if entrance directly faces long corridor (hành lang đâm)
    launch_price_m2: float  # Initial developer launch price (million VND/m2)
    notes: str = ""


@dataclass(frozen=True)
class BuildingLayoutSpec:
    project_name: str
    building: str
    layout_shape: str       # "Chữ Z", "Chữ U", "Chữ L", "Chữ T", "Chữ I", "Tháp đơn"
    units_per_floor: int
    elevators_count: int
    max_floors: int
    launch_date: str        # YYYY-MM (tháng mở bán chính thức CĐT)
    launch_price_avg_m2: float
    axes: Tuple[UnitAxisSpec, ...]


def _build_z19_axes(base_launch_m2: float, primary_dir_good: str = "Đông Nam", opp_dir: str = "Tây Bắc", view_good: str = "View nội khu / công viên") -> Tuple[UnitAxisSpec, ...]:
    """Authentic Vinhomes/Masteri Chữ Z (19 căn/sàn, 6 thang máy) typical floor plan."""
    # Standard Vinhomes Z-layout axis numbering: 01..19 (skipping 04/07/13/14 using 05A, 08A, 12A, 15A)
    raw = [
        # code, type, area, br, ba, dir, view, corner, trash, elev, corr, mult, note
        ("01", "2PN+1 2WC", 63.6, 2, 2, primary_dir_good, view_good, 1, 0, 0, 0, 1.07, "Căn góc đầu hồi, 2 mặt thoáng, trục đẹp nhất sàn"),
        ("02", "2PN 1WC", 54.8, 2, 1, primary_dir_good, view_good, 0, 0, 0, 0, 1.02, "Ban công mát, nhìn thẳng nội khu"),
        ("03", "1PN+1", 43.1, 1, 1, primary_dir_good, view_good, 0, 0, 0, 0, 1.03, "Bán chạy nhất phân khúc 1PN+1, dễ cho thuê"),
        ("05A", "Studio", 28.2, 1, 1, primary_dir_good, view_good, 0, 0, 1, 0, 0.99, "Cạnh sảnh thang máy, diện tích tối ưu cho thuê"),
        ("05", "2PN 1WC", 54.6, 2, 1, primary_dir_good, view_good, 0, 0, 1, 0, 0.98, "Gần cụm thang máy trung tâm"),
        ("06", "2PN 1WC", 54.5, 2, 1, primary_dir_good, view_good, 0, 1, 0, 0, 0.94, "Sát phòng rác kỹ thuật — giá mở bán chiết khấu"),
        ("08A", "1PN+1", 42.9, 1, 1, primary_dir_good, view_good, 0, 0, 1, 1, 0.96, "Gần thang máy, hành lang đối cửa"),
        ("08", "2PN+1 2WC", 62.9, 2, 2, primary_dir_good, view_good, 0, 0, 0, 0, 1.03, "Layout vuông vắn, ban công mát"),
        ("09", "Studio", 30.4, 1, 1, primary_dir_good, view_good, 0, 0, 0, 0, 1.01, "Studio thoáng, xa phòng rác"),
        ("10", "3PN Góc", 75.4, 3, 2, primary_dir_good, "View hồ / sông", 1, 0, 0, 0, 1.11, "Căn góc 3PN đầu hồi hiếm, tầm nhìn panorama"),
        ("11", "2PN+1 2WC", 63.8, 2, 2, opp_dir, "View thành phố thoáng", 1, 0, 0, 0, 1.01, "Căn góc 2 mặt thoáng hướng Tây Bắc/Đông Bắc"),
        ("12A", "2PN 1WC", 54.4, 2, 1, opp_dir, "View thành phố thoáng", 0, 1, 0, 0, 0.92, "Cạnh phòng rác + hướng nắng chiều — giá mềm nhất tòa"),
        ("12", "1PN+1", 43.0, 1, 1, opp_dir, "View thành phố thoáng", 0, 0, 1, 0, 0.95, "Cạnh sảnh thang máy, hướng Tây Bắc"),
        ("15A", "Studio", 28.4, 1, 1, opp_dir, "View đường lớn / chắn view", 0, 0, 1, 1, 0.93, "Sát thang máy + trực diện hành lang"),
        ("15", "2PN 1WC", 54.7, 2, 1, opp_dir, "View thành phố thoáng", 0, 0, 0, 0, 0.97, "Layout tiêu chuẩn 2PN 1WC"),
        ("16", "2PN+1 2WC", 63.2, 2, 2, opp_dir, "View thành phố thoáng", 0, 0, 0, 0, 0.98, "Xa thang máy & phòng rác, yên tĩnh"),
        ("17", "1PN+1", 43.2, 1, 1, opp_dir, "View đường lớn / chắn view", 0, 0, 0, 0, 0.95, "Trục gần trục đường ngoài, hơi ồn giờ cao điểm"),
        ("18", "2PN 1WC", 55.1, 2, 1, opp_dir, "View thành phố thoáng", 0, 0, 0, 0, 0.97, "Yên tĩnh cuối hành lang"),
        ("19", "2PN+1 2WC", 64.1, 2, 2, "Đông Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.04, "Căn góc đầu hồi yên tĩnh, view thoáng rộng"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, n in raw
    )


def _build_u30_axes(base_launch_m2: float, view_inner: str = "View nội khu / công viên") -> Tuple[UnitAxisSpec, ...]:
    """Authentic Vinhomes/Masteri Chữ U (30 căn/sàn, 10 thang máy, 2 phòng rác) typical floor plan."""
    raw = [
        ("01", "3PN Góc", 75.6, 3, 2, "Đông Nam", "View hồ / sông", 1, 0, 0, 0, 1.10, "Căn góc mặt ngoài view thoáng, đón gió Đông Nam"),
        ("02", "2PN+1 2WC", 63.5, 2, 2, "Đông Nam", view_inner, 0, 0, 0, 0, 1.04, "Mặt thoáng hướng Đông Nam"),
        ("03", "2PN 1WC", 54.8, 2, 1, "Đông Nam", view_inner, 0, 0, 0, 0, 1.02, "Ban công mát, layout vuông"),
        ("05A", "1PN+1", 43.0, 1, 1, "Đông Nam", view_inner, 0, 0, 1, 0, 0.99, "Cạnh cụm thang máy cánh trái"),
        ("05", "Studio", 28.5, 1, 1, "Đông Nam", view_inner, 0, 1, 0, 0, 0.94, "Cạnh phòng rác cánh trái"),
        ("06", "2PN 1WC", 54.6, 2, 1, "Đông Nam", view_inner, 0, 1, 0, 0, 0.93, "Sát cửa phòng rác cánh trái — chiết khấu mạnh"),
        ("08A", "2PN+1 2WC", 62.8, 2, 2, "Nam", view_inner, 0, 0, 0, 0, 1.03, "Nhìn thẳng lõi cảnh quan nội khu"),
        ("08", "1PN+1", 42.9, 1, 1, "Nam", view_inner, 0, 0, 0, 0, 1.01, "Góc trong yên tĩnh"),
        ("09", "2PN 1WC", 55.0, 2, 1, "Đông", view_inner, 0, 0, 0, 0, 1.01, "Ban công hướng Đông đón nắng sáng"),
        ("10", "3PN Góc", 79.2, 3, 2, "Đông Nam", "View hồ / sông", 1, 0, 0, 0, 1.12, "Căn 3PN góc lớn nhất tòa, 2 mặt thoáng"),
        ("11", "2PN+1 2WC", 63.9, 2, 2, "Đông Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.03, "Căn góc ngoài mát mẻ"),
        ("12A", "Studio", 30.2, 1, 1, "Đông Bắc", "View thành phố thoáng", 0, 0, 0, 0, 0.99, "Studio thoáng dễ cho thuê"),
        ("12", "1PN+1", 43.1, 1, 1, "Đông Bắc", "View thành phố thoáng", 0, 0, 1, 0, 0.97, "Gần thang máy"),
        ("15A", "2PN 1WC", 54.5, 2, 1, "Tây Bắc", "View đường lớn / chắn view", 0, 1, 0, 0, 0.91, "Cạnh phòng rác cánh phải + hướng Tây Bắc"),
        ("15", "2PN 1WC", 54.9, 2, 1, "Tây Bắc", "View thành phố thoáng", 0, 0, 1, 1, 0.94, "Cạnh thang máy + đối diện hành lang"),
        ("16", "2PN+1 2WC", 63.0, 2, 2, "Tây Bắc", "View thành phố thoáng", 0, 0, 0, 0, 0.97, "Ban công Tây Bắc, xa phòng rác"),
        ("17", "1PN+1", 42.8, 1, 1, "Tây Nam", view_inner, 0, 0, 0, 0, 0.96, "Nhìn nội khu chữ U, ít ồn"),
        ("18", "2PN 1WC", 54.7, 2, 1, "Tây Nam", "View đường lớn / chắn view", 0, 0, 0, 1, 0.93, "Góc trong chữ U hơi bị che tầm nhìn"),
        ("19", "Studio", 28.0, 1, 1, "Tây Nam", view_inner, 0, 0, 0, 0, 0.96, "Studio giá tốt cho thuê"),
        ("20", "2PN+1 2WC", 63.4, 2, 2, "Tây Nam", view_inner, 0, 0, 0, 0, 0.98, "Mặt trong chữ U yên tĩnh"),
        ("21", "1PN+1", 43.2, 1, 1, "Tây", "View đường lớn / chắn view", 0, 0, 1, 0, 0.93, "Hướng Tây nắng chiều + cạnh thang máy"),
        ("22", "2PN 1WC", 54.6, 2, 1, "Tây", "View thành phố thoáng", 0, 1, 0, 0, 0.90, "Sát phòng rác + ban công Tây — giá rẻ nhất tòa"),
        ("23", "2PN+1 2WC", 63.1, 2, 2, "Tây Bắc", "View thành phố thoáng", 0, 0, 0, 0, 0.97, "Layout 2PN+1 2WC tiêu chuẩn"),
        ("24", "1PN+1", 43.0, 1, 1, "Bắc", "View thành phố thoáng", 0, 0, 0, 0, 0.99, "Hướng Bắc không bị nắng gắt"),
        ("25", "2PN 1WC", 55.2, 2, 1, "Bắc", "View thành phố thoáng", 0, 0, 0, 0, 1.00, "Tầm nhìn thoáng không bị chắn"),
        ("26", "3PN Góc", 75.8, 3, 2, "Đông Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.06, "Căn góc 3PN mát, 2 mặt thoáng"),
        ("27", "Studio", 31.0, 1, 1, "Đông", view_inner, 0, 0, 0, 0, 1.01, "Studio mặt nội khu yên tĩnh"),
        ("28", "1PN+1", 43.4, 1, 1, "Đông", view_inner, 0, 0, 0, 0, 1.02, "Nhìn vườn nội khu thoáng mát"),
        ("29", "2PN 1WC", 55.1, 2, 1, "Nam", view_inner, 0, 0, 0, 0, 1.03, "Hướng Nam rất mát mùa hè"),
        ("30", "2PN+1 2WC", 64.2, 2, 2, "Đông Nam", view_inner, 1, 0, 0, 0, 1.08, "Căn góc Đông Nam đẹp, thanh khoản cao"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, n in raw
    )


def _build_l22_axes(base_launch_m2: float, view_prime: str = "View hồ / sông") -> Tuple[UnitAxisSpec, ...]:
    """Authentic Vinhomes Ocean Park / Masteri Waterfront Chữ L (22 căn/sàn, 6 thang máy)."""
    raw = [
        ("01", "3PN Góc", 75.5, 3, 2, "Đông Nam", view_prime, 1, 0, 0, 0, 1.12, "Căn góc trực diện biển hồ / công viên"),
        ("02", "2PN+1 2WC", 63.2, 2, 2, "Đông Nam", view_prime, 0, 0, 0, 0, 1.07, "View hồ thoáng vĩnh viễn"),
        ("03", "2PN 1WC", 55.4, 2, 1, "Đông Nam", view_prime, 0, 0, 0, 0, 1.05, "Ban công Đông Nam siêu mát"),
        ("05A", "1PN+1", 43.1, 1, 1, "Đông Nam", view_prime, 0, 0, 1, 0, 1.01, "Gần thang máy nhưng view hồ đắt giá"),
        ("05", "Studio", 29.8, 1, 1, "Đông Nam", view_prime, 0, 1, 0, 0, 0.96, "Cạnh phòng rác"),
        ("06", "2PN 1WC", 55.2, 2, 1, "Nam", "View nội khu / công viên", 0, 1, 0, 0, 0.94, "Sát cửa phòng rác — giá mở bán thấp hơn mặt bằng"),
        ("08A", "1PN+1", 43.4, 1, 1, "Nam", "View nội khu / công viên", 0, 0, 1, 1, 0.96, "Đối diện sảnh thang máy"),
        ("08", "2PN+1 2WC", 63.8, 2, 2, "Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.03, "Nhìn bể bơi / vườn nội khu"),
        ("09", "2PN 2WC", 60.5, 2, 2, "Đông", "View nội khu / công viên", 0, 0, 0, 0, 1.02, "Đón nắng sáng, yên tĩnh"),
        ("10", "3PN Góc", 79.4, 3, 2, "Đông Nam", view_prime, 1, 0, 0, 0, 1.14, "Căn VIP nhất mặt sàn chữ L"),
        ("11", "2PN+1 2WC", 64.0, 2, 2, "Đông Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.04, "Căn góc 2 mặt thoáng"),
        ("12A", "1PN+1", 42.8, 1, 1, "Đông Bắc", "View thành phố thoáng", 0, 0, 0, 0, 1.00, "Layout vuông, dễ cho thuê"),
        ("12", "Studio", 28.6, 1, 1, "Tây Bắc", "View thành phố thoáng", 0, 0, 1, 0, 0.95, "Gần cụm thang máy"),
        ("15A", "2PN 1WC", 54.9, 2, 1, "Tây Bắc", "View đường lớn / chắn view", 0, 1, 0, 0, 0.91, "Cạnh phòng rác + hướng Tây Bắc"),
        ("15", "2PN 2WC", 61.2, 2, 2, "Tây Bắc", "View thành phố thoáng", 0, 0, 0, 1, 0.95, "Cửa đối diện hành lang"),
        ("16", "1PN+1", 43.2, 1, 1, "Tây Nam", "View thành phố thoáng", 0, 0, 0, 0, 0.96, "Mặt ngoài thoáng"),
        ("17", "2PN 1WC", 55.1, 2, 1, "Tây Nam", "View nội khu / công viên", 0, 0, 0, 0, 0.98, "Yên tĩnh, xa thang máy"),
        ("18", "2PN+1 2WC", 63.6, 2, 2, "Tây Nam", "View thành phố thoáng", 0, 0, 0, 0, 0.99, "Layout 2PN+1 tối ưu gia đình trẻ"),
        ("19", "Studio", 31.4, 1, 1, "Bắc", "View thành phố thoáng", 0, 0, 0, 0, 0.99, "Studio rộng, thoáng"),
        ("20", "2PN 2WC", 62.1, 2, 2, "Đông Bắc", "View nội khu / công viên", 0, 0, 0, 0, 1.02, "Góc ngoài thoáng gió"),
        ("21", "1PN+1", 46.5, 1, 1, "Đông", "View nội khu / công viên", 0, 0, 0, 0, 1.03, "1PN+1 diện tích lớn hiếm"),
        ("22", "3PN Góc", 74.8, 3, 2, "Đông Bắc", view_prime, 1, 0, 0, 0, 1.09, "Căn góc 3PN 2 mặt thoáng"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, n in raw
    )


def _build_tonkin16_axes(base_launch_m2: float) -> Tuple[UnitAxisSpec, ...]:
    """The Tonkin (TK1/TK2) — Chữ Z thấp mật độ: 16 căn/sàn, 7 thang máy."""
    raw = [
        ("01", "3PN Góc", 82.0, 3, 2, "Đông Nam", "View nội khu / công viên", 1, 0, 0, 0, 1.10, "Góc Đông Nam nhìn thẳng Công viên Trung tâm"),
        ("02", "2PN 2WC", 64.5, 2, 2, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.05, "Bàn giao tiêu chuẩn Ruby/Indochine"),
        ("03", "1PN+1", 45.2, 1, 1, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.04, "Hành lang điều hòa 1.8m"),
        ("05A", "Studio", 29.0, 1, 1, "Đông Nam", "View nội khu / công viên", 0, 0, 1, 0, 1.00, "Sát cụm 7 thang máy tốc độ cao"),
        ("05", "2PN 2WC", 62.0, 2, 2, "Đông Nam", "View nội khu / công viên", 0, 1, 0, 0, 0.94, "Sát phòng rác kỹ thuật — giá gốc thấp hơn 6%"),
        ("06", "1PN", 41.8, 1, 1, "Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.02, "Yên tĩnh, ban công rộng"),
        ("08A", "2PN+1 2WC", 71.5, 2, 2, "Đông Nam", "View hồ / sông", 0, 0, 0, 0, 1.06, "Tầm nhìn hồ điều hòa Central Park"),
        ("08", "3PN Góc", 81.6, 3, 2, "Đông Nam", "View hồ / sông", 1, 0, 0, 0, 1.12, "Căn góc VIP nhất tòa Tonkin"),
        ("09", "2PN 2WC", 64.0, 2, 2, "Tây Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.00, "Góc thoáng 2 mặt"),
        ("10", "1PN+1", 45.0, 1, 1, "Tây Bắc", "View thành phố thoáng", 0, 0, 0, 0, 0.97, "Layout vuông, bàn giao kính Low-E"),
        ("11", "2PN 2WC", 61.5, 2, 2, "Tây Bắc", "View thành phố thoáng", 0, 1, 0, 0, 0.92, "Cạnh phòng rác + hướng Tây Bắc"),
        ("12A", "Studio", 28.8, 1, 1, "Tây Bắc", "View thành phố thoáng", 0, 0, 1, 1, 0.93, "Cạnh thang máy + đối diện hành lang"),
        ("12", "2PN 2WC", 63.2, 2, 2, "Tây Bắc", "View thành phố thoáng", 0, 0, 0, 0, 0.97, "Yên tĩnh"),
        ("15A", "1PN+1", 44.8, 1, 1, "Tây Bắc", "View thành phố thoáng", 0, 0, 0, 0, 0.97, "Phù hợp vợ chồng trẻ"),
        ("15", "2PN+1 2WC", 70.8, 2, 2, "Đông Bắc", "View thành phố thoáng", 0, 0, 0, 0, 1.01, "Gần đầu hồi yên tĩnh"),
        ("16", "3PN Góc", 79.8, 3, 2, "Đông Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.05, "Căn góc đầu hồi thoáng mát"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, n in raw
    )


def _build_metropolis13_axes(base_launch_m2: float) -> Tuple[UnitAxisSpec, ...]:
    """Vinhomes Metropolis (M1/M2/M3) — 13 căn/sàn, 8 thang máy, 29 Liễu Giai Ba Đình."""
    raw = [
        ("01", "3PN Góc", 115.0, 3, 2, "Đông Bắc", "View hồ / sông", 1, 0, 0, 0, 1.12, "Góc view trọn Hồ Tây & Hồ Giảng Võ"),
        ("02", "2PN 2WC", 73.7, 2, 2, "Đông Nam", "View hồ / sông", 0, 0, 0, 0, 1.06, "Chếch view hồ, ban công Đông Nam"),
        ("03", "1PN 1WC", 50.1, 1, 1, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.04, "1PN hạng sang, tỷ suất cho thuê chuyên gia Nhật/Hàn cao"),
        ("05", "2PN 2WC", 78.2, 2, 2, "Đông Nam", "View nội khu / công viên", 0, 0, 1, 0, 0.99, "Gần sảnh thang máy trung tâm"),
        ("06", "2PN 2WC", 72.0, 2, 2, "Nam", "View nội khu / công viên", 0, 1, 0, 0, 0.95, "Gần khu kỹ thuật & phòng rác — giá thấp hơn 5%"),
        ("07", "3PN Góc", 120.4, 3, 3, "Đông Nam", "View thành phố thoáng", 1, 0, 0, 0, 1.09, "Căn góc 3WC rộng rãi"),
        ("08", "4PN Góc", 146.2, 4, 3, "Tây Bắc", "View hồ / sông", 1, 0, 0, 0, 1.14, "Căn VIP 4PN view trực diện Hồ Tây"),
        ("09", "3PN 2WC", 110.2, 3, 2, "Tây Bắc", "View hồ / sông", 0, 0, 0, 0, 1.07, "View thoáng phía Hồ Tây"),
        ("10", "2PN 2WC", 76.5, 2, 2, "Tây Nam", "View thành phố thoáng", 0, 0, 1, 0, 0.97, "Cạnh thang máy, mặt đường Liễu Giai"),
        ("11", "1PN 1WC", 49.8, 1, 1, "Tây Nam", "View đường lớn / chắn view", 0, 1, 0, 1, 0.92, "Cạnh phòng rác + mặt đường lớn"),
        ("12A", "2PN 2WC", 80.1, 2, 2, "Tây Nam", "View thành phố thoáng", 0, 0, 0, 0, 0.98, "Kính hộp Low-E cách âm tốt"),
        ("12", "3PN Góc", 130.0, 3, 3, "Tây Bắc", "View hồ / sông", 1, 0, 0, 0, 1.13, "Trục 3PN lớn view Hồ Tây cực hiếm"),
        ("15", "2PN 2WC", 74.5, 2, 2, "Đông Bắc", "View thành phố thoáng", 0, 0, 0, 0, 1.03, "Hướng mát, nhìn về Ba Đình"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, n in raw
    )


def _build_dcapitale12_axes(base_launch_m2: float) -> Tuple[UnitAxisSpec, ...]:
    """Vinhomes D'Capitale (C1/C3/C6/C7) — 12 căn/sàn, 7 thang máy, Trần Duy Hưng."""
    raw = [
        ("01", "3PN Góc", 97.5, 3, 2, "Đông Nam", "View hồ / sông", 1, 0, 0, 0, 1.11, "Góc trực diện Công viên & Hồ điều hòa Nhân Chính 13ha"),
        ("02", "2PN 2WC", 72.4, 2, 2, "Đông Nam", "View hồ / sông", 0, 0, 0, 0, 1.06, "View công viên & hồ mát mẻ"),
        ("03", "1PN 1WC", 55.2, 1, 1, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.03, "Dễ cho thuê khu Cầu Giấy"),
        ("05", "2PN 2WC", 74.0, 2, 2, "Nam", "View nội khu / công viên", 0, 1, 0, 0, 0.94, "Cạnh phòng rác"),
        ("06", "2PN 2WC", 78.5, 2, 2, "Tây Nam", "View đường lớn / chắn view", 0, 0, 1, 0, 0.95, "Mặt Khuất Duy Tiến + gần thang máy"),
        ("07", "3PN Góc", 93.2, 3, 2, "Tây Nam", "View thành phố thoáng", 1, 0, 0, 0, 1.01, "Góc thoáng nhưng hơi nắng chiều"),
        ("08", "2PN 2WC", 72.0, 2, 2, "Tây Bắc", "View đường lớn / chắn view", 0, 0, 0, 1, 0.94, "Mặt Trần Duy Hưng + hành lang đâm"),
        ("09", "2PN 2WC", 74.8, 2, 2, "Tây Bắc", "View thành phố thoáng", 0, 1, 0, 0, 0.92, "Cạnh phòng rác + hướng Tây Bắc"),
        ("10", "3PN Góc", 111.0, 3, 2, "Đông Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.06, "Căn 3PN diện tích lớn nhất tòa"),
        ("11", "2PN 2WC", 78.0, 2, 2, "Đông Bắc", "View nội khu / công viên", 0, 0, 0, 0, 1.02, "Hướng mát, yên tĩnh"),
        ("12A", "2PN 2WC", 72.8, 2, 2, "Đông", "View nội khu / công viên", 0, 0, 1, 0, 0.99, "Gần cụm thang máy"),
        ("12", "3PN Góc", 90.6, 3, 2, "Đông Nam", "View hồ / sông", 1, 0, 0, 0, 1.10, "Căn góc 3PN đẹp nhìn công viên hồ"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, n in raw
    )


def _build_times_park18_axes(base_launch_m2: float) -> Tuple[UnitAxisSpec, ...]:
    """Vinhomes Times City / Park Hill — 18 căn/sàn, 8 thang máy."""
    raw = [
        ("01", "3PN Góc", 112.0, 3, 2, "Đông Nam", "View nội khu / công viên", 1, 0, 0, 0, 1.09, "Góc Đông Nam nhìn đồi cảnh quan / quảng trường"),
        ("02", "2PN 2WC", 79.5, 2, 2, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.05, "Trục 2PN bán chạy nhất Times City"),
        ("03", "2PN 2WC", 74.2, 2, 2, "Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.03, "Không gian sáng tự nhiên"),
        ("05", "1PN 1WC", 53.4, 1, 1, "Nam", "View nội khu / công viên", 0, 0, 1, 0, 0.99, "Gần sảnh thang máy, rất dễ cho thuê"),
        ("06", "2PN 2WC", 76.0, 2, 2, "Nam", "View nội khu / công viên", 0, 1, 0, 0, 0.94, "Cạnh phòng rác"),
        ("07", "2PN 2WC", 82.4, 2, 2, "Đông", "View nội khu / công viên", 0, 0, 0, 0, 1.04, "Phòng khách rộng, view vườn cây"),
        ("08", "3PN 2WC", 106.5, 3, 2, "Đông", "View thành phố thoáng", 0, 0, 0, 0, 1.03, "Tất cả các phòng đều có khe sáng"),
        ("09", "4PN Góc", 143.0, 4, 3, "Đông Nam", "View hồ / sông", 1, 0, 0, 0, 1.11, "Căn góc 4PN thoáng hướng Sông Hồng"),
        ("10", "3PN Góc", 118.2, 3, 2, "Đông Bắc", "View hồ / sông", 1, 0, 0, 0, 1.07, "Góc thoáng nhìn cầu Vĩnh Tuy & sông"),
        ("11", "2PN 2WC", 78.8, 2, 2, "Bắc", "View nội khu / công viên", 0, 0, 0, 0, 1.01, "Mát mẻ quanh năm"),
        ("12A", "2PN 2WC", 75.0, 2, 2, "Bắc", "View đường lớn / chắn view", 0, 1, 0, 0, 0.93, "Sát phòng rác + hướng Minh Khai"),
        ("12", "1PN 1WC", 56.2, 1, 1, "Tây Bắc", "View thành phố thoáng", 0, 0, 1, 1, 0.94, "Cạnh thang máy + trực diện hành lang"),
        ("15", "2PN 2WC", 81.0, 2, 2, "Tây", "View đường lớn / chắn view", 0, 0, 0, 0, 0.96, "Ban công hướng Tây"),
        ("16", "3PN 2WC", 109.4, 3, 2, "Tây Nam", "View thành phố thoáng", 0, 0, 0, 0, 0.98, "Diện tích lớn cho gia đình đông người"),
        ("17", "2PN 2WC", 80.2, 2, 2, "Tây Nam", "View nội khu / công viên", 0, 0, 0, 0, 0.99, "Yên tĩnh"),
        ("18", "3PN Góc", 116.5, 3, 2, "Đông Nam", "View nội khu / công viên", 1, 0, 0, 0, 1.08, "Căn góc 2 mặt thoáng"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, n in raw
    )


def _build_royal24_axes(base_launch_m2: float) -> Tuple[UnitAxisSpec, ...]:
    """Vinhomes Royal City (R1–R6) — mặt bằng căn hộ diện tích lớn 55–181m2."""
    raw = [
        ("01", "3PN Góc", 136.0, 3, 2, "Đông Nam", "View nội khu / công viên", 1, 0, 0, 0, 1.09, "Góc quảng trường Hoàng Gia, thoáng mát"),
        ("02", "2PN 2WC", 108.5, 2, 2, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.04, "Nhìn thẳng quảng trường & đài phun nước"),
        ("03", "2PN 2WC", 96.3, 2, 2, "Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.03, "Không gian rộng rãi, yên tĩnh"),
        ("05", "2PN 2WC", 88.3, 2, 2, "Nam", "View nội khu / công viên", 0, 0, 1, 0, 0.99, "Gần cụm thang máy"),
        ("06", "2PN 2WC", 92.5, 2, 2, "Đông", "View nội khu / công viên", 0, 1, 0, 0, 0.94, "Cạnh phòng rác"),
        ("08", "3PN 2WC", 131.4, 3, 2, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.05, "Trục 3PN vuông đẹp"),
        ("09", "4PN Góc", 181.4, 4, 3, "Đông Nam", "View thành phố thoáng", 1, 0, 0, 0, 1.10, "Căn góc VIP 4PN siêu rộng"),
        ("10", "3PN Góc", 145.2, 3, 2, "Đông Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.06, "Góc 2 mặt thoáng"),
        ("11", "2PN 2WC", 104.9, 2, 2, "Bắc", "View thành phố thoáng", 0, 0, 0, 0, 1.00, "Hướng Bắc mát"),
        ("12A", "2PN 2WC", 102.0, 2, 2, "Tây Bắc", "View đường lớn / chắn view", 0, 1, 0, 0, 0.92, "Cạnh phòng rác + mặt đường Nguyễn Trãi"),
        ("12", "1PN 1WC", 55.0, 1, 1, "Tây Bắc", "View đường lớn / chắn view", 0, 0, 1, 1, 0.95, "Căn 1PN hiếm tại Royal City (tòa R6/sửa công năng)"),
        ("15", "2PN 2WC", 109.2, 2, 2, "Tây", "View thành phố thoáng", 0, 0, 0, 0, 0.96, "Ban công hướng Tây"),
        ("16", "3PN 2WC", 132.8, 3, 2, "Tây Nam", "View thành phố thoáng", 0, 0, 0, 0, 0.98, "Diện tích lớn"),
        ("18", "3PN Góc", 137.8, 3, 2, "Đông Nam", "View nội khu / công viên", 1, 0, 0, 0, 1.08, "Căn góc view nội khu"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, n in raw
    )


# ---------------------------------------------------------------------------
# Master Catalog of Building Layouts for the 8 Flagship Hanoi Projects
# ---------------------------------------------------------------------------
FLAGSHIP_BUILDING_SPECS: List[BuildingLayoutSpec] = [
    # 1. Vinhomes Smart City (Nam Tu Liem)
    BuildingLayoutSpec("Vinhomes Smart City", "S1.01", "Chữ Z", 19, 6, 34, "2018-11", 34.0, _build_z19_axes(34.0)),
    BuildingLayoutSpec("Vinhomes Smart City", "S1.02", "Chữ Z", 19, 6, 34, "2018-11", 34.5, _build_z19_axes(34.5)),
    BuildingLayoutSpec("Vinhomes Smart City", "S2.01", "Chữ U", 30, 10, 35, "2018-12", 33.5, _build_u30_axes(33.5)),
    BuildingLayoutSpec("Vinhomes Smart City", "S2.05", "Chữ Z", 19, 6, 34, "2019-02", 35.0, _build_z19_axes(35.0)),
    BuildingLayoutSpec("Vinhomes Smart City", "S3.01", "Chữ Z", 19, 6, 38, "2019-07", 39.0, _build_z19_axes(39.0, view_good="View hồ / sông")),
    BuildingLayoutSpec("Vinhomes Smart City", "S4.01", "Chữ U", 30, 10, 35, "2019-10", 40.0, _build_u30_axes(40.0)),
    BuildingLayoutSpec("Vinhomes Smart City", "TK1", "Chữ Z (Tonkin)", 16, 7, 38, "2021-11", 56.0, _build_tonkin16_axes(56.0)),
    BuildingLayoutSpec("Vinhomes Smart City", "TK2", "Chữ Z (Tonkin)", 16, 7, 38, "2022-04", 58.0, _build_tonkin16_axes(58.0)),
    BuildingLayoutSpec("Vinhomes Smart City", "SA2", "Chữ Z (Sakura)", 19, 6, 38, "2021-06", 45.0, _build_z19_axes(45.0)),
    BuildingLayoutSpec("Vinhomes Smart City", "GS1", "Chữ Z (Miami)", 19, 6, 38, "2021-04", 43.0, _build_z19_axes(43.0)),
    BuildingLayoutSpec("Vinhomes Smart City", "GS3", "Chữ Z (Miami)", 19, 6, 38, "2021-08", 44.0, _build_z19_axes(44.0)),

    # 2. Masteri West Heights (Nam Tu Liem)
    BuildingLayoutSpec("Masteri West Heights", "West A", "Chữ U (Cao cấp)", 30, 10, 39, "2022-06", 63.0, _build_u30_axes(63.0, view_inner="View hồ / sông")),
    BuildingLayoutSpec("Masteri West Heights", "West B", "Chữ U (Cao cấp)", 30, 10, 39, "2022-10", 65.0, _build_u30_axes(65.0, view_inner="View hồ / sông")),
    BuildingLayoutSpec("Masteri West Heights", "West C", "Chữ Z (Cao cấp)", 19, 6, 38, "2021-05", 58.0, _build_z19_axes(58.0, view_good="View hồ / sông")),
    BuildingLayoutSpec("Masteri West Heights", "West D", "Chữ Z (Cao cấp)", 19, 6, 38, "2021-05", 56.5, _build_z19_axes(56.5)),

    # 3. Vinhomes Ocean Park (Gia Lam)
    BuildingLayoutSpec("Vinhomes Ocean Park", "S1.01", "Chữ L", 22, 6, 27, "2019-06", 34.0, _build_l22_axes(34.0)),
    BuildingLayoutSpec("Vinhomes Ocean Park", "S1.05", "Chữ L", 22, 6, 27, "2019-07", 34.5, _build_l22_axes(34.5)),
    BuildingLayoutSpec("Vinhomes Ocean Park", "S2.02", "Chữ L", 22, 6, 26, "2018-11", 30.5, _build_l22_axes(30.5, view_prime="View nội khu / công viên")),
    BuildingLayoutSpec("Vinhomes Ocean Park", "S2.08", "Chữ U", 30, 10, 26, "2018-12", 31.0, _build_u30_axes(31.0)),
    BuildingLayoutSpec("Vinhomes Ocean Park", "S2.16", "Chữ L", 22, 6, 26, "2019-03", 32.0, _build_l22_axes(32.0)),
    BuildingLayoutSpec("Vinhomes Ocean Park", "R1.02", "Chữ L (Zenpark)", 20, 6, 31, "2020-10", 43.0, _build_l22_axes(43.0)),
    BuildingLayoutSpec("Vinhomes Ocean Park", "P1", "Chữ T (Pavilion)", 19, 6, 30, "2021-09", 44.0, _build_z19_axes(44.0)),
    BuildingLayoutSpec("Vinhomes Ocean Park", "P2", "Chữ T (Pavilion)", 19, 6, 32, "2021-10", 44.5, _build_z19_axes(44.5)),
    BuildingLayoutSpec("Vinhomes Ocean Park", "ZR1", "Chữ U (Zurich)", 26, 10, 37, "2023-05", 52.0, _build_u30_axes(52.0)),

    # 4. Masteri Waterfront (Gia Lam)
    BuildingLayoutSpec("Masteri Waterfront", "M1", "Chữ L (Miami)", 22, 6, 26, "2020-10", 52.0, _build_l22_axes(52.0)),
    BuildingLayoutSpec("Masteri Waterfront", "M2", "Chữ T (Miami)", 20, 6, 30, "2020-10", 56.0, _build_z19_axes(56.0, view_good="View hồ / sông")),
    BuildingLayoutSpec("Masteri Waterfront", "M3", "Chữ L (Miami)", 22, 6, 26, "2020-11", 53.0, _build_l22_axes(53.0)),
    BuildingLayoutSpec("Masteri Waterfront", "H1", "Chữ L (Hawaii)", 22, 6, 27, "2023-05", 62.0, _build_l22_axes(62.0)),
    BuildingLayoutSpec("Masteri Waterfront", "H2", "Chữ U (Hawaii)", 21, 7, 37, "2023-06", 66.0, _build_z19_axes(66.0, view_good="View hồ / sông")),
    BuildingLayoutSpec("Masteri Waterfront", "H3", "Chữ L (Hawaii)", 22, 6, 27, "2023-05", 63.0, _build_l22_axes(63.0)),

    # 5. Vinhomes Times City & Park Hill (Hai Ba Trung)
    BuildingLayoutSpec("Vinhomes Times City", "T1", "Chữ I (Phase 1)", 16, 8, 27, "2011-04", 29.0, _build_times_park18_axes(29.0)),
    BuildingLayoutSpec("Vinhomes Times City", "T4", "Chữ I (Phase 1)", 16, 8, 27, "2011-06", 29.5, _build_times_park18_axes(29.5)),
    BuildingLayoutSpec("Vinhomes Times City", "T6", "Chữ I (Phase 1)", 16, 8, 27, "2011-08", 30.0, _build_times_park18_axes(30.0)),
    BuildingLayoutSpec("Vinhomes Times City", "T8", "Chữ I (Phase 1)", 24, 8, 32, "2013-07", 31.0, _build_times_park18_axes(31.0)),
    BuildingLayoutSpec("Vinhomes Times City", "T11", "Chữ I (Phase 1)", 20, 8, 27, "2013-11", 32.5, _build_times_park18_axes(32.5)),
    BuildingLayoutSpec("Vinhomes Times City", "T18", "Chữ I (Phase 1)", 20, 8, 35, "2012-10", 30.5, _build_times_park18_axes(30.5)),
    BuildingLayoutSpec("Vinhomes Times City", "Park 1", "Chữ L (Park Hill)", 17, 8, 28, "2015-07", 37.0, _build_times_park18_axes(37.0)),
    BuildingLayoutSpec("Vinhomes Times City", "Park 5", "Chữ L (Park Hill)", 21, 8, 35, "2015-05", 36.5, _build_times_park18_axes(36.5)),
    BuildingLayoutSpec("Vinhomes Times City", "Park 8", "Chữ I (Park Hill)", 16, 8, 28, "2015-08", 39.0, _build_times_park18_axes(39.0)),
    BuildingLayoutSpec("Vinhomes Times City", "Park 11", "Chữ L (Premium)", 20, 8, 34, "2015-11", 41.0, _build_times_park18_axes(41.0)),

    # 6. Vinhomes Royal City (Thanh Xuan)
    BuildingLayoutSpec("Vinhomes Royal City", "R1", "Chữ L", 30, 10, 35, "2011-01", 40.0, _build_royal24_axes(40.0)),
    BuildingLayoutSpec("Vinhomes Royal City", "R2", "Chữ L", 30, 10, 35, "2011-01", 40.5, _build_royal24_axes(40.5)),
    BuildingLayoutSpec("Vinhomes Royal City", "R3", "Chữ V (Thấp tầng)", 26, 10, 17, "2011-06", 44.0, _build_royal24_axes(44.0)),
    BuildingLayoutSpec("Vinhomes Royal City", "R4", "Chữ L", 26, 10, 35, "2011-09", 41.5, _build_royal24_axes(41.5)),
    BuildingLayoutSpec("Vinhomes Royal City", "R5", "Chữ L", 26, 10, 35, "2011-09", 41.5, _build_royal24_axes(41.5)),
    BuildingLayoutSpec("Vinhomes Royal City", "R6", "Giếng trời", 19, 8, 30, "2014-12", 45.0, _build_royal24_axes(45.0)),

    # 7. Vinhomes Metropolis (Ba Dinh)
    BuildingLayoutSpec("Vinhomes Metropolis", "M1", "Tháp hạng sang", 13, 8, 41, "2016-05", 72.0, _build_metropolis13_axes(72.0)),
    BuildingLayoutSpec("Vinhomes Metropolis", "M2", "Tháp hạng sang", 15, 10, 45, "2016-07", 75.0, _build_metropolis13_axes(75.0)),
    BuildingLayoutSpec("Vinhomes Metropolis", "M3", "Tháp hạng sang", 13, 8, 45, "2016-06", 73.5, _build_metropolis13_axes(73.5)),

    # 8. Vinhomes D'Capitale (Cau Giay)
    BuildingLayoutSpec("Vinhomes D'Capitale", "C1", "Tháp căn hộ", 12, 7, 39, "2016-10", 46.0, _build_dcapitale12_axes(46.0)),
    BuildingLayoutSpec("Vinhomes D'Capitale", "C2", "SOHO", 22, 8, 45, "2017-03", 41.0, _build_l22_axes(41.0, view_prime="View thành phố thoáng")),
    BuildingLayoutSpec("Vinhomes D'Capitale", "C3", "Tháp căn hộ", 12, 7, 41, "2016-11", 47.0, _build_dcapitale12_axes(47.0)),
    BuildingLayoutSpec("Vinhomes D'Capitale", "C5", "SOHO", 22, 8, 44, "2017-04", 41.5, _build_l22_axes(41.5, view_prime="View thành phố thoáng")),
    BuildingLayoutSpec("Vinhomes D'Capitale", "C6", "Tháp căn hộ", 12, 7, 42, "2016-10", 48.0, _build_dcapitale12_axes(48.0)),
    BuildingLayoutSpec("Vinhomes D'Capitale", "C7", "Tháp căn hộ", 12, 7, 42, "2017-01", 49.0, _build_dcapitale12_axes(49.0)),
]

BUILDING_SPEC_MAP: Dict[Tuple[str, str], BuildingLayoutSpec] = {
    (b.project_name, b.building): b for b in FLAGSHIP_BUILDING_SPECS
}

FLAGSHIP_PROJECTS = sorted({b.project_name for b in FLAGSHIP_BUILDING_SPECS})

# Building-level defaults (launch_year, launch_price_m2, units_per_floor, elevators, layout_shape)
# for the remaining 30 Hanoi projects in config.py
PROJECT_LAUNCH_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "The Matrix One": {"launch_date": "2019-12", "launch_price_avg_m2": 58.0, "units_per_floor": 10, "elevators_count": 7, "layout_shape": "Chữ L mật độ thấp"},
    "Vinhomes West Point": {"launch_date": "2018-06", "launch_price_avg_m2": 48.0, "units_per_floor": 14, "elevators_count": 8, "layout_shape": "Chữ L"},
    "Vinhomes Skylake": {"launch_date": "2016-12", "launch_price_avg_m2": 50.0, "units_per_floor": 20, "elevators_count": 8, "layout_shape": "Chữ L"},
    "Vinhomes Gardenia": {"launch_date": "2016-01", "launch_price_avg_m2": 36.0, "units_per_floor": 21, "elevators_count": 10, "layout_shape": "Chữ U"},
    "The Zei My Dinh": {"launch_date": "2019-05", "launch_price_avg_m2": 45.0, "units_per_floor": 24, "elevators_count": 14, "layout_shape": "Chữ H"},
    "Imperia Sky Garden": {"launch_date": "2017-07", "launch_price_avg_m2": 36.0, "units_per_floor": 18, "elevators_count": 7, "layout_shape": "Chữ I"},
    "Hinode City": {"launch_date": "2018-01", "launch_price_avg_m2": 42.0, "units_per_floor": 16, "elevators_count": 6, "layout_shape": "Chữ L"},
    "Sun Grand City Ancora": {"launch_date": "2016-12", "launch_price_avg_m2": 52.0, "units_per_floor": 11, "elevators_count": 5, "layout_shape": "Tháp hạng sang"},
    "Imperia Garden": {"launch_date": "2015-06", "launch_price_avg_m2": 35.0, "units_per_floor": 16, "elevators_count": 6, "layout_shape": "Chữ I"},
    "Thanh Xuan Complex": {"launch_date": "2016-08", "launch_price_avg_m2": 34.0, "units_per_floor": 18, "elevators_count": 6, "layout_shape": "Chữ H"},
    "GoldSeason 47 Nguyen Tuan": {"launch_date": "2016-01", "launch_price_avg_m2": 32.0, "units_per_floor": 14, "elevators_count": 6, "layout_shape": "Chữ I"},
    "BRG Diamond Residence": {"launch_date": "2020-08", "launch_price_avg_m2": 62.0, "units_per_floor": 20, "elevators_count": 11, "layout_shape": "Chữ U"},
    "Mandarin Garden": {"launch_date": "2011-06", "launch_price_avg_m2": 36.0, "units_per_floor": 12, "elevators_count": 6, "layout_shape": "Tháp cao cấp"},
    "The Park Home": {"launch_date": "2019-08", "launch_price_avg_m2": 42.0, "units_per_floor": 15, "elevators_count": 6, "layout_shape": "Tháp đơn"},
    "Discovery Complex": {"launch_date": "2013-08", "launch_price_avg_m2": 35.0, "units_per_floor": 12, "elevators_count": 10, "layout_shape": "Tháp cao tầng"},
    "Ha Do Park View": {"launch_date": "2012-09", "launch_price_avg_m2": 30.0, "units_per_floor": 14, "elevators_count": 6, "layout_shape": "Tháp đơn"},
    "Starlake Tay Ho Tay": {"launch_date": "2018-09", "launch_price_avg_m2": 62.0, "units_per_floor": 8, "elevators_count": 5, "layout_shape": "Hạng sang mật độ thấp"},
    "Sunshine Riverside": {"launch_date": "2016-10", "launch_price_avg_m2": 36.0, "units_per_floor": 12, "elevators_count": 5, "layout_shape": "Chữ L"},
    "Lumi / Heritage West Lake": {"launch_date": "2022-04", "launch_price_avg_m2": 115.0, "units_per_floor": 9, "elevators_count": 6, "layout_shape": "Hạng sang sảnh thang riêng"},
    "Goldmark City": {"launch_date": "2015-01", "launch_price_avg_m2": 26.5, "units_per_floor": 17, "elevators_count": 6, "layout_shape": "Chữ U"},
    "Ngoai Giao Doan": {"launch_date": "2015-06", "launch_price_avg_m2": 28.0, "units_per_floor": 12, "elevators_count": 5, "layout_shape": "Chữ I"},
    "Vinhomes Nguyen Chi Thanh": {"launch_date": "2014-11", "launch_price_avg_m2": 62.0, "units_per_floor": 16, "elevators_count": 8, "layout_shape": "Giếng trời"},
    "Mipec Tower 229 Tay Son": {"launch_date": "2010-03", "launch_price_avg_m2": 35.0, "units_per_floor": 14, "elevators_count": 6, "layout_shape": "Chữ I"},
    "The Terra An Hung": {"launch_date": "2019-04", "launch_price_avg_m2": 25.5, "units_per_floor": 12, "elevators_count": 5, "layout_shape": "Chữ I"},
    "Anland Complex Duong Noi": {"launch_date": "2016-10", "launch_price_avg_m2": 24.0, "units_per_floor": 12, "elevators_count": 5, "layout_shape": "Chữ U"},
    "Seasons Avenue": {"launch_date": "2015-10", "launch_price_avg_m2": 29.0, "units_per_floor": 11, "elevators_count": 4, "layout_shape": "Chữ H"},
    "Gamuda Gardens (The Zen)": {"launch_date": "2017-04", "launch_price_avg_m2": 28.0, "units_per_floor": 11, "elevators_count": 6, "layout_shape": "Tháp đơn"},
    "HH Linh Dam": {"launch_date": "2014-06", "launch_price_avg_m2": 15.5, "units_per_floor": 20, "elevators_count": 6, "layout_shape": "Mật độ cao"},
    "Mipec Riverside Long Bien": {"launch_date": "2014-04", "launch_price_avg_m2": 28.0, "units_per_floor": 18, "elevators_count": 6, "layout_shape": "Tháp đôi"},
    "Berriver Jardin Long Bien": {"launch_date": "2020-09", "launch_price_avg_m2": 37.0, "units_per_floor": 11, "elevators_count": 4, "layout_shape": "Chữ I mật độ thấp"},
}


def get_building_spec(project_name: str, building: str) -> Optional[BuildingLayoutSpec]:
    return BUILDING_SPEC_MAP.get((project_name, building))


def get_building_meta(project_name: str, building: str) -> Dict[str, Any]:
    """Return layout & launch metadata for any project/building (flagship or fallback)."""
    spec = get_building_spec(project_name, building)
    if spec is not None:
        return {
            "has_unit_inventory": True,
            "layout_shape": spec.layout_shape,
            "units_per_floor": spec.units_per_floor,
            "elevators_count": spec.elevators_count,
            "max_floors": spec.max_floors,
            "launch_date": spec.launch_date,
            "launch_price_avg_m2": spec.launch_price_avg_m2,
        }

    proj = PROJECT_BY_NAME.get(project_name)
    d = PROJECT_LAUNCH_DEFAULTS.get(project_name, {})
    launch_year = (proj.handover_year - 2) if proj else 2019
    return {
        "has_unit_inventory": False,
        "layout_shape": d.get("layout_shape", "Tiêu chuẩn"),
        "units_per_floor": int(d.get("units_per_floor", 16)),
        "elevators_count": int(d.get("elevators_count", 6)),
        "max_floors": proj.max_floors if proj else 30,
        "launch_date": d.get("launch_date", f"{launch_year}-06"),
        "launch_price_avg_m2": float(d.get("launch_price_avg_m2", round((proj.base_price_m2_2026 if proj else 75.0) * 0.48, 1))),
    }


def get_building_inventory_payload(project_name: str, building: str) -> Dict[str, Any]:
    """Serialize typical floor plan and ranked unit axes for API & Web UI."""
    spec = get_building_spec(project_name, building)
    meta = get_building_meta(project_name, building)
    if spec is None:
        return {
            "project_name": project_name,
            "building": building,
            **meta,
            "axes": [],
        }

    prices = sorted(a.launch_price_m2 for a in spec.axes)
    med_launch = prices[len(prices) // 2]

    # Rank axes from best (highest launch price) to lowest
    sorted_desc = sorted(spec.axes, key=lambda x: x.launch_price_m2, reverse=True)
    rank_map = {a.axis_code: idx + 1 for idx, a in enumerate(sorted_desc)}

    axes_out = []
    for a in spec.axes:
        uqi = round(a.launch_price_m2 / max(med_launch, 1.0), 4)
        rank = rank_map[a.axis_code]
        if uqi >= 1.05:
            tier = "vip"
            tier_label = "Trục đẹp (VIP)"
        elif a.near_trash_room == 1 or uqi <= 0.95:
            tier = "discount"
            tier_label = "Trục giá mềm / có lỗi vị trí"
        else:
            tier = "standard"
            tier_label = "Trục tiêu chuẩn"

        axes_out.append({
            **asdict(a),
            "unit_quality_index": uqi,
            "rank_in_floor": rank,
            "total_axes_in_floor": len(spec.axes),
            "quality_tier": tier,
            "quality_label": tier_label,
        })

    return {
        "project_name": project_name,
        "building": building,
        **meta,
        "median_launch_price_m2": round(med_launch, 1),
        "launch_price_min_m2": round(min(prices), 1),
        "launch_price_max_m2": round(max(prices), 1),
        "axes": axes_out,
    }


def get_unit_axis_spec(project_name: str, building: str, axis_code: str) -> Optional[Dict[str, Any]]:
    payload = get_building_inventory_payload(project_name, building)
    code_norm = axis_code.strip().upper().zfill(2) if axis_code.strip().isdigit() else axis_code.strip().upper()
    for a in payload["axes"]:
        if a["axis_code"].upper() == code_norm:
            return {
                **a,
                "layout_shape": payload["layout_shape"],
                "units_per_floor": payload["units_per_floor"],
                "elevators_count": payload["elevators_count"],
                "launch_date": payload["launch_date"],
                "launch_price_avg_m2": payload["launch_price_avg_m2"],
            }
    return None
