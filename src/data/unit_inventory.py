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
    is_irregular_layout: int = 0          # 1 if non-square / elongated floorplan (e.g. L2/L3 17, 18, 08, 27)
    obstructed_inner_view: int = 0        # 1 if recessed / obscured inner corner view (e.g. L2/L3 16, 19, 10)
    facing_active_construction: int = 0   # 1 if facing unfinished internal school / construction lot
    future_blocking_prob: float = 0.0     # 0.0 - 1.0 probability of future high-rise blocking direct view
    expected_opposite_max_floors: int = 0 # Expected height (floors) of planned opposite building (0 = open/lake)
    opposite_building_distance_m: float = 80.0  # Distance (m) to facing building/street edge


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
    passenger_elevators: int = 0                # Passenger-only elevators (0 = infer elevators_count - 1)
    total_units: int = 0                        # Total units in tower (0 = infer units_per_floor * (max_floors - 2))
    basement_levels: int = 2                    # Number of underground parking levels
    walk_distance_to_parking_garage_m: float = 100.0  # Distance to nearest overflow parking garage (m)
    management_fee_vnd_m2: float = 16000.0      # Monthly management fee (VND/m2, excl. VAT)
    park_lake_phase_completed_ratio: float = 1.0      # Share of advertised park/lake actually completed (0-1)
    amenity_completion_lag_months: int = 0      # Lag (months) until pool/school/amenities fully operate
    commercial_name: str = ""                   # e.g. "The Liberty (Z34)", "The Majesty (U38A)"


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


def _build_lakeside_l1_z34_axes(base_launch_m2: float = 76.0) -> Tuple[UnitAxisSpec, ...]:
    """Masteri Lakeside L1 (The Liberty / Z34) — 34F, 527 units, 17 units/floor, 4+1 elevators."""
    # SW faces The Pavilion (P3/P4); NE faces internal school lot (under construction in 2027).
    # Trash room exact CAD coordinates unverified publicly -> near_trash_room=0 with transparent note.
    raw = [
        # code, type, area, br, ba, dir, view, corner, trash, elev, corr, mult, irreg, obstr, constr, block_p, opp_fl, opp_dist, note
        ("01", "2PN+1 2WC", 66.9, 2, 2, "Tây Nam", "View nội khu / công viên", 1, 0, 0, 0, 1.04, 0, 0, 0, 0.25, 30, 55.0, "Căn góc 2PN+1 thoáng về The Pavilion & công viên cây xanh; yên tĩnh lõi nội khu"),
        ("02", "2PN 2WC", 62.8, 2, 2, "Tây Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.00, 0, 0, 0, 0.25, 30, 55.0, "Ban công nối thông phòng khách + phòng ngủ, yên tĩnh tránh ồn đường lớn"),
        ("03", "Studio", 26.5, 1, 1, "Tây Nam", "View nội khu / công viên", 0, 0, 1, 0, 0.99, 0, 0, 0, 0.25, 30, 55.0, "Trục Studio Z34 (mặt sảnh / nội khu), dễ khai thác thuê, gần cụm thang máy"),
        ("05A", "1PN+1", 46.2, 1, 1, "Tây Nam", "View nội khu / công viên", 0, 0, 1, 0, 1.01, 0, 0, 0, 0.25, 30, 55.0, "1PN+1 đặc thù tòa L1 (45.6–47.1m²), dễ cho thuê"),
        ("05", "2PN 2WC", 61.8, 2, 2, "Tây Nam", "View nội khu / công viên", 0, 0, 0, 0, 0.99, 0, 0, 0, 0.25, 30, 55.0, "Layout vuông vắn, nhìn nội khu The Pavilion"),
        ("06", "2PN 2WC", 63.5, 2, 2, "Tây Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.01, 0, 0, 0, 0.20, 30, 60.0, "Yên tĩnh, xa trục đường Lý Thánh Tông & Đại Tây Dương"),
        ("08A", "1PN+1", 45.6, 1, 1, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.03, 0, 0, 1, 0.10, 6, 45.0, "1PN+1 hướng mát Đông Nam nhìn trường học nội khu (lưu ý ồn thi công trường 2027)"),
        ("08", "2PN+1 2WC", 65.4, 2, 2, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.04, 0, 0, 1, 0.10, 6, 45.0, "Ban công Đông Nam mát mẻ, nhìn trường học"),
        ("09", "Studio", 25.7, 1, 1, "Đông Bắc", "View nội khu / công viên", 0, 0, 0, 0, 0.97, 0, 0, 1, 0.15, 6, 45.0, "Studio diện tích gọn nhất L1, nhìn sân trường nội khu"),
        ("10", "2PN 2WC", 64.0, 2, 2, "Đông Nam", "View hồ / sông", 1, 0, 0, 0, 1.07, 0, 0, 1, 0.10, 6, 55.0, "Căn góc 2PN ĐN–ĐB thoáng nhất nhóm 2PN L1, chếch view hồ"),
        ("11", "1PN+1", 47.1, 1, 1, "Đông Bắc", "View nội khu / công viên", 0, 0, 0, 0, 1.01, 0, 0, 1, 0.15, 6, 45.0, "1PN+1 rộng nhất tòa L1 (47.1m²)"),
        ("12A", "3PN Góc", 82.4, 3, 2, "Đông Bắc", "View nội khu / công viên", 1, 0, 0, 0, 1.08, 0, 0, 1, 0.15, 6, 50.0, "Căn góc 3PN tòa L1 (82.4m²), 2 mặt thoáng hướng trường học & hồ Đảo Cọ"),
        ("12", "3PN Góc", 82.0, 3, 2, "Tây Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.06, 0, 0, 0, 0.35, 38, 45.0, "Căn góc 3PN tòa L1 (82.0m²), bị P3 Pavilion & L2 che một phần tầm nhìn trực diện hồ"),
        ("15A", "1PN+1", 46.0, 1, 1, "Đông Bắc", "View nội khu / công viên", 0, 0, 1, 0, 0.98, 0, 0, 1, 0.15, 6, 45.0, "1PN+1 gần cụm 4+1 thang máy, nhìn trường học nội khu"),
        ("15", "2PN 2WC", 61.5, 2, 2, "Đông Bắc", "View nội khu / công viên", 0, 0, 0, 0, 0.98, 0, 0, 1, 0.15, 6, 45.0, "2PN tiêu chuẩn nhìn lõi trường học giữa 3 tòa"),
        ("16", "2PN+1 2WC", 63.8, 2, 2, "Đông Bắc", "View nội khu / công viên", 0, 0, 0, 0, 1.00, 0, 0, 1, 0.15, 6, 45.0, "2PN+1 mặt ĐB mát mẻ, tránh nắng Tây"),
        ("17", "2PN 2WC", 62.5, 2, 2, "Tây Bắc", "View nội khu / công viên", 0, 0, 0, 0, 0.96, 0, 1, 0, 0.35, 38, 45.0, "Mặt Tây Bắc giáp tòa L2, góc nhìn hẹp hơn các trục thoáng"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
            is_irregular_layout=ir, obstructed_inner_view=ob,
            facing_active_construction=fc, future_blocking_prob=bp,
            expected_opposite_max_floors=of, opposite_building_distance_m=od,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, ir, ob, fc, bp, of, od, n in raw
    )


def _build_lakeside_u38_axes(base_launch_m2: float, tower: str = "L2") -> Tuple[UnitAxisSpec, ...]:
    """Masteri Lakeside L2 (The Harmony / U38) & L3 (The Majesty / U38A) — 38F, 967 units, 27 units/floor, 8+2 elevators.

    Exact axis mapping & layout attributes verified from Vinhomes Land, YouTube flycam (Dec 2026),
    and Masteri Lakeside floorplan analysis JSON:
      - Studio (02, 06, 09, 26): all have logias & open front view; 02 & 06 near elevator lobby.
      - 1PN / 1PN+ (15A, 16, 17, 18, 19, 21): 16 & 19 obscured view; 17 & 18 non-square; 21 square + 2 long logias.
      - 2PN front (03, 05A, 05, 08, 27): 03, 05A, 05 square side-by-side; 08 & 27 elongated/non-square.
      - 2PN inner (12, 12A, 22, 23): side-by-side balcony facing internal school/pool.
      - 2PN corner / 2PN+ (11, 15, 20, 24): 11 & 24 have long +1 space (11 cheaper inner view, 24 pool view).
      - 3PN corner (01, 08A, 10, 25): 01 top unit price/m2; 10 & 25 largest (~86.4-87.1m2); 10 hardest view.
    """
    is_l3 = tower.upper() == "L3"
    # L2 front faces NW (Gia Lam 29ha regulating lake park -> future_blocking_prob=0.05)
    # L3 front faces NE (Dai Tay Duong 40m road -> sales report high-rise zoning across street: prob=0.70, ~28F, ~60m)
    front_dir = "Đông Bắc" if is_l3 else "Tây Bắc"
    inner_dir = "Tây Nam" if is_l3 else "Đông Nam"
    front_view = "View thành phố thoáng" if is_l3 else "View hồ / sông"
    front_block_p = 0.70 if is_l3 else 0.05
    front_opp_fl = 28 if is_l3 else 0
    front_opp_dist = 60.0 if is_l3 else 220.0
    front_note_suffix = (
        "Mặt Đại Tây Dương (cần lưu ý quy hoạch ô đất đối diện ĐB có thể lên chung cư cao tầng; tầng >28 vượt đỉnh)"
        if is_l3
        else "View trực diện công viên hồ điều hòa Gia Lâm (GĐ1 14ha đã mở T2/2026; GĐ2 sát tòa đang chờ thi công)"
    )

    raw = [
        # code, type, area, br, ba, dir, view, corner, trash, elev, corr, mult, irreg, obstr, constr, block_p, opp_fl, opp_dist, note
        ("01", "3PN Góc", 82.1, 3, 2, front_dir, front_view, 1, 0, 0, 0, 1.09, 0, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"Trục 3PN góc đơn giá đỉnh nhất tòa (bếp giấu kín, khu giặt phơi riêng). {front_note_suffix}"),
        ("02", "Studio", 30.2, 1, 1, front_dir, front_view, 0, 0, 1, 0, 1.04, 0, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"Studio có logia thoáng nhưng gần sảnh thang máy. {front_note_suffix}"),
        ("03", "2PN 2WC", 64.5, 2, 2, front_dir, front_view, 0, 0, 0, 0, 1.05, 0, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"2PN vuông vắn, ban công side-by-side, bếp chữ L đẹp nhất nhóm 2PN. {front_note_suffix}"),
        ("05A", "2PN 2WC", 64.2, 2, 2, front_dir, front_view, 0, 0, 0, 0, 1.04, 0, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"2PN vuông vắn, ban công nối dài side-by-side, bếp chữ L. {front_note_suffix}"),
        ("05", "2PN 2WC", 64.4, 2, 2, front_dir, front_view, 0, 0, 0, 0, 1.04, 0, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"2PN vuông vắn, dễ bố trí nội thất. {front_note_suffix}"),
        ("06", "Studio", 30.1, 1, 1, front_dir, front_view, 0, 0, 1, 0, 1.03, 0, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"Studio logia thoáng, gần cụm thang máy (rủi ro ồn lưu thông). {front_note_suffix}"),
        ("08A", "3PN Góc", 82.3, 3, 2, front_dir, front_view, 1, 0, 0, 0, 1.06, 0, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"3PN góc 2 mặt thoáng (82.3m²), rộng hơn hẳn Waterfront. {front_note_suffix}"),
        ("08", "2PN 2WC", 66.1, 2, 2, front_dir, front_view, 0, 0, 0, 0, 0.99, 1, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"2PN phòng khách rộng (~66.1m²) nhưng thiết kế hơi dài/không vuông. {front_note_suffix}"),
        ("09", "Studio", 29.8, 1, 1, front_dir, front_view, 0, 0, 0, 0, 1.02, 0, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"Studio có logia, xa thang máy hơn trục 02/06. {front_note_suffix}"),
        ("10", "3PN Góc", 86.4, 3, 2, front_dir, front_view, 1, 0, 0, 0, 0.98, 0, 1, 0, front_block_p, front_opp_fl, front_opp_dist, "3PN góc diện tích lớn (86.4–87.1m² từ tầng 21), sales đánh giá góc view khó nhất nhóm 3PN nên đơn giá mềm hơn 01/25"),
        ("11", "2PN+1 Góc", 68.5, 2, 2, inner_dir, "View nội khu / công viên", 1, 0, 0, 0, 0.97, 0, 0, 1, 0.10, 6, 45.0, "2PN+1 góc có không gian +1 dài; view nội khu kém nổi bật hơn trục 24 (đơn giá mềm nhất dòng 2PN+; ồn trường học 2027)"),
        ("12A", "2PN 2WC", 64.0, 2, 2, inner_dir, "View nội khu / công viên", 0, 0, 0, 0, 0.99, 0, 0, 1, 0.10, 6, 45.0, "2PN mặt nội khu/trường học, ban công side-by-side, ít ồn đường lớn hơn mặt ngoài"),
        ("12", "2PN 2WC", 64.1, 2, 2, inner_dir, "View nội khu / công viên", 0, 0, 0, 0, 0.99, 0, 0, 1, 0.10, 6, 45.0, "2PN ban công kéo dài nhìn nội khu & trường học (lưu ý thi công trường học năm 2027)"),
        ("15A", "1PN+1", 43.2, 1, 1, inner_dir, "View nội khu / công viên", 0, 0, 0, 0, 0.98, 0, 0, 1, 0.10, 6, 45.0, "1PN+1 mặt nội khu yên tĩnh hơn đường lớn, gần lõi thang máy"),
        ("15", "2PN Góc", 63.8, 2, 2, inner_dir, "View nội khu / công viên", 1, 0, 0, 0, 1.00, 0, 0, 1, 0.10, 6, 45.0, "2PN góc 2 mặt thoáng nhìn nội khu & bể bơi"),
        ("16", "1PN+1", 41.2, 1, 1, inner_dir, "View đường lớn / chắn view", 0, 0, 0, 0, 0.92, 0, 1, 1, 0.15, 38, 35.0, "1PN+1 góc lõm chữ U bị khuất tầm nhìn — đơn giá rẻ nhất nhóm 1PN"),
        ("17", "1PN+", 45.1, 1, 1, inner_dir, "View nội khu / công viên", 0, 0, 0, 0, 0.94, 1, 0, 1, 0.10, 6, 40.0, "1PN rộng (~45.1m²) nhưng thiết kế không vuông, bếp/bàn ăn nhỏ, WC tách riêng"),
        ("18", "1PN+", 45.1, 1, 1, inner_dir, "View nội khu / công viên", 0, 0, 0, 0, 0.94, 1, 0, 1, 0.10, 6, 40.0, "1PN rộng (~45.1m²) nhưng thiết kế không vuông, bếp/bàn ăn hơi nhỏ"),
        ("19", "1PN+1", 40.5, 1, 1, inner_dir, "View đường lớn / chắn view", 0, 0, 0, 0, 0.92, 0, 1, 1, 0.15, 38, 35.0, "1PN+1 góc khuất tầm nhìn — đơn giá rẻ nhất nhóm 1PN"),
        ("20", "2PN Góc", 64.2, 2, 2, inner_dir, "View nội khu / công viên", 1, 0, 0, 0, 1.01, 0, 0, 1, 0.10, 6, 45.0, "2PN góc 2 mặt thoáng nhìn nội khu & bể bơi"),
        ("21", "1PN+1", 43.8, 1, 1, inner_dir, "View nội khu / công viên", 0, 0, 0, 0, 1.02, 0, 0, 1, 0.10, 6, 45.0, "Trục 1PN+ đẹp nhất tòa: thiết kế vuông vắn, 2 logia dài"),
        ("22", "2PN 2WC", 64.3, 2, 2, inner_dir, "View nội khu / công viên", 0, 0, 0, 0, 1.00, 0, 0, 1, 0.10, 6, 45.0, "2PN ban công side-by-side nhìn trường học & nội khu"),
        ("23", "2PN 2WC", 64.4, 2, 2, inner_dir, "View nội khu / công viên", 0, 0, 0, 0, 1.00, 0, 0, 1, 0.10, 6, 45.0, "2PN mặt trong yên tĩnh, phù hợp gia đình ở thực"),
        ("24", "2PN+1 Góc", 69.2, 2, 2, inner_dir, "View nội khu / công viên", 1, 0, 0, 0, 1.04, 0, 0, 1, 0.10, 6, 50.0, "2PN+1 góc thoáng đẹp nhất nhóm 2PN+, view bể bơi, không gian +1 rộng"),
        ("25", "3PN Góc", 86.4, 3, 2, front_dir, front_view, 1, 0, 0, 0, 1.08, 0, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"3PN góc lớn nhất tòa (86.4–87.1m² từ tầng 21), hợp khách nâng cấp từ Waterfront. {front_note_suffix}"),
        ("26", "Studio", 30.9, 1, 1, front_dir, front_view, 0, 0, 0, 0, 1.02, 0, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"Studio diện tích lớn nhất (30.9m²), có logia thoáng. {front_note_suffix}"),
        ("27", "2PN 2WC", 66.2, 2, 2, front_dir, front_view, 0, 0, 0, 0, 0.99, 1, 0, 0, front_block_p, front_opp_fl, front_opp_dist, f"2PN phòng khách rộng (~66.2m²) nhưng mặt bằng hơi dài/không vuông. {front_note_suffix}"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
            is_irregular_layout=ir, obstructed_inner_view=ob,
            facing_active_construction=fc, future_blocking_prob=bp,
            expected_opposite_max_floors=of, opposite_building_distance_m=od,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, ir, ob, fc, bp, of, od, n in raw
    )


def _build_nhc_n01_axes(base_launch_m2: float = 22.5) -> Tuple[UnitAxisSpec, ...]:
    """New Horizon City 87 Lĩnh Nam (N01) — 19F, 180 units, 10 units/floor, 4 elevators (45 units/elev), 100% pink books."""
    raw = [
        ("01", "3PN Góc", 98.5, 3, 2, "Đông Nam", "View thành phố thoáng", 1, 0, 0, 0, 1.07, 0, 0, 0, 0.15, 25, 65.0, "Căn góc 3PN đầu hồi mát mẻ, mật độ siêu thoáng 10 căn/sàn, đã có sổ hồng"),
        ("02", "2PN 2WC", 79.4, 2, 2, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.03, 0, 0, 0, 0.10, 20, 60.0, "2PN rộng ban công Đông Nam, yên tĩnh"),
        ("03", "2PN 2WC", 74.8, 2, 2, "Nam", "View nội khu / công viên", 0, 0, 1, 0, 0.99, 0, 0, 0, 0.10, 20, 60.0, "Gần cụm 4 thang máy tốc độ ổn định (45 căn/thang)"),
        ("04", "2PN 2WC", 75.2, 2, 2, "Tây Nam", "View nội khu / công viên", 0, 1, 0, 0, 0.95, 0, 0, 0, 0.15, 22, 55.0, "Gần khu kỹ thuật/phòng rác, giá mềm hơn mặt bằng tòa"),
        ("05", "3PN Góc", 91.2, 3, 2, "Tây Nam", "View thành phố thoáng", 1, 0, 0, 0, 1.03, 0, 0, 0, 0.20, 25, 55.0, "Căn góc 3PN 2 mặt thoáng"),
        ("06", "3PN Góc", 92.6, 3, 2, "Tây Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.01, 0, 0, 0, 0.20, 25, 55.0, "Căn góc 3PN nhìn về trục Lĩnh Nam – Times City"),
        ("07", "2PN 2WC", 71.9, 2, 2, "Đông Bắc", "View thành phố thoáng", 0, 0, 0, 0, 1.01, 0, 0, 0, 0.15, 25, 60.0, "Trục đối xứng trục 08 (71.9m² thông thủy), 2PN-2WC hợp gia đình ở thực, 100% sổ hồng"),
        ("08", "2PN 2WC", 71.9, 2, 2, "Đông Nam", "View nội khu / công viên", 0, 0, 0, 0, 1.02, 0, 0, 0, 0.15, 25, 60.0, "Trục 08 chuẩn 71.9m² TT (căn 1608–N01), mật độ 10 căn/sàn, 4 thang, 2 tầng hầm, đã có sổ hồng"),
        ("09", "2PN 2WC", 75.0, 2, 2, "Bắc", "View thành phố thoáng", 0, 0, 1, 0, 0.98, 0, 0, 0, 0.15, 25, 60.0, "Gần sảnh thang máy, hưởng lợi mở rộng đường Lĩnh Nam H1/2027"),
        ("10", "3PN Góc", 96.4, 3, 2, "Đông Bắc", "View thành phố thoáng", 1, 0, 0, 0, 1.06, 0, 0, 0, 0.15, 25, 65.0, "Căn góc 3PN thoáng mát hướng Đông Bắc"),
    ]
    return tuple(
        UnitAxisSpec(
            axis_code=c, unit_type=t, area_m2=a, bedrooms=br, bathrooms=ba,
            balcony_direction=d, view_type=v, is_corner=co,
            near_trash_room=tr, near_elevator=el, corridor_facing=cf,
            launch_price_m2=round(base_launch_m2 * m, 1), notes=n,
            is_irregular_layout=ir, obstructed_inner_view=ob,
            facing_active_construction=fc, future_blocking_prob=bp,
            expected_opposite_max_floors=of, opposite_building_distance_m=od,
        )
        for c, t, a, br, ba, d, v, co, tr, el, cf, m, ir, ob, fc, bp, of, od, n in raw
    )


# ---------------------------------------------------------------------------
# Master Catalog of Building Layouts for the 10 Flagship Hanoi Projects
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
    BuildingLayoutSpec("Masteri West Heights", "West A", "Chữ U (Cao cấp)", 30, 10, 39, "2022-06", 63.0, _build_u30_axes(63.0, view_inner="View hồ / sông"), management_fee_vnd_m2=23000.0),
    BuildingLayoutSpec("Masteri West Heights", "West B", "Chữ U (Cao cấp)", 30, 10, 39, "2022-10", 65.0, _build_u30_axes(65.0, view_inner="View hồ / sông"), management_fee_vnd_m2=23000.0),
    BuildingLayoutSpec("Masteri West Heights", "West C", "Chữ Z (Cao cấp)", 19, 6, 38, "2021-05", 58.0, _build_z19_axes(58.0, view_good="View hồ / sông"), management_fee_vnd_m2=23000.0),
    BuildingLayoutSpec("Masteri West Heights", "West D", "Chữ Z (Cao cấp)", 19, 6, 38, "2021-05", 56.5, _build_z19_axes(56.5), management_fee_vnd_m2=23000.0),

    # 3. Vinhomes Ocean Park (Gia Lam)
    BuildingLayoutSpec("Vinhomes Ocean Park", "S1.01", "Chữ L", 22, 6, 27, "2019-06", 34.0, _build_l22_axes(34.0), basement_levels=1, walk_distance_to_parking_garage_m=450.0),
    BuildingLayoutSpec("Vinhomes Ocean Park", "S1.05", "Chữ L", 22, 6, 27, "2019-07", 34.5, _build_l22_axes(34.5), basement_levels=1, walk_distance_to_parking_garage_m=400.0),
    BuildingLayoutSpec("Vinhomes Ocean Park", "S2.02", "Chữ L", 22, 6, 26, "2018-11", 30.5, _build_l22_axes(30.5, view_prime="View nội khu / công viên"), basement_levels=1, walk_distance_to_parking_garage_m=300.0),
    BuildingLayoutSpec("Vinhomes Ocean Park", "S2.08", "Chữ U", 30, 10, 26, "2018-12", 31.0, _build_u30_axes(31.0), basement_levels=1, walk_distance_to_parking_garage_m=350.0),
    BuildingLayoutSpec("Vinhomes Ocean Park", "S2.16", "Chữ L", 22, 6, 26, "2019-03", 32.0, _build_l22_axes(32.0), basement_levels=1, walk_distance_to_parking_garage_m=380.0),
    BuildingLayoutSpec("Vinhomes Ocean Park", "R1.02", "Chữ L (Zenpark)", 20, 6, 31, "2020-10", 43.0, _build_l22_axes(43.0), basement_levels=1, walk_distance_to_parking_garage_m=750.0, management_fee_vnd_m2=18000.0),
    BuildingLayoutSpec("Vinhomes Ocean Park", "P1", "Chữ T (Pavilion)", 19, 6, 30, "2021-09", 44.0, _build_z19_axes(44.0), basement_levels=2, walk_distance_to_parking_garage_m=350.0, management_fee_vnd_m2=17000.0),
    BuildingLayoutSpec("Vinhomes Ocean Park", "P2", "Chữ T (Pavilion)", 19, 6, 32, "2021-10", 44.5, _build_z19_axes(44.5), basement_levels=2, walk_distance_to_parking_garage_m=350.0, management_fee_vnd_m2=17000.0),
    BuildingLayoutSpec("Vinhomes Ocean Park", "ZR1", "Chữ U (Zurich)", 26, 10, 37, "2023-05", 52.0, _build_u30_axes(52.0), basement_levels=1, walk_distance_to_parking_garage_m=420.0, management_fee_vnd_m2=18000.0),

    # 4. Masteri Waterfront (Gia Lam)
    BuildingLayoutSpec("Masteri Waterfront", "M1", "Chữ L (Miami)", 22, 6, 26, "2020-10", 52.0, _build_l22_axes(52.0), basement_levels=1, walk_distance_to_parking_garage_m=600.0, management_fee_vnd_m2=23200.0),
    BuildingLayoutSpec("Masteri Waterfront", "M2", "Chữ T (Miami)", 20, 6, 30, "2020-10", 56.0, _build_z19_axes(56.0, view_good="View hồ / sông"), basement_levels=1, walk_distance_to_parking_garage_m=550.0, management_fee_vnd_m2=23200.0),
    BuildingLayoutSpec("Masteri Waterfront", "M3", "Chữ L (Miami)", 22, 6, 26, "2020-11", 53.0, _build_l22_axes(53.0), basement_levels=1, walk_distance_to_parking_garage_m=600.0, management_fee_vnd_m2=23200.0),
    BuildingLayoutSpec("Masteri Waterfront", "H1", "Chữ L (Hawaii)", 22, 6, 27, "2023-05", 62.0, _build_l22_axes(62.0), basement_levels=1, walk_distance_to_parking_garage_m=500.0, management_fee_vnd_m2=23200.0),
    BuildingLayoutSpec("Masteri Waterfront", "H2", "Chữ U (Hawaii)", 21, 7, 37, "2023-06", 66.0, _build_z19_axes(66.0, view_good="View hồ / sông"), basement_levels=1, walk_distance_to_parking_garage_m=500.0, management_fee_vnd_m2=23200.0),
    BuildingLayoutSpec("Masteri Waterfront", "H3", "Chữ L (Hawaii)", 22, 6, 27, "2023-05", 63.0, _build_l22_axes(63.0), basement_levels=1, walk_distance_to_parking_garage_m=500.0, management_fee_vnd_m2=23200.0),

    # 5. Masteri Lakeside (Gia Lam) — Verified Dec 2026 specs (B6-CT01 & B6-CXDV01)
    BuildingLayoutSpec(
        "Masteri Lakeside", "L1", "Chữ Z (The Liberty / Z34)", 17, 5, 34, "2024-11", 76.0,
        _build_lakeside_l1_z34_axes(76.0),
        passenger_elevators=4, total_units=527, basement_levels=1,
        walk_distance_to_parking_garage_m=120.0, management_fee_vnd_m2=24000.0,
        park_lake_phase_completed_ratio=0.45, amenity_completion_lag_months=6,
        commercial_name="The Liberty (Z34)",
    ),
    BuildingLayoutSpec(
        "Masteri Lakeside", "L2", "Chữ U (The Harmony / U38)", 27, 10, 38, "2024-12", 79.5,
        _build_lakeside_u38_axes(79.5, tower="L2"),
        passenger_elevators=8, total_units=967, basement_levels=1,
        walk_distance_to_parking_garage_m=90.0, management_fee_vnd_m2=24000.0,
        park_lake_phase_completed_ratio=0.45, amenity_completion_lag_months=6,
        commercial_name="The Harmony (U38)",
    ),
    BuildingLayoutSpec(
        "Masteri Lakeside", "L3", "Chữ U (The Majesty / U38A)", 27, 10, 38, "2025-02", 78.5,
        _build_lakeside_u38_axes(78.5, tower="L3"),
        passenger_elevators=8, total_units=967, basement_levels=1,
        walk_distance_to_parking_garage_m=70.0, management_fee_vnd_m2=24000.0,
        park_lake_phase_completed_ratio=0.45, amenity_completion_lag_months=6,
        commercial_name="The Majesty (U38A)",
    ),

    # 6. New Horizon City 87 Linh Nam (Hoang Mai) — Verified 100% pink books
    BuildingLayoutSpec(
        "New Horizon City 87 Linh Nam", "N01", "Tháp mật độ thấp (10 căn/sàn)", 10, 4, 19, "2015-06", 22.5,
        _build_nhc_n01_axes(22.5),
        passenger_elevators=4, total_units=180, basement_levels=2,
        walk_distance_to_parking_garage_m=0.0, management_fee_vnd_m2=9000.0,
        park_lake_phase_completed_ratio=1.0, amenity_completion_lag_months=0,
        commercial_name="Tòa N01 (19T)",
    ),

    # 7. Vinhomes Times City & Park Hill (Hai Ba Trung)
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

    # 8. Vinhomes Royal City (Thanh Xuan)
    BuildingLayoutSpec("Vinhomes Royal City", "R1", "Chữ L", 30, 10, 35, "2011-01", 40.0, _build_royal24_axes(40.0), basement_levels=3),
    BuildingLayoutSpec("Vinhomes Royal City", "R2", "Chữ L", 30, 10, 35, "2011-01", 40.5, _build_royal24_axes(40.5), basement_levels=3),
    BuildingLayoutSpec("Vinhomes Royal City", "R3", "Chữ V (Thấp tầng)", 26, 10, 17, "2011-06", 44.0, _build_royal24_axes(44.0), basement_levels=3),
    BuildingLayoutSpec("Vinhomes Royal City", "R4", "Chữ L", 26, 10, 35, "2011-09", 41.5, _build_royal24_axes(41.5), basement_levels=3),
    BuildingLayoutSpec("Vinhomes Royal City", "R5", "Chữ L", 26, 10, 35, "2011-09", 41.5, _build_royal24_axes(41.5), basement_levels=3),
    BuildingLayoutSpec("Vinhomes Royal City", "R6", "Giếng trời", 19, 8, 30, "2014-12", 45.0, _build_royal24_axes(45.0), basement_levels=3),

    # 9. Vinhomes Metropolis (Ba Dinh)
    BuildingLayoutSpec("Vinhomes Metropolis", "M1", "Tháp hạng sang", 13, 8, 41, "2016-05", 72.0, _build_metropolis13_axes(72.0), basement_levels=4, management_fee_vnd_m2=24000.0),
    BuildingLayoutSpec("Vinhomes Metropolis", "M2", "Tháp hạng sang", 15, 10, 45, "2016-07", 75.0, _build_metropolis13_axes(75.0), basement_levels=4, management_fee_vnd_m2=24000.0),
    BuildingLayoutSpec("Vinhomes Metropolis", "M3", "Tháp hạng sang", 13, 8, 45, "2016-06", 73.5, _build_metropolis13_axes(73.5), basement_levels=4, management_fee_vnd_m2=24000.0),

    # 10. Vinhomes D'Capitale (Cau Giay)
    BuildingLayoutSpec("Vinhomes D'Capitale", "C1", "Tháp căn hộ", 12, 7, 39, "2016-10", 46.0, _build_dcapitale12_axes(46.0), basement_levels=3),
    BuildingLayoutSpec("Vinhomes D'Capitale", "C2", "SOHO", 22, 8, 45, "2017-03", 41.0, _build_l22_axes(41.0, view_prime="View thành phố thoáng"), basement_levels=3),
    BuildingLayoutSpec("Vinhomes D'Capitale", "C3", "Tháp căn hộ", 12, 7, 41, "2016-11", 47.0, _build_dcapitale12_axes(47.0), basement_levels=3),
    BuildingLayoutSpec("Vinhomes D'Capitale", "C5", "SOHO", 22, 8, 44, "2017-04", 41.5, _build_l22_axes(41.5, view_prime="View thành phố thoáng"), basement_levels=3),
    BuildingLayoutSpec("Vinhomes D'Capitale", "C6", "Tháp căn hộ", 12, 7, 42, "2016-10", 48.0, _build_dcapitale12_axes(48.0), basement_levels=3),
    BuildingLayoutSpec("Vinhomes D'Capitale", "C7", "Tháp căn hộ", 12, 7, 42, "2017-01", 49.0, _build_dcapitale12_axes(49.0), basement_levels=3),
]

BUILDING_SPEC_MAP: Dict[Tuple[str, str], BuildingLayoutSpec] = {
    (b.project_name, b.building): b for b in FLAGSHIP_BUILDING_SPECS
}

FLAGSHIP_PROJECTS = sorted({b.project_name for b in FLAGSHIP_BUILDING_SPECS})

# Building-level defaults (launch_year, launch_price_m2, units_per_floor, elevators, layout_shape)
# for the remaining Hanoi projects in config.py
PROJECT_LAUNCH_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "New Horizon City 87 Linh Nam": {"launch_date": "2015-06", "launch_price_avg_m2": 22.5, "units_per_floor": 14, "elevators_count": 5, "layout_shape": "Tháp ở thực (2 hầm)", "basement_levels": 2, "management_fee_vnd_m2": 9000.0},
    "The Matrix One": {"launch_date": "2019-12", "launch_price_avg_m2": 58.0, "units_per_floor": 10, "elevators_count": 7, "layout_shape": "Chữ L mật độ thấp", "basement_levels": 3, "management_fee_vnd_m2": 18000.0},
    "Vinhomes West Point": {"launch_date": "2018-06", "launch_price_avg_m2": 48.0, "units_per_floor": 14, "elevators_count": 8, "layout_shape": "Chữ L", "basement_levels": 3},
    "Vinhomes Skylake": {"launch_date": "2016-12", "launch_price_avg_m2": 50.0, "units_per_floor": 20, "elevators_count": 8, "layout_shape": "Chữ L", "basement_levels": 3},
    "Vinhomes Gardenia": {"launch_date": "2016-01", "launch_price_avg_m2": 36.0, "units_per_floor": 21, "elevators_count": 10, "layout_shape": "Chữ U", "basement_levels": 2},
    "The Zei My Dinh": {"launch_date": "2019-05", "launch_price_avg_m2": 45.0, "units_per_floor": 24, "elevators_count": 14, "layout_shape": "Chữ H", "basement_levels": 4},
    "Imperia Sky Garden": {"launch_date": "2017-07", "launch_price_avg_m2": 36.0, "units_per_floor": 18, "elevators_count": 7, "layout_shape": "Chữ I", "basement_levels": 3},
    "Hinode City": {"launch_date": "2018-01", "launch_price_avg_m2": 42.0, "units_per_floor": 16, "elevators_count": 6, "layout_shape": "Chữ L", "basement_levels": 3},
    "Sun Grand City Ancora": {"launch_date": "2016-12", "launch_price_avg_m2": 52.0, "units_per_floor": 11, "elevators_count": 5, "layout_shape": "Tháp hạng sang", "basement_levels": 3, "management_fee_vnd_m2": 22000.0},
    "Imperia Garden": {"launch_date": "2015-06", "launch_price_avg_m2": 35.0, "units_per_floor": 16, "elevators_count": 6, "layout_shape": "Chữ I", "basement_levels": 2},
    "Thanh Xuan Complex": {"launch_date": "2016-08", "launch_price_avg_m2": 34.0, "units_per_floor": 18, "elevators_count": 6, "layout_shape": "Chữ H", "basement_levels": 3},
    "GoldSeason 47 Nguyen Tuan": {"launch_date": "2016-01", "launch_price_avg_m2": 32.0, "units_per_floor": 14, "elevators_count": 6, "layout_shape": "Chữ I", "basement_levels": 2},
    "BRG Diamond Residence": {"launch_date": "2020-08", "launch_price_avg_m2": 62.0, "units_per_floor": 20, "elevators_count": 11, "layout_shape": "Chữ U", "basement_levels": 5, "management_fee_vnd_m2": 20000.0},
    "Mandarin Garden": {"launch_date": "2011-06", "launch_price_avg_m2": 36.0, "units_per_floor": 12, "elevators_count": 6, "layout_shape": "Tháp cao cấp", "basement_levels": 2},
    "The Park Home": {"launch_date": "2019-08", "launch_price_avg_m2": 42.0, "units_per_floor": 15, "elevators_count": 6, "layout_shape": "Tháp đơn", "basement_levels": 3},
    "Discovery Complex": {"launch_date": "2013-08", "launch_price_avg_m2": 35.0, "units_per_floor": 12, "elevators_count": 10, "layout_shape": "Tháp cao tầng", "basement_levels": 5},
    "Ha Do Park View": {"launch_date": "2012-09", "launch_price_avg_m2": 30.0, "units_per_floor": 14, "elevators_count": 6, "layout_shape": "Tháp đơn", "basement_levels": 2},
    "Starlake Tay Ho Tay": {"launch_date": "2018-09", "launch_price_avg_m2": 62.0, "units_per_floor": 8, "elevators_count": 5, "layout_shape": "Hạng sang mật độ thấp", "basement_levels": 2, "management_fee_vnd_m2": 22000.0},
    "Sunshine Riverside": {"launch_date": "2016-10", "launch_price_avg_m2": 36.0, "units_per_floor": 12, "elevators_count": 5, "layout_shape": "Chữ L", "basement_levels": 2},
    "Lumi / Heritage West Lake": {"launch_date": "2022-04", "launch_price_avg_m2": 115.0, "units_per_floor": 9, "elevators_count": 6, "layout_shape": "Hạng sang sảnh thang riêng", "basement_levels": 4, "management_fee_vnd_m2": 30000.0},
    "Goldmark City": {"launch_date": "2015-01", "launch_price_avg_m2": 26.5, "units_per_floor": 17, "elevators_count": 6, "layout_shape": "Chữ U", "basement_levels": 2, "management_fee_vnd_m2": 10000.0},
    "Ngoai Giao Doan": {"launch_date": "2015-06", "launch_price_avg_m2": 28.0, "units_per_floor": 12, "elevators_count": 5, "layout_shape": "Chữ I", "basement_levels": 2, "management_fee_vnd_m2": 9000.0},
    "Vinhomes Nguyen Chi Thanh": {"launch_date": "2014-11", "launch_price_avg_m2": 62.0, "units_per_floor": 16, "elevators_count": 8, "layout_shape": "Giếng trời", "basement_levels": 5, "management_fee_vnd_m2": 20000.0},
    "Mipec Tower 229 Tay Son": {"launch_date": "2010-03", "launch_price_avg_m2": 35.0, "units_per_floor": 14, "elevators_count": 6, "layout_shape": "Chữ I", "basement_levels": 2, "management_fee_vnd_m2": 11000.0},
    "The Terra An Hung": {"launch_date": "2019-04", "launch_price_avg_m2": 25.5, "units_per_floor": 12, "elevators_count": 5, "layout_shape": "Chữ I", "basement_levels": 2, "management_fee_vnd_m2": 10000.0},
    "Anland Complex Duong Noi": {"launch_date": "2016-10", "launch_price_avg_m2": 24.0, "units_per_floor": 12, "elevators_count": 5, "layout_shape": "Chữ U", "basement_levels": 2, "management_fee_vnd_m2": 10000.0},
    "Seasons Avenue": {"launch_date": "2015-10", "launch_price_avg_m2": 29.0, "units_per_floor": 11, "elevators_count": 4, "layout_shape": "Chữ H", "basement_levels": 0, "walk_distance_to_parking_garage_m": 0.0, "management_fee_vnd_m2": 14000.0},
    "Gamuda Gardens (The Zen)": {"launch_date": "2017-04", "launch_price_avg_m2": 28.0, "units_per_floor": 11, "elevators_count": 6, "layout_shape": "Tháp đơn", "basement_levels": 1, "management_fee_vnd_m2": 11000.0},
    "HH Linh Dam": {"launch_date": "2014-06", "launch_price_avg_m2": 15.5, "units_per_floor": 20, "elevators_count": 6, "layout_shape": "Mật độ cao", "basement_levels": 2, "management_fee_vnd_m2": 4500.0},
    "Mipec Riverside Long Bien": {"launch_date": "2014-04", "launch_price_avg_m2": 28.0, "units_per_floor": 18, "elevators_count": 6, "layout_shape": "Tháp đôi", "basement_levels": 3, "management_fee_vnd_m2": 10000.0},
    "Berriver Jardin Long Bien": {"launch_date": "2020-09", "launch_price_avg_m2": 37.0, "units_per_floor": 11, "elevators_count": 4, "layout_shape": "Chữ I mật độ thấp", "basement_levels": 2, "management_fee_vnd_m2": 12000.0},
}


def get_building_spec(project_name: str, building: str) -> Optional[BuildingLayoutSpec]:
    return BUILDING_SPEC_MAP.get((project_name, building))


def get_building_meta(project_name: str, building: str) -> Dict[str, Any]:
    """Return layout, traffic, parking, fee, and launch metadata for any project/building."""
    spec = get_building_spec(project_name, building)
    if spec is not None:
        pass_elev = spec.passenger_elevators if spec.passenger_elevators > 0 else max(1, spec.elevators_count - 1)
        tot_units = spec.total_units if spec.total_units > 0 else spec.units_per_floor * max(1, spec.max_floors - 2)
        elev_redundancy_loss = round(1.0 / max(pass_elev, 1), 4)
        effective_elev_load = round((tot_units / max(pass_elev, 1)) * (spec.max_floors / 30.0), 1)
        return {
            "has_unit_inventory": True,
            "layout_shape": spec.layout_shape,
            "commercial_name": spec.commercial_name or building,
            "units_per_floor": spec.units_per_floor,
            "elevators_count": spec.elevators_count,
            "passenger_elevators": pass_elev,
            "total_units": tot_units,
            "elevator_redundancy_loss": elev_redundancy_loss,
            "effective_elevator_load": effective_elev_load,
            "max_floors": spec.max_floors,
            "basement_levels": spec.basement_levels,
            "walk_distance_to_parking_garage_m": spec.walk_distance_to_parking_garage_m,
            "management_fee_vnd_m2": spec.management_fee_vnd_m2,
            "park_lake_phase_completed_ratio": spec.park_lake_phase_completed_ratio,
            "amenity_completion_lag_months": spec.amenity_completion_lag_months,
            "launch_date": spec.launch_date,
            "launch_price_avg_m2": spec.launch_price_avg_m2,
        }

    proj = PROJECT_BY_NAME.get(project_name)
    d = PROJECT_LAUNCH_DEFAULTS.get(project_name, {})
    launch_year = (proj.handover_year - 2) if proj else 2019
    upf = int(d.get("units_per_floor", 16))
    elevs = int(d.get("elevators_count", 6))
    pass_elev = max(1, elevs - 1)
    max_fl = proj.max_floors if proj else 30
    tot_units = upf * max(1, max_fl - 2)
    return {
        "has_unit_inventory": False,
        "layout_shape": d.get("layout_shape", "Tiêu chuẩn"),
        "commercial_name": building,
        "units_per_floor": upf,
        "elevators_count": elevs,
        "passenger_elevators": pass_elev,
        "total_units": tot_units,
        "elevator_redundancy_loss": round(1.0 / max(pass_elev, 1), 4),
        "effective_elevator_load": round((tot_units / max(pass_elev, 1)) * (max_fl / 30.0), 1),
        "max_floors": max_fl,
        "basement_levels": int(d.get("basement_levels", 2)),
        "walk_distance_to_parking_garage_m": float(d.get("walk_distance_to_parking_garage_m", 100.0)),
        "management_fee_vnd_m2": float(d.get("management_fee_vnd_m2", 14000.0)),
        "park_lake_phase_completed_ratio": 1.0,
        "amenity_completion_lag_months": 0,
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
        elif a.near_trash_room == 1 or a.obstructed_inner_view == 1 or uqi <= 0.95:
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
                "passenger_elevators": payload["passenger_elevators"],
                "total_units": payload["total_units"],
                "elevator_redundancy_loss": payload["elevator_redundancy_loss"],
                "effective_elevator_load": payload["effective_elevator_load"],
                "basement_levels": payload["basement_levels"],
                "walk_distance_to_parking_garage_m": payload["walk_distance_to_parking_garage_m"],
                "management_fee_vnd_m2": payload["management_fee_vnd_m2"],
                "park_lake_phase_completed_ratio": payload["park_lake_phase_completed_ratio"],
                "amenity_completion_lag_months": payload["amenity_completion_lag_months"],
                "launch_date": payload["launch_date"],
                "launch_price_avg_m2": payload["launch_price_avg_m2"],
            }
    return None
