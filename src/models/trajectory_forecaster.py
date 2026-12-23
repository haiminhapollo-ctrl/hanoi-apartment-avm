"""Future Price Trajectory Forecaster calibrated to Hanoi apartment market waves (2011, 2022, 2024).

Models 1-to-5 year forward price paths for an apartment using:
  1. Historical Hanoi real estate cycle templates:
       - Wave 2011 (Peak & Credit Crunch / Correction, 2011-2015)
       - Wave 2022 (Post-Covid Surge -> Credit Tightening -> Sideways & Rebound, 2022-2026)
       - Wave 2024 (Supply-Shortage Boom & High-Base Normalization, 2024-2028)
       - Base Case (Probability-weighted consensus path for 2027-2031)
  2. Unit & Project-specific structural factors (alpha & downside beta):
       - Proximity to Metro & CBD (Hoan Kiem)
       - Developer tier & internal amenity score
       - Building age depreciation
       - Legal status & unit liquidity (1PN/2PN vs 4PN)
  3. Investor metrics:
       - Projected price/m2 and total value at +1Y, +2Y, +3Y, +5Y
       - Capital CAGR, estimated net rental yield, and Total Return (Capital + Rent)
       - Cycle risk score & investor recommendation
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# Annual market-wide Hanoi apartment nominal price growth (%) across historical 5-year wave templates
# Year 1..Year 5 relative to the cycle inflection point
WAVE_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "base": {
        "id": "base",
        "name": "Kịch bản Cơ sở (Trọng số chu kỳ)",
        "short_name": "Cơ sở (Base)",
        "color": "#0f766e",
        "probability_pct": 50,
        "summary": (
            "Tổng hợp có trọng số giữa chu kỳ tích lũy sau tăng nóng (kiểu 2022–2023) "
            "và nhu cầu ở thực dài hạn tại Hà Nội. Mặt bằng giá tăng chậm lại để hấp thụ, "
            "sau đó tăng trưởng bền vững 6–8%/năm."
        ),
        "annual_growth_pct": [6.5, 7.2, 8.0, 7.5, 7.0],
        "upside_beta": 1.0,
        "downside_beta": 1.0,
    },
    "wave_2024": {
        "id": "wave_2024",
        "name": "Sóng 2024 (Khan hiếm nguồn cung — Lạc quan)",
        "short_name": "Sóng 2024 (Tăng nóng)",
        "color": "#059669",
        "probability_pct": 25,
        "summary": (
            "Mô phỏng làn sóng 2024 khi nguồn cung chung cư nội đô khan hiếm kéo dài, "
            "lãi suất duy trì thấp và hạ tầng (Vành đai 3.5/4, Metro) thúc đẩy mặt bằng giá mới "
            "tăng mạnh rồi dần hạ nhiệt."
        ),
        "annual_growth_pct": [15.0, 11.5, 9.0, 8.0, 7.5],
        "upside_beta": 1.20,
        "downside_beta": 0.85,
    },
    "wave_2022": {
        "id": "wave_2022",
        "name": "Sóng 2022 (Siết tín dụng — Đi ngang rồi bật lại)",
        "short_name": "Sóng 2022 (Tích lũy)",
        "color": "#0284c7",
        "probability_pct": 15,
        "summary": (
            "Mô phỏng giai đoạn 2022–2024: tín dụng thắt chặt khiến thanh khoản chậm và giá đi ngang "
            "trong 12–18 tháng đầu, nhưng không sập sâu nhờ nhu cầu ở thực, rồi bật tăng mạnh khi lãi suất giảm."
        ),
        "annual_growth_pct": [1.0, 3.5, 11.5, 9.5, 7.5],
        "upside_beta": 1.05,
        "downside_beta": 0.95,
    },
    "wave_2011": {
        "id": "wave_2011",
        "name": "Sóng 2011 (Đảo chiều lãi suất cao — Thận trọng)",
        "short_name": "Sóng 2011 (Điều chỉnh)",
        "color": "#dc2626",
        "probability_pct": 10,
        "summary": (
            "Mô phỏng kịch bản stress-test tương tự 2011–2014 khi lãi suất tăng sốc và dòng tiền đầu cơ rút ra: "
            "giá điều chỉnh 2 năm đầu (-9% rồi -4%), tạo đáy năm thứ 3 trước khi phục hồi."
        ),
        "annual_growth_pct": [-9.5, -4.5, 1.5, 5.5, 6.5],
        "upside_beta": 0.85,
        "downside_beta": 1.15,
    },
}

# Historical Hanoi Apartment Price Index (Base Q1/2009 = 100.0, anchored to Savills SPPI & CBRE Vietnam)
HISTORICAL_HANOI_CYCLES: List[Dict[str, Any]] = [
    {"year": 2009, "index": 100.0, "phase": "Gốc chuẩn Savills SPPI Q1/2009 = 100", "wave": None, "source": "Savills SPPI"},
    {"year": 2011, "index": 138.7, "phase": "Đỉnh sóng Q2/2011 (+38,7 điểm; lãi suất 18–22%)", "wave": "2011", "source": "Savills SPPI"},
    {"year": 2013, "index": 100.7, "phase": "Đáy chu kỳ điều chỉnh Q4/2013 (100,7 điểm)", "wave": "2011", "source": "Savills SPPI"},
    {"year": 2016, "index": 93.0, "phase": "Đi ngang tích lũy Q4/2016 (~93 điểm)", "wave": None, "source": "Savills SPPI"},
    {"year": 2019, "index": 102.0, "phase": "Ổn định trước đại dịch (mở bán Smart City, Ocean Park)", "wave": None, "source": "Savills / CBRE"},
    {"year": 2021, "index": 115.0, "phase": "Nguồn cung mới bắt đầu thu hẹp", "wave": None, "source": "CBRE Hà Nội"},
    {"year": 2022, "index": 136.0, "phase": "Sóng 2022 (+18%) → Siết tín dụng & trái phiếu cuối năm", "wave": "2022", "source": "CBRE / Savills"},
    {"year": 2023, "index": 144.0, "phase": "Thanh khoản chậm, giữ nền giá thứ cấp", "wave": "2022", "source": "Savills Q4/2023"},
    {"year": 2024, "index": 184.0, "phase": "Sóng 2024 (tăng nóng +25–28% do lệch pha cung-cầu)", "wave": "2024", "source": "CBRE / Savills 2024"},
    {"year": 2025, "index": 212.0, "phase": "Đỉnh mặt bằng giá mới (sơ cấp Q2/2025 ~91 tr/m²)", "wave": "2024", "source": "CBRE / VnEconomy 2025"},
    {"year": 2026, "index": 201.0, "phase": "Q3/2026: Thứ cấp hạ nhiệt nhẹ (-5% YoY CBRE; -13% vs đỉnh Q4/2025 One Mount)", "wave": "now", "source": "CBRE / Savills / One Mount Q3/2026"},
]

HISTORICAL_DATA_SOURCES = (
    "Nguồn dữ liệu vĩ mô 2009–2026: Savills Property Price Index (SPPI Hà Nội, gốc Q1/2009 = 100; "
    "đỉnh Q2/2011 = 138,7; Q4/2013 = 100,7; Q4/2016 = 93), kết nối chuỗi tăng trưởng thứ cấp & sơ cấp "
    "CBRE Việt Nam, Savills Việt Nam và One Mount Group đến Q3/2026."
)


def _compute_unit_structural_profile(
    unit: Dict[str, Any],
    spatial: Dict[str, Any],
    current_price_m2: float,
    project_trend: List[Dict[str, Any]],
    micro: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute structural alpha (%/yr), downside sensitivity, and rental yield for a unit."""
    alpha_pct = 0.0
    downside_mult = 1.0
    reasons: List[str] = []

    # 1. Metro & CBD location resilience
    dist_metro = float(spatial.get("dist_metro_km", 4.0))
    dist_cbd = float(spatial.get("dist_cbd_km", 8.0))
    if dist_metro <= 2.2:
        alpha_pct += 1.0
        downside_mult -= 0.08
        reasons.append(f"Gần ga Metro ({dist_metro} km) tăng biên độ giữ giá & thanh khoản")
    elif dist_metro <= 4.0:
        alpha_pct += 0.4
    elif dist_cbd > 12.0:
        alpha_pct -= 0.3
        downside_mult += 0.08
        reasons.append(f"Cách trung tâm {dist_cbd} km nên biên độ dao động theo chu kỳ lớn hơn")

    if dist_cbd <= 5.5:
        alpha_pct += 0.7
        downside_mult -= 0.10
        reasons.append("Vị trí lõi nội đô khan hiếm nguồn cung mới")

    # 2. Developer tier & amenity quality
    dev_tier = int(spatial.get("developer_tier", 2))
    amenity = float(spatial.get("amenity_score", 8.0))
    if dev_tier == 1 and amenity >= 9.0:
        alpha_pct += 0.8
        downside_mult -= 0.12
        reasons.append("Chủ đầu tư nhóm 1 & tiện ích đồng bộ chống chịu tốt khi thị trường điều chỉnh")
    elif dev_tier == 3:
        alpha_pct -= 0.9
        downside_mult += 0.18
        reasons.append("Phân khúc bình dân / mật độ cao có tốc độ tăng giá chậm hơn trung bình")

    # 3. Building age depreciation
    handover_year = int(spatial.get("handover_year", 2020))
    age = max(0, 2026 - handover_year)
    if age <= 4:
        alpha_pct += 0.6
        reasons.append(f"Dự án mới bàn giao ({handover_year}), còn dư địa tăng giá theo hoàn thiện hạ tầng")
    elif age >= 11:
        alpha_pct -= 0.8
        reasons.append(f"Tuổi công trình {age} năm (bàn giao {handover_year}), tăng giá chậm hơn dự án mới")

    # 4. Legal status risk
    legal = str(unit.get("legal_status", "Sổ đỏ / Sổ hồng lâu dài"))
    if "50 năm" in legal:
        alpha_pct -= 1.2
        downside_mult += 0.22
        reasons.append("Pháp lý sở hữu 50 năm giảm thanh khoản và dễ chiết khấu mạnh trong chu kỳ giảm")
    elif "Hợp đồng mua bán" in legal:
        alpha_pct -= 0.3
        downside_mult += 0.10
        reasons.append("Chờ sổ đỏ (HĐMB): có rủi ro ngắn hạn giai đoạn bàn giao/hết HTLS nhưng có cú hích khi ra sổ")
    else:
        downside_mult -= 0.05

    # 5. Micro / Planning / Amenity Lag Reality Check (from verified project research)
    mgmt_fee = float((micro or {}).get("management_fee_vnd_m2", 16000.0))
    amenity_lag = int((micro or {}).get("amenity_completion_lag_months", 0))
    fut_block_p = float((micro or {}).get("future_blocking_prob", 0.0))
    height_delta = float((micro or {}).get("floor_above_planned_height_delta", 20.0))
    lake_ratio = float((micro or {}).get("park_lake_phase_completed_ratio", 1.0))

    if fut_block_p >= 0.5 and height_delta <= 0:
        alpha_pct -= 0.6
        downside_mult += 0.08
        reasons.append("Ô đất đối diện có quy hoạch cao tầng (rủi ro mất độ thoáng view & thêm nguồn cung cạnh tranh)")
    elif fut_block_p >= 0.5 and height_delta > 0:
        alpha_pct -= 0.2
        reasons.append("Tầng cao vượt mái dự kiến ô đất đối diện nên hạn chế được rủi ro chắn view dài hạn")

    if amenity_lag >= 3:
        downside_mult += 0.06
        reasons.append(f"Tiện ích nội khu (bể bơi/trường học) trễ ~{amenity_lag} tháng sau bàn giao — giá thuê năm đầu thấp hơn khu đã ổn định")
    if lake_ratio < 0.8:
        reasons.append(f"Công viên / hồ điều hòa mới hoàn thiện {int(lake_ratio * 100)}% — tạo dư địa tăng giá giai đoạn 2027–2028+ khi GĐ2 khởi công")

    # 6. Recent 12-month overheating check (mild mean reversion)
    recent_12m_growth_pct: Optional[float] = None
    if len(project_trend) >= 6:
        first_p = float(project_trend[0]["median_price_m2"])
        last_p = float(project_trend[-1]["median_price_m2"])
        if first_p > 0:
            recent_12m_growth_pct = round(((last_p - first_p) / first_p) * 100.0, 1)
            if recent_12m_growth_pct > 18.0:
                alpha_pct -= 0.5
                reasons.append(f"Dự án đã tăng nhanh (+{recent_12m_growth_pct}% / 12 tháng), cần lưu ý nhịp điều chỉnh ngắn hạn")

    # 7. Estimated Net Rental Yield (%/year) calibrated to Hanoi & OCP1 benchmarks
    bedrooms = int(unit.get("bedrooms", 2))
    furniture = str(unit.get("furniture", "Đầy đủ nội thất"))
    base_yield = 3.85
    if current_price_m2 >= 120.0:
        base_yield -= 0.6
    elif current_price_m2 <= 65.0:
        base_yield += 0.45
    if bedrooms == 1:
        base_yield += 0.45
    elif bedrooms == 2:
        base_yield += 0.15
    elif bedrooms >= 3:
        base_yield -= 0.25
    if "cao cấp" in furniture.lower():
        base_yield += 0.25
    elif "Nguyên bản" in furniture:
        base_yield -= 0.45
    if dist_metro <= 3.0 or dist_cbd <= 6.5:
        base_yield += 0.20
    if mgmt_fee >= 22000.0:
        base_yield -= 0.25
    if amenity_lag >= 3:
        base_yield -= 0.25

    net_rental_yield_pct = round(max(2.3, min(5.6, base_yield)), 2)

    return {
        "alpha_pct": round(max(-2.5, min(2.5, alpha_pct)), 2),
        "downside_mult": round(max(0.70, min(1.35, downside_mult)), 2),
        "net_rental_yield_pct": net_rental_yield_pct,
        "recent_12m_growth_pct": recent_12m_growth_pct,
        "key_factors": reasons[:5],
    }


def forecast_price_trajectory(
    current_price_m2: float,
    area_m2: float,
    unit: Dict[str, Any],
    spatial: Dict[str, Any],
    project_trend: List[Dict[str, Any]],
    asking_price_billion: Optional[float] = None,
    horizon_years: int = 5,
    base_year: int = 2026,
    micro: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate multi-scenario future price trajectories (Base, Wave 2024, Wave 2022, Wave 2011)."""
    horizon_years = max(1, min(5, int(horizon_years)))
    profile = _compute_unit_structural_profile(unit, spatial, current_price_m2, project_trend, micro=micro)
    alpha = profile["alpha_pct"]
    downside_mult = profile["downside_mult"]
    rental_yield = profile["net_rental_yield_pct"]

    current_total_billion = (current_price_m2 * area_m2) / 1000.0
    entry_cost_billion = asking_price_billion if (asking_price_billion and asking_price_billion > 0) else current_total_billion

    scenarios: Dict[str, Dict[str, Any]] = {}

    for key, tpl in WAVE_TEMPLATES.items():
        price_m2 = float(current_price_m2)
        cum_rent_billion = 0.0
        points: List[Dict[str, Any]] = [
            {
                "year": base_year,
                "offset_years": 0,
                "price_m2": round(price_m2, 1),
                "total_billion": round(current_total_billion, 2),
                "yoy_pct": 0.0,
                "cum_capital_pct": 0.0,
                "cum_total_return_pct": round(((current_total_billion - entry_cost_billion) / entry_cost_billion) * 100.0, 1),
            }
        ]

        for yr_idx in range(horizon_years):
            raw_g = tpl["annual_growth_pct"][yr_idx]
            if raw_g >= 0:
                adj_g = raw_g + alpha * tpl["upside_beta"] * (0.85 ** yr_idx)
            else:
                adj_g = raw_g * downside_mult + min(0.0, alpha * 0.5)
            adj_g = max(-18.0, min(25.0, adj_g))

            price_m2 = price_m2 * (1.0 + adj_g / 100.0)
            tot_b = (price_m2 * area_m2) / 1000.0
            annual_rent_b = tot_b * (rental_yield / 100.0)
            cum_rent_billion += annual_rent_b

            cum_cap_pct = ((tot_b - entry_cost_billion) / entry_cost_billion) * 100.0
            cum_tot_pct = ((tot_b + cum_rent_billion - entry_cost_billion) / entry_cost_billion) * 100.0

            points.append({
                "year": base_year + yr_idx + 1,
                "offset_years": yr_idx + 1,
                "price_m2": round(price_m2, 1),
                "total_billion": round(tot_b, 2),
                "yoy_pct": round(adj_g, 1),
                "cum_capital_pct": round(cum_cap_pct, 1),
                "cum_total_return_pct": round(cum_tot_pct, 1),
            })

        end_pt = points[-1]
        cagr_capital = ((end_pt["total_billion"] / entry_cost_billion) ** (1.0 / horizon_years) - 1.0) * 100.0
        cagr_total = (((end_pt["total_billion"] + cum_rent_billion) / entry_cost_billion) ** (1.0 / horizon_years) - 1.0) * 100.0

        # Identify peak-to-trough asset drawdown relative to current valuation
        min_tot = min(p["total_billion"] for p in points)
        max_drawdown_pct = round(((min_tot - current_total_billion) / current_total_billion) * 100.0, 1)

        scenarios[key] = {
            "id": tpl["id"],
            "name": tpl["name"],
            "short_name": tpl["short_name"],
            "color": tpl["color"],
            "probability_pct": tpl["probability_pct"],
            "summary": tpl["summary"],
            "points": points,
            "summary_metrics": {
                "end_year": base_year + horizon_years,
                "end_price_m2": end_pt["price_m2"],
                "end_total_billion": end_pt["total_billion"],
                "cagr_capital_pct": round(cagr_capital, 1),
                "cagr_total_return_pct": round(cagr_total, 1),
                "cum_rent_billion": round(cum_rent_billion, 2),
                "max_drawdown_pct": min(0.0, max_drawdown_pct),
            },
        }

    # Probability-weighted expected 3-year and 5-year metrics & investor advice
    base_cagr = scenarios["base"]["summary_metrics"]["cagr_total_return_pct"]
    stress_dd = scenarios["wave_2011"]["summary_metrics"]["max_drawdown_pct"]

    if base_cagr >= 11.5 and stress_dd >= -13.0:
        investor_rating = "Hấp dẫn cho nắm giữ trung-dài hạn (3–5 năm)"
        investor_badge = "attractive"
    elif base_cagr >= 8.5:
        investor_rating = "Cân bằng — Phù hợp đầu tư tích sản & cho thuê"
        investor_badge = "balanced"
    else:
        investor_rating = "Thận trọng — Cần đàm phán giá mua tốt hơn để tạo biên an toàn"
        investor_badge = "cautious"

    return {
        "base_year": base_year,
        "horizon_years": horizon_years,
        "entry_price_billion": round(entry_cost_billion, 2),
        "structural_profile": profile,
        "investor_rating": investor_rating,
        "investor_badge": investor_badge,
        "scenarios": scenarios,
        "historical_cycles": HISTORICAL_HANOI_CYCLES,
        "historical_data_sources": HISTORICAL_DATA_SOURCES,
    }
