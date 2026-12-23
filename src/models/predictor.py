"""Inference engine for Hanoi Apartment AVM with Quantile ranges, Comps, and SHAP explainability."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import MODELS_DIR, PROJECT_BY_NAME
from src.data.facebook_parser import parse_facebook_post
from src.data.unit_inventory import get_building_meta, get_unit_axis_spec
from src.features.avm_features import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    FEATURE_LABELS_VI,
    CompsEngine,
)
from src.features.spatial_features import get_project_spatial_profile
from src.models.trajectory_forecaster import forecast_price_trajectory


class HanoiApartmentAVM:
    """Production Automated Valuation Model (OneHousing-inspired) for Hanoi apartments."""

    def __init__(self, bundle_path: str | Path | None = None):
        path = Path(bundle_path) if bundle_path else (MODELS_DIR / "avm_bundle.joblib")
        if not path.exists():
            raise FileNotFoundError(
                f"AVM bundle not found at {path}. Run `python -m src.models.train_avm` first."
            )
        bundle = joblib.load(path)
        self.point_model = bundle["point_model"]
        self.q10_model = bundle["q10_model"]
        self.q90_model = bundle["q90_model"]
        self.comps_engine: CompsEngine = bundle["comps_engine"]
        self.category_levels: Dict[str, List[str]] = bundle["category_levels"]
        self.metrics: Dict[str, Any] = bundle["metrics"]
        self.explainer = shap.TreeExplainer(self.point_model)

    def _resolve_micro_profile(self, unit: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve building layout, unit-axis inventory spec, micro-layout flags, 3D blocking, and launch pricing."""
        project_name = str(unit["project_name"])
        building = str(unit.get("building") or "Tòa A")
        axis_code = str(unit.get("axis_code") or "").strip()
        floor = int(unit.get("floor") or 15)

        b_meta = get_building_meta(project_name, building)
        axis_spec = get_unit_axis_spec(project_name, building, axis_code) if axis_code else None

        units_per_floor = int(unit.get("units_per_floor") or b_meta["units_per_floor"])
        elevators_count = int(unit.get("elevators_count") or b_meta["elevators_count"])
        passenger_elevators = int(unit.get("passenger_elevators") or b_meta["passenger_elevators"])
        total_units = int(unit.get("total_units") or b_meta["total_units"])
        max_floors = int(b_meta["max_floors"])
        elevator_redundancy_loss = round(1.0 / max(passenger_elevators, 1), 4)
        effective_elevator_load = round((total_units / max(passenger_elevators, 1)) * (max_floors / 30.0), 1)
        basement_levels = int(unit.get("basement_levels") if unit.get("basement_levels") is not None else b_meta["basement_levels"])
        walk_parking_m = float(
            unit["walk_distance_to_parking_garage_m"]
            if unit.get("walk_distance_to_parking_garage_m") is not None
            else b_meta["walk_distance_to_parking_garage_m"]
        )
        management_fee_vnd_m2 = float(
            unit["management_fee_vnd_m2"]
            if unit.get("management_fee_vnd_m2") is not None
            else b_meta["management_fee_vnd_m2"]
        )
        park_lake_ratio = float(b_meta["park_lake_phase_completed_ratio"])
        amenity_lag_months = int(b_meta["amenity_completion_lag_months"])
        launch_date = str(unit.get("launch_date") or b_meta["launch_date"])

        near_trash = int(
            unit["near_trash_room"]
            if unit.get("near_trash_room") is not None
            else (axis_spec["near_trash_room"] if axis_spec else 0)
        )
        near_elev = int(
            unit["near_elevator"]
            if unit.get("near_elevator") is not None
            else (axis_spec["near_elevator"] if axis_spec else 0)
        )
        corr_face = int(
            unit["corridor_facing"]
            if unit.get("corridor_facing") is not None
            else (axis_spec["corridor_facing"] if axis_spec else 0)
        )
        is_irregular = int(
            unit["is_irregular_layout"]
            if unit.get("is_irregular_layout") is not None
            else (axis_spec["is_irregular_layout"] if axis_spec else 0)
        )
        obstructed_view = int(
            unit["obstructed_inner_view"]
            if unit.get("obstructed_inner_view") is not None
            else (axis_spec["obstructed_inner_view"] if axis_spec else 0)
        )
        facing_constr = int(
            unit["facing_active_construction"]
            if unit.get("facing_active_construction") is not None
            else (axis_spec["facing_active_construction"] if axis_spec else 0)
        )
        future_blocking_prob = float(
            unit["future_blocking_prob"]
            if unit.get("future_blocking_prob") is not None
            else (axis_spec["future_blocking_prob"] if axis_spec else 0.0)
        )
        expected_opp_floors = int(
            unit["expected_opposite_max_floors"]
            if unit.get("expected_opposite_max_floors") is not None
            else (axis_spec["expected_opposite_max_floors"] if axis_spec else 0)
        )
        opp_dist_m = float(
            unit["opposite_building_distance_m"]
            if unit.get("opposite_building_distance_m") is not None
            else (axis_spec["opposite_building_distance_m"] if axis_spec else 80.0)
        )
        floor_height_delta = float(floor - expected_opp_floors) if expected_opp_floors > 0 else 20.0

        payment_plan = str(unit.get("payment_plan") or "Tiêu chuẩn")
        htls_months = int(
            unit["htls_months_remaining"]
            if unit.get("htls_months_remaining") is not None
            else (6 if payment_plan == "Vay HTLS 0%" else 0)
        )

        avg_launch = float(b_meta["launch_price_avg_m2"])
        if unit.get("launch_price_m2") is not None and float(unit["launch_price_m2"]) > 5.0:
            launch_price_m2 = float(unit["launch_price_m2"])
            uqi = round(launch_price_m2 / max(avg_launch, 1.0), 4)
        elif axis_spec is not None:
            launch_price_m2 = float(axis_spec["launch_price_m2"])
            uqi = float(axis_spec["unit_quality_index"])
        else:
            is_corner = int(unit.get("is_corner") or 0)
            view_type = str(unit.get("view_type") or "")
            uqi_est = (
                1.0
                + (0.045 if is_corner else 0.0)
                + (0.03 if "hồ" in view_type.lower() or "sông" in view_type.lower() else (-0.025 if "chắn view" in view_type.lower() else 0.0))
                - (0.05 if near_trash else 0.0)
                - (0.02 if near_elev else 0.0)
                - (0.02 if corr_face else 0.0)
                - (0.025 if is_irregular else 0.0)
                - (0.035 if obstructed_view else 0.0)
            )
            uqi = round(float(np.clip(uqi_est, 0.88, 1.15)), 4)
            launch_price_m2 = round(avg_launch * uqi, 1)

        # Build human-readable warnings & strengths
        warnings: List[str] = []
        highlights: List[str] = []
        if near_trash:
            warnings.append("Cạnh / đối diện phòng rác (thường chiết khấu 4–6% khi giao dịch thứ cấp)")
        if near_elev:
            warnings.append("Sát sảnh thang máy / khu kỹ thuật (có thể ồn giờ cao điểm)")
        if corr_face:
            warnings.append("Cửa chính đối diện hành lang đâm / đối cửa")
        if is_irregular:
            warnings.append("Mặt bằng không vuông / hơi dài (cần tối ưu bố trí nội thất)")
        if obstructed_view:
            warnings.append("Góc nhìn nội khu bị khuất (đơn giá thường thấp hơn các trục thoáng cùng tầng)")
        if facing_constr:
            warnings.append("Mặt quay vào ô đất đang thi công (trường học/tiện ích) — lưu ý ồn & bụi năm 2027")

        if future_blocking_prob >= 0.5 and expected_opp_floors > 0:
            if floor_height_delta > 0:
                highlights.append(
                    f"Tầng {floor} vượt đỉnh tòa dự kiến đối diện (~{expected_opp_floors}T, cách ~{int(opp_dist_m)}m) — giảm rủi ro chắn view"
                )
            else:
                warnings.append(
                    f"Rủi ro quy hoạch chắn view cao ({int(future_blocking_prob * 100)}%): tầng {floor} ≤ chiều cao dự kiến đối diện (~{expected_opp_floors}T)"
                )

        if elevator_redundancy_loss >= 0.25 and total_units >= 400:
            warnings.append(
                f"Dự phòng thang máy mỏng ({passenger_elevators} thang khách / {total_units} căn → mất {int(elevator_redundancy_loss * 100)}% công suất khi bảo trì 1 thang)"
            )
        if basement_levels <= 1:
            if walk_parking_m <= 120:
                highlights.append(f"Chỉ 1 tầng hầm nhưng có nhà xe nổi 5 tầng kế cận (~{int(walk_parking_m)}m)")
            else:
                warnings.append(f"Chỉ 1 tầng hầm đỗ xe (nhà xe nổi gần nhất cách ~{int(walk_parking_m)}m)")

        if park_lake_ratio < 0.8:
            warnings.append(
                f"Công viên / hồ điều hòa mới hoàn thiện {int(park_lake_ratio * 100)}% quy hoạch (phần mở rộng sát tòa chưa thi công)"
            )
        if payment_plan == "Vay HTLS 0%":
            highlights.append(f"Giá phản ánh gói vay HTLS 0% (còn ~{htls_months} tháng ân hạn; cao hơn giá TTS tiền mặt 4–6%)")
        elif payment_plan == "Thanh toán sớm (TTS)":
            highlights.append("Định giá chuẩn theo phương án Thanh toán sớm / tiền mặt thu nét (TTS)")

        if units_per_floor >= 27:
            warnings.append(f"Mật độ sàn cao ({units_per_floor} căn/sàn — layout {b_meta['layout_shape']})")
        elif units_per_floor <= 19:
            highlights.append(f"Mật độ sàn thấp & thoáng ({units_per_floor} căn/sàn · {elevators_count} thang · {b_meta['layout_shape']})")
        if int(unit.get("is_corner") or 0):
            highlights.append("Căn góc 2 mặt thoáng, thanh khoản cao")
        if uqi >= 1.05:
            highlights.append(f"Trục căn VIP theo bảng hàng mở bán CĐT (+{(uqi - 1.0) * 100:.1f}% so với trung vị tòa)")
        elif uqi <= 0.95:
            warnings.append(f"Trục giá mềm lúc mở bán CĐT ({(uqi - 1.0) * 100:.1f}% so với trung vị tòa)")

        return {
            "axis_code": axis_code or None,
            "layout_shape": b_meta["layout_shape"],
            "commercial_name": b_meta.get("commercial_name", building),
            "has_unit_inventory": b_meta["has_unit_inventory"],
            "units_per_floor": units_per_floor,
            "elevators_count": elevators_count,
            "passenger_elevators": passenger_elevators,
            "total_units": total_units,
            "units_per_elevator": round(units_per_floor / max(elevators_count, 1), 2),
            "units_per_passenger_elevator": round(total_units / max(passenger_elevators, 1), 1),
            "elevator_redundancy_loss": elevator_redundancy_loss,
            "effective_elevator_load": effective_elevator_load,
            "basement_levels": basement_levels,
            "walk_distance_to_parking_garage_m": walk_parking_m,
            "management_fee_vnd_m2": management_fee_vnd_m2,
            "park_lake_phase_completed_ratio": park_lake_ratio,
            "amenity_completion_lag_months": amenity_lag_months,
            "near_trash_room": near_trash,
            "near_elevator": near_elev,
            "corridor_facing": corr_face,
            "is_irregular_layout": is_irregular,
            "obstructed_inner_view": obstructed_view,
            "facing_active_construction": facing_constr,
            "future_blocking_prob": future_blocking_prob,
            "expected_opposite_max_floors": expected_opp_floors,
            "floor_above_planned_height_delta": floor_height_delta,
            "opposite_building_distance_m": opp_dist_m,
            "payment_plan": payment_plan,
            "htls_months_remaining": htls_months,
            "launch_date": launch_date,
            "launch_price_m2": round(launch_price_m2, 1),
            "building_avg_launch_m2": round(avg_launch, 1),
            "unit_quality_index": uqi,
            "unit_quality_pct_diff": round((uqi - 1.0) * 100.0, 1),
            "rank_in_floor": axis_spec["rank_in_floor"] if axis_spec else None,
            "total_axes_in_floor": axis_spec["total_axes_in_floor"] if axis_spec else None,
            "axis_notes": axis_spec["notes"] if axis_spec else "",
            "warnings": warnings,
            "highlights": highlights,
        }

    def _build_single_row(
        self,
        unit: Dict[str, Any],
        comps_feats: Dict[str, float],
        spatial: Dict[str, Any],
        micro: Dict[str, Any],
    ) -> pd.DataFrame:
        posted = pd.to_datetime(unit.get("posted_date") or date.today().isoformat())
        area_m2 = float(unit["area_m2"])
        bedrooms = int(unit["bedrooms"])
        bathrooms = int(unit.get("bathrooms") or (1 if bedrooms == 1 else 2))
        floor = int(unit["floor"])
        max_floors = float(spatial["max_floors"])
        floor_ratio = float(np.clip(floor / max(max_floors, 1.0), 0.0, 1.2))
        month_num = float(posted.month)

        launch_dt = pd.to_datetime(f"{micro['launch_date']}-01", errors="coerce")
        if pd.isna(launch_dt):
            launch_dt = pd.Timestamp("2019-06-01")
        years_since_launch = max(0.0, float((posted - launch_dt).days / 365.25))

        row_dict: Dict[str, Any] = {
            "district": str(unit["district"]),
            "project_name": str(unit["project_name"]),
            "building": str(unit.get("building") or "Tòa A"),
            "balcony_direction": str(unit.get("balcony_direction") or "Đông Nam"),
            "furniture": str(unit.get("furniture") or "Đầy đủ nội thất"),
            "legal_status": str(unit.get("legal_status") or "Sổ đỏ / Sổ hồng lâu dài"),
            "view_type": str(unit.get("view_type") or "View nội khu / công viên"),
            "payment_plan": str(micro["payment_plan"]),
            "area_m2": area_m2,
            "log_area_m2": float(np.log1p(area_m2)),
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "area_per_bedroom": area_m2 / max(bedrooms, 1),
            "floor": floor,
            "floor_ratio": floor_ratio,
            "is_low_floor": int(floor <= 3),
            "is_sweet_floor": int(0.30 <= floor_ratio <= 0.72),
            "is_unlucky_floor": int(floor in (4, 13)),
            "is_corner": int(unit.get("is_corner") or 0),
            "units_per_floor": float(micro["units_per_floor"]),
            "units_per_elevator": float(micro["units_per_elevator"]),
            "elevator_redundancy_loss": float(micro["elevator_redundancy_loss"]),
            "effective_elevator_load": float(micro["effective_elevator_load"]),
            "basement_levels": float(micro["basement_levels"]),
            "walk_distance_to_parking_garage_m": float(micro["walk_distance_to_parking_garage_m"]),
            "management_fee_vnd_m2": float(micro["management_fee_vnd_m2"]),
            "near_trash_room": int(micro["near_trash_room"]),
            "near_elevator": int(micro["near_elevator"]),
            "corridor_facing": int(micro["corridor_facing"]),
            "is_irregular_layout": int(micro["is_irregular_layout"]),
            "obstructed_inner_view": int(micro["obstructed_inner_view"]),
            "facing_active_construction": int(micro["facing_active_construction"]),
            "future_blocking_prob": float(micro["future_blocking_prob"]),
            "floor_above_planned_height_delta": float(micro["floor_above_planned_height_delta"]),
            "opposite_building_distance_m": float(micro["opposite_building_distance_m"]),
            "park_lake_phase_completed_ratio": float(micro["park_lake_phase_completed_ratio"]),
            "htls_months_remaining": float(micro["htls_months_remaining"]),
            "launch_price_m2": float(micro["launch_price_m2"]),
            "unit_quality_index": float(micro["unit_quality_index"]),
            "years_since_launch": years_since_launch,
            "lat": float(spatial["lat"]),
            "lon": float(spatial["lon"]),
            "dist_cbd_km": float(spatial["dist_cbd_km"]),
            "dist_metro_km": float(spatial["dist_metro_km"]),
            "dist_park_km": float(spatial["dist_park_km"]),
            "dist_hospital_km": float(spatial["dist_hospital_km"]),
            "amenity_score": float(spatial["amenity_score"]),
            "handover_year": int(spatial["handover_year"]),
            "building_age": max(0, int(posted.year) - int(spatial["handover_year"])),
            "developer_tier": int(spatial["developer_tier"]),
            "months_since_origin": float((posted - pd.Timestamp("2025-01-01")).days / 30.4375),
            "month_sin": float(np.sin(2.0 * np.pi * month_num / 12.0)),
            "month_cos": float(np.cos(2.0 * np.pi * month_num / 12.0)),
            **comps_feats,
        }

        X = pd.DataFrame([row_dict])
        for col in CATEGORICAL_COLS:
            X[col] = pd.Categorical(X[col].astype(str), categories=self.category_levels[col])
        return X[FEATURE_COLS]

    def _explain_shap(self, X: pd.DataFrame, pred_price_m2: float) -> List[Dict[str, Any]]:
        """Convert log-space SHAP values into approximate million VND/m2 impacts."""
        shap_vals = self.explainer.shap_values(X)[0]
        drivers = []
        for feat, sv in zip(FEATURE_COLS, shap_vals):
            impact_m2 = float(pred_price_m2 * (np.exp(sv) - 1.0))
            if abs(impact_m2) < 0.12:
                continue
            drivers.append({
                "feature": feat,
                "label": FEATURE_LABELS_VI.get(feat, feat),
                "impact_tr_m2": round(impact_m2, 2),
                "direction": "positive" if impact_m2 >= 0 else "negative",
            })
        drivers.sort(key=lambda d: abs(d["impact_tr_m2"]), reverse=True)
        return drivers[:10]

    def predict(
        self,
        unit: Dict[str, Any],
        asking_price_billion: Optional[float] = None,
        horizon_years: int = 5,
    ) -> Dict[str, Any]:
        """Estimate apartment valuation, confidence interval, Comps, SHAP, micro-layout, and future trajectory."""
        project_name = str(unit["project_name"])
        proj_info = PROJECT_BY_NAME.get(project_name)
        district = str(unit.get("district") or (proj_info.district if proj_info else "Nam Tu Liem"))
        unit_norm = {**unit, "project_name": project_name, "district": district}

        spatial = get_project_spatial_profile(project_name)
        micro = self._resolve_micro_profile(unit_norm)
        comps_feats, comps_neighbors = self.comps_engine.query_single(unit_norm)
        X = self._build_single_row(unit_norm, comps_feats, spatial, micro)

        pred_m2 = float(np.exp(self.point_model.predict(X)[0]))
        low_m2 = float(np.exp(self.q10_model.predict(X)[0]))
        high_m2 = float(np.exp(self.q90_model.predict(X)[0]))

        low_m2 = min(low_m2, pred_m2 * 0.96)
        high_m2 = max(high_m2, pred_m2 * 1.04)

        area_m2 = float(unit_norm["area_m2"])
        total_billion = (pred_m2 * area_m2) / 1000.0
        low_billion = (low_m2 * area_m2) / 1000.0
        high_billion = (high_m2 * area_m2) / 1000.0

        rel_width = (high_m2 - low_m2) / max(pred_m2, 1.0)
        comps_bonus = min(15.0, comps_feats["comps_count"] * 0.4)
        conf_score = max(62.0, min(97.0, 92.0 - rel_width * 95.0 + comps_bonus * 0.4))

        # Appreciation since developer launch
        gain_since_launch_pct = round(((pred_m2 - micro["launch_price_m2"]) / max(micro["launch_price_m2"], 1.0)) * 100.0, 1)
        micro["gain_since_launch_pct"] = gain_since_launch_pct
        micro["launch_total_billion"] = round((micro["launch_price_m2"] * area_m2) / 1000.0, 2)

        shap_drivers = self._explain_shap(X, pred_m2)
        trend = self.comps_engine.get_project_monthly_trend(project_name, months=12)

        asking_analysis = None
        if asking_price_billion and asking_price_billion > 0:
            diff_pct = ((asking_price_billion - total_billion) / total_billion) * 100.0
            if diff_pct <= -4.5:
                verdict = "Giá tốt (thấp hơn thị trường)"
                badge = "good_deal"
            elif diff_pct <= 4.5:
                verdict = "Giá hợp lý (sát thị trường)"
                badge = "fair"
            else:
                verdict = "Giá cao hơn thị trường"
                badge = "overpriced"
            asking_analysis = {
                "asking_price_billion": round(asking_price_billion, 2),
                "asking_price_m2": round((asking_price_billion * 1000.0) / area_m2, 1),
                "diff_pct": round(diff_pct, 1),
                "diff_billion": round(asking_price_billion - total_billion, 2),
                "verdict": verdict,
                "badge": badge,
            }

        trajectory = forecast_price_trajectory(
            current_price_m2=pred_m2,
            area_m2=area_m2,
            unit=unit_norm,
            spatial=spatial,
            project_trend=trend,
            asking_price_billion=asking_price_billion,
            horizon_years=horizon_years,
            micro=micro,
        )

        return {
            "valuation": {
                "price_per_m2_million": round(pred_m2, 1),
                "price_m2_low": round(low_m2, 1),
                "price_m2_high": round(high_m2, 1),
                "total_price_billion": round(total_billion, 2),
                "total_price_low_billion": round(low_billion, 2),
                "total_price_high_billion": round(high_billion, 2),
                "confidence_score": round(conf_score, 1),
            },
            "input_summary": {
                "project_name": project_name,
                "district": district,
                "building": unit_norm.get("building") or (proj_info.buildings[0] if proj_info else "Tòa A"),
                "axis_code": micro["axis_code"],
                "area_m2": area_m2,
                "bedrooms": int(unit_norm["bedrooms"]),
                "bathrooms": int(unit_norm.get("bathrooms") or 2),
                "floor": int(unit_norm["floor"]),
                "balcony_direction": unit_norm.get("balcony_direction") or "Đông Nam",
                "furniture": unit_norm.get("furniture") or "Đầy đủ nội thất",
                "legal_status": unit_norm.get("legal_status") or "Sổ đỏ / Sổ hồng lâu dài",
                "view_type": unit_norm.get("view_type") or "View nội khu / công viên",
                "payment_plan": micro["payment_plan"],
                "is_corner": int(unit_norm.get("is_corner") or 0),
            },
            "unit_micro_profile": micro,
            "spatial_profile": {
                **spatial,
                "developer": proj_info.developer if proj_info else "Không rõ",
            },
            "shap_drivers": shap_drivers,
            "comps": comps_neighbors,
            "project_trend": trend,
            "asking_analysis": asking_analysis,
            "trajectory_forecast": trajectory,
        }

    def predict_from_facebook_post(self, raw_text: str, horizon_years: int = 5) -> Dict[str, Any]:
        """Parse an unstructured Vietnamese Facebook apartment post and immediately valuate it."""
        parsed = parse_facebook_post(raw_text)
        if not parsed["project_name"] or not parsed["area_m2"]:
            return {
                "parsed": parsed,
                "valuation_result": None,
                "error": (
                    "Không nhận diện đủ tên dự án hoặc diện tích (m²) từ bài đăng. "
                    "Vui lòng bổ sung tên dự án (vd: Vinhomes Smart City, Times City...) và diện tích."
                ),
            }
        result = self.predict(
            unit=parsed,
            asking_price_billion=parsed.get("total_price_billion"),
            horizon_years=horizon_years,
        )
        return {
            "parsed": parsed,
            "valuation_result": result,
            "error": None,
        }
