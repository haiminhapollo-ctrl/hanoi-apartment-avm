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

    def _build_single_row(
        self,
        unit: Dict[str, Any],
        comps_feats: Dict[str, float],
        spatial: Dict[str, Any],
    ) -> pd.DataFrame:
        posted = pd.to_datetime(unit.get("posted_date") or date.today().isoformat())
        area_m2 = float(unit["area_m2"])
        bedrooms = int(unit["bedrooms"])
        bathrooms = int(unit.get("bathrooms") or (1 if bedrooms == 1 else 2))
        floor = int(unit["floor"])
        max_floors = float(spatial["max_floors"])
        floor_ratio = float(np.clip(floor / max(max_floors, 1.0), 0.0, 1.2))
        month_num = float(posted.month)

        row_dict: Dict[str, Any] = {
            "district": str(unit["district"]),
            "project_name": str(unit["project_name"]),
            "building": str(unit.get("building") or "Tòa A"),
            "balcony_direction": str(unit.get("balcony_direction") or "Đông Nam"),
            "furniture": str(unit.get("furniture") or "Đầy đủ nội thất"),
            "legal_status": str(unit.get("legal_status") or "Sổ đỏ / Sổ hồng lâu dài"),
            "view_type": str(unit.get("view_type") or "View nội khu / công viên"),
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
            # Since y = log(price_m2), delta_price ~= pred_price_m2 * (exp(sv) - 1)
            impact_m2 = float(pred_price_m2 * (np.exp(sv) - 1.0))
            if abs(impact_m2) < 0.15:
                continue
            drivers.append({
                "feature": feat,
                "label": FEATURE_LABELS_VI.get(feat, feat),
                "impact_tr_m2": round(impact_m2, 2),
                "direction": "positive" if impact_m2 >= 0 else "negative",
            })
        drivers.sort(key=lambda d: abs(d["impact_tr_m2"]), reverse=True)
        return drivers[:8]

    def predict(
        self,
        unit: Dict[str, Any],
        asking_price_billion: Optional[float] = None,
        horizon_years: int = 5,
    ) -> Dict[str, Any]:
        """Estimate apartment valuation, confidence interval, Comps, SHAP, and future trajectory."""
        project_name = str(unit["project_name"])
        proj_info = PROJECT_BY_NAME.get(project_name)
        district = str(unit.get("district") or (proj_info.district if proj_info else "Nam Tu Liem"))
        unit_norm = {**unit, "project_name": project_name, "district": district}

        spatial = get_project_spatial_profile(project_name)
        comps_feats, comps_neighbors = self.comps_engine.query_single(unit_norm)
        X = self._build_single_row(unit_norm, comps_feats, spatial)

        pred_m2 = float(np.exp(self.point_model.predict(X)[0]))
        low_m2 = float(np.exp(self.q10_model.predict(X)[0]))
        high_m2 = float(np.exp(self.q90_model.predict(X)[0]))

        # Guarantee monotonic interval around point estimate
        low_m2 = min(low_m2, pred_m2 * 0.96)
        high_m2 = max(high_m2, pred_m2 * 1.04)

        area_m2 = float(unit_norm["area_m2"])
        total_billion = (pred_m2 * area_m2) / 1000.0
        low_billion = (low_m2 * area_m2) / 1000.0
        high_billion = (high_m2 * area_m2) / 1000.0

        # Confidence score (0 - 100) based on Comps density & interval tightness
        rel_width = (high_m2 - low_m2) / max(pred_m2, 1.0)
        comps_bonus = min(15.0, comps_feats["comps_count"] * 0.4)
        conf_score = max(62.0, min(97.0, 92.0 - rel_width * 95.0 + comps_bonus * 0.4))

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
                "area_m2": area_m2,
                "bedrooms": int(unit_norm["bedrooms"]),
                "bathrooms": int(unit_norm.get("bathrooms") or 2),
                "floor": int(unit_norm["floor"]),
                "balcony_direction": unit_norm.get("balcony_direction") or "Đông Nam",
                "furniture": unit_norm.get("furniture") or "Đầy đủ nội thất",
                "legal_status": unit_norm.get("legal_status") or "Sổ đỏ / Sổ hồng lâu dài",
                "view_type": unit_norm.get("view_type") or "View nội khu / công viên",
                "is_corner": int(unit_norm.get("is_corner") or 0),
            },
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
