"""OneHousing-style AVM Feature Engineering & Comparable Sales (Comps) Engine.

Implements all 5 OneHousing valuation pillars:
  01. Location & Property Attributes (project, building, floor, area, bedrooms, direction, furniture, legal, corner, view)
  02. Comparable Sales / Comps (causal time-weighted K-NN within same project/district)
  03. Surrounding Amenities (distances to CBD, Metro, Parks, Hospitals, amenity score)
  04. Market Trends (time index, seasonal sin/cos, recency sample weights)
  05. Handover Year & Building Age (years since handover, developer tier)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.features.spatial_features import get_project_spatial_profile

CATEGORICAL_COLS = [
    "district",
    "project_name",
    "building",
    "balcony_direction",
    "furniture",
    "legal_status",
    "view_type",
    "payment_plan",
]

NUMERIC_COLS = [
    "area_m2",
    "log_area_m2",
    "bedrooms",
    "bathrooms",
    "area_per_bedroom",
    "floor",
    "floor_ratio",
    "is_low_floor",
    "is_sweet_floor",
    "is_unlucky_floor",
    "is_corner",
    "units_per_floor",
    "units_per_elevator",
    "elevator_redundancy_loss",
    "effective_elevator_load",
    "basement_levels",
    "walk_distance_to_parking_garage_m",
    "management_fee_vnd_m2",
    "near_trash_room",
    "near_elevator",
    "corridor_facing",
    "is_irregular_layout",
    "obstructed_inner_view",
    "facing_active_construction",
    "future_blocking_prob",
    "floor_above_planned_height_delta",
    "opposite_building_distance_m",
    "park_lake_phase_completed_ratio",
    "htls_months_remaining",
    "launch_price_m2",
    "unit_quality_index",
    "years_since_launch",
    "lat",
    "lon",
    "dist_cbd_km",
    "dist_metro_km",
    "dist_park_km",
    "dist_hospital_km",
    "amenity_score",
    "handover_year",
    "building_age",
    "developer_tier",
    "months_since_origin",
    "month_sin",
    "month_cos",
    "comps_weighted_price_m2",
    "comps_median_price_m2",
    "comps_std_price_m2",
    "comps_count",
    "district_median_price_m2",
]

FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS

FEATURE_LABELS_VI: Dict[str, str] = {
    "comps_weighted_price_m2": "Giá tham chiếu căn tương đồng (Comps)",
    "comps_median_price_m2": "Trung vị giá cùng dự án (Comps)",
    "comps_std_price_m2": "Độ phân tán giá dự án",
    "comps_count": "Số lượng giao dịch tham chiếu",
    "district_median_price_m2": "Mặt bằng giá quận",
    "project_name": "Dự án chung cư",
    "district": "Quận / Huyện",
    "building": "Tòa nhà",
    "area_m2": "Diện tích (m²)",
    "log_area_m2": "Quy mô diện tích",
    "bedrooms": "Số phòng ngủ",
    "bathrooms": "Số phòng vệ sinh",
    "area_per_bedroom": "Diện tích / phòng ngủ",
    "floor": "Số tầng",
    "floor_ratio": "Vị trí tầng tương đối",
    "is_low_floor": "Tầng thấp (≤ 3)",
    "is_sweet_floor": "Khoảng tầng đẹp (trung-cao)",
    "is_unlucky_floor": "Tầng 4 hoặc 13",
    "is_corner": "Căn góc (2 mặt thoáng)",
    "units_per_floor": "Mật độ căn / sàn (Chữ Z vs Chữ U)",
    "units_per_elevator": "Tỷ lệ căn / thang máy",
    "elevator_redundancy_loss": "Rủi ro mất công suất khi bảo trì 1 thang",
    "effective_elevator_load": "Tải thang máy hiệu dụng (căn × độ cao)",
    "basement_levels": "Số tầng hầm đỗ xe",
    "walk_distance_to_parking_garage_m": "Khoảng cách đi bộ tới nhà xe nổi (m)",
    "management_fee_vnd_m2": "Phí quản lý vận hành (đ/m²)",
    "near_trash_room": "Vị trí sát / gần phòng rác",
    "near_elevator": "Vị trí cạnh sảnh thang máy",
    "corridor_facing": "Cửa đối diện hành lang đâm",
    "is_irregular_layout": "Mặt bằng không vuông / méo dài",
    "obstructed_inner_view": "Góc nhìn nội khu bị khuất",
    "facing_active_construction": "Mặt quay vào công trường thi công 2027",
    "future_blocking_prob": "Xác suất bị dự án đối diện chắn view",
    "floor_above_planned_height_delta": "Độ cao vượt mái tòa đối diện (số tầng)",
    "opposite_building_distance_m": "Khoảng cách tới công trình đối diện (m)",
    "park_lake_phase_completed_ratio": "Tỷ lệ hoàn thiện thực tế công viên / hồ",
    "payment_plan": "Phương thức thanh toán (TTS vs HTLS)",
    "htls_months_remaining": "Số tháng còn lại của gói vay HTLS 0%",
    "launch_price_m2": "Giá mở bán gốc của CĐT",
    "unit_quality_index": "Định vị trục đẹp/xấu lúc mở bán CĐT",
    "years_since_launch": "Thời gian từ ngày mở bán",
    "balcony_direction": "Hướng ban công",
    "furniture": "Tình trạng nội thất",
    "legal_status": "Pháp lý (Sổ đỏ / HĐMB)",
    "view_type": "Tầm nhìn (View)",
    "dist_cbd_km": "Khoảng cách tới Hồ Hoàn Kiếm",
    "dist_metro_km": "Khoảng cách tới ga Metro gần nhất",
    "dist_park_km": "Khoảng cách tới công viên",
    "dist_hospital_km": "Khoảng cách tới bệnh viện",
    "amenity_score": "Điểm tiện ích nội khu",
    "handover_year": "Năm bàn giao",
    "building_age": "Tuổi công trình",
    "developer_tier": "Uy tín chủ đầu tư",
    "months_since_origin": "Xu hướng thị trường theo thời gian",
    "month_sin": "Yếu tố mùa vụ",
    "month_cos": "Yếu tố mùa vụ",
    "lat": "Vĩ độ",
    "lon": "Kinh độ",
}


class CompsEngine:
    """Comparable Sales (Comps) retrieval and feature generator (OneHousing Pillar 02)."""

    def __init__(self, k_neighbors: int = 10, half_life_days: float = 90.0):
        self.k_neighbors = k_neighbors
        self.half_life_days = half_life_days
        self.ref_df: Optional[pd.DataFrame] = None
        self.global_median: float = 80.0
        self.district_medians: Dict[str, float] = {}
        self.project_groups: Dict[str, pd.DataFrame] = {}
        self.district_groups: Dict[str, pd.DataFrame] = {}

    def fit(self, df: pd.DataFrame) -> "CompsEngine":
        ref = df.copy()
        ref["posted_date"] = pd.to_datetime(ref["posted_date"])
        ref["_day_num"] = (ref["posted_date"] - pd.Timestamp("2025-01-01")).dt.days.astype(float)
        self.ref_df = ref.reset_index(drop=True)
        self.global_median = float(ref["price_per_m2"].median())
        self.district_medians = ref.groupby("district")["price_per_m2"].median().to_dict()
        self.project_groups = {
            k: grp.reset_index(drop=True) for k, grp in self.ref_df.groupby("project_name")
        }
        self.district_groups = {
            k: grp.reset_index(drop=True) for k, grp in self.ref_df.groupby("district")
        }
        return self

    def _query_one(
        self,
        project_name: str,
        district: str,
        area_m2: float,
        bedrooms: int,
        floor: int,
        furniture: str,
        legal_status: str,
        balcony_direction: str,
        day_num: float,
        payment_plan: str = "Tiêu chuẩn",
        exclude_listing_id: Optional[str] = None,
        causal_only: bool = False,
        return_neighbors: bool = False,
    ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        pool = self.project_groups.get(project_name)
        if pool is None or len(pool) == 0:
            pool = self.district_groups.get(district)

        if pool is None or len(pool) == 0:
            fallback = self.district_medians.get(district, self.global_median)
            return (
                {
                    "comps_weighted_price_m2": fallback,
                    "comps_median_price_m2": fallback,
                    "comps_std_price_m2": 5.0,
                    "comps_count": 0.0,
                    "district_median_price_m2": fallback,
                },
                [],
            )

        mask = np.ones(len(pool), dtype=bool)
        if exclude_listing_id is not None and "listing_id" in pool.columns:
            mask &= (pool["listing_id"].values != exclude_listing_id)
        if causal_only:
            # Strict temporal causality: only use past/same-day listings
            mask &= (pool["_day_num"].values <= day_num)

        sub = pool.loc[mask]
        if len(sub) < 3:
            # Fallback to district pool if too few causal comps in early months
            d_pool = self.district_groups.get(district, pool)
            d_mask = np.ones(len(d_pool), dtype=bool)
            if exclude_listing_id is not None and "listing_id" in d_pool.columns:
                d_mask &= (d_pool["listing_id"].values != exclude_listing_id)
            if causal_only:
                d_mask &= (d_pool["_day_num"].values <= day_num)
            sub_d = d_pool.loc[d_mask]
            if len(sub_d) >= 3:
                sub = sub_d
            elif len(sub) == 0:
                fallback = self.district_medians.get(district, self.global_median)
                return (
                    {
                        "comps_weighted_price_m2": fallback,
                        "comps_median_price_m2": fallback,
                        "comps_std_price_m2": 5.0,
                        "comps_count": 0.0,
                        "district_median_price_m2": fallback,
                    },
                    [],
                )

        # Compute similarity distance: area + bedrooms + floor + furniture + legal + payment_plan + recency
        area_diff = np.abs(sub["area_m2"].values - area_m2) / max(area_m2, 30.0)
        br_diff = np.abs(sub["bedrooms"].values - bedrooms) * 0.35
        floor_diff = np.abs(sub["floor"].values - floor) / 40.0 * 0.20
        furn_diff = (sub["furniture"].values != furniture).astype(float) * 0.15
        legal_diff = (sub["legal_status"].values != legal_status).astype(float) * 0.35
        dir_diff = (sub["balcony_direction"].values != balcony_direction).astype(float) * 0.10
        pay_diff = (
            (sub["payment_plan"].values != payment_plan).astype(float) * 0.14
            if "payment_plan" in sub.columns
            else 0.0
        )

        days_delta = np.maximum(0.0, day_num - sub["_day_num"].values)
        time_penalty = (days_delta / 180.0) * 0.30

        dist = area_diff + br_diff + floor_diff + furn_diff + legal_diff + dir_diff + pay_diff + time_penalty
        k = min(self.k_neighbors, len(sub))
        top_idx = np.argpartition(dist, k - 1)[:k]
        top_idx = top_idx[np.argsort(dist[top_idx])]

        top_prices = sub["price_per_m2"].values[top_idx]
        top_days = days_delta[top_idx]
        top_dists = dist[top_idx]

        # Weight by both feature similarity and time recency
        recency_w = np.exp(-np.log(2.0) * top_days / self.half_life_days)
        sim_w = 1.0 / (0.15 + top_dists)
        weights = recency_w * sim_w
        weights /= weights.sum()

        weighted_price = float(np.sum(top_prices * weights))
        median_price = float(np.median(top_prices))
        std_price = float(np.std(top_prices)) if len(top_prices) > 1 else 3.0
        dist_med = float(self.district_medians.get(district, self.global_median))

        features = {
            "comps_weighted_price_m2": round(weighted_price, 2),
            "comps_median_price_m2": round(median_price, 2),
            "comps_std_price_m2": round(std_price, 2),
            "comps_count": float(len(sub)),
            "district_median_price_m2": round(dist_med, 2),
        }

        neighbors: List[Dict[str, Any]] = []
        if return_neighbors:
            top_rows = sub.iloc[top_idx[:6]]
            for r_i, (_, row) in enumerate(top_rows.iterrows()):
                sim_score = max(0.55, min(0.99, 1.0 - float(top_dists[r_i]) * 0.45))
                neighbors.append({
                    "listing_id": str(row.get("listing_id", "")),
                    "source": str(row.get("source", "batdongsan")),
                    "posted_date": pd.Timestamp(row["posted_date"]).strftime("%Y-%m-%d"),
                    "project_name": str(row["project_name"]),
                    "building": str(row["building"]),
                    "area_m2": float(row["area_m2"]),
                    "bedrooms": int(row["bedrooms"]),
                    "floor": int(row["floor"]),
                    "balcony_direction": str(row["balcony_direction"]),
                    "furniture": str(row["furniture"]),
                    "legal_status": str(row["legal_status"]),
                    "payment_plan": str(row.get("payment_plan", "Tiêu chuẩn")),
                    "price_per_m2": round(float(row["price_per_m2"]), 1),
                    "total_price_billion": round(float(row["total_price_billion"]), 2),
                    "similarity_pct": round(sim_score * 100.0, 1),
                })

        return features, neighbors

    def transform_dataframe(self, df: pd.DataFrame, causal_only: bool = True) -> pd.DataFrame:
        """Compute Comps features for every row in a DataFrame."""
        dates = pd.to_datetime(df["posted_date"])
        day_nums = (dates - pd.Timestamp("2025-01-01")).dt.days.astype(float).values

        rows = []
        for i, row in enumerate(df.itertuples(index=False)):
            feats, _ = self._query_one(
                project_name=str(row.project_name),
                district=str(row.district),
                area_m2=float(row.area_m2),
                bedrooms=int(row.bedrooms),
                floor=int(row.floor),
                furniture=str(row.furniture),
                legal_status=str(row.legal_status),
                balcony_direction=str(row.balcony_direction),
                day_num=float(day_nums[i]),
                payment_plan=str(getattr(row, "payment_plan", "Tiêu chuẩn")),
                exclude_listing_id=str(getattr(row, "listing_id", None)),
                causal_only=causal_only,
                return_neighbors=False,
            )
            rows.append(feats)
        return pd.DataFrame(rows, index=df.index)

    def query_single(self, unit: Dict[str, Any]) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        posted = pd.to_datetime(unit.get("posted_date") or "2026-12-22")
        day_num = float((posted - pd.Timestamp("2025-01-01")).days)
        return self._query_one(
            project_name=str(unit["project_name"]),
            district=str(unit["district"]),
            area_m2=float(unit["area_m2"]),
            bedrooms=int(unit["bedrooms"]),
            floor=int(unit["floor"]),
            furniture=str(unit["furniture"]),
            legal_status=str(unit["legal_status"]),
            balcony_direction=str(unit["balcony_direction"]),
            day_num=day_num,
            payment_plan=str(unit.get("payment_plan") or "Tiêu chuẩn"),
            exclude_listing_id=None,
            causal_only=False,
            return_neighbors=True,
        )

    def get_project_monthly_trend(self, project_name: str, months: int = 12) -> List[Dict[str, Any]]:
        """Compute monthly median price/m2 trend for a project (OneHousing Pillar 04)."""
        if self.ref_df is None:
            return []
        pool = self.project_groups.get(project_name)
        if pool is None or len(pool) == 0:
            return []
        tmp = pool.copy()
        tmp["ym"] = tmp["posted_date"].dt.to_period("M").astype(str)
        agg = (
            tmp.groupby("ym")["price_per_m2"]
            .agg(["median", "count"])
            .reset_index()
            .sort_values("ym")
            .tail(months)
        )
        return [
            {
                "month": str(r["ym"]),
                "median_price_m2": round(float(r["median"]), 1),
                "count": int(r["count"]),
            }
            for _, r in agg.iterrows()
        ]


def build_features(
    df: pd.DataFrame,
    comps_engine: CompsEngine,
    causal_comps: bool = True,
    category_levels: Optional[Dict[str, List[str]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Build complete feature matrix aligned with OneHousing's 5 valuation pillars + micro/risk features."""
    out = pd.DataFrame(index=df.index)
    dates = pd.to_datetime(df["posted_date"])

    # Spatial & project metadata
    profiles = [get_project_spatial_profile(p) for p in df["project_name"].astype(str)]
    prof_df = pd.DataFrame(profiles, index=df.index)

    # Pillar 01: Location & Property Attributes
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            out[col] = df[col].fillna("Tiêu chuẩn" if col == "payment_plan" else "").astype(str)
        else:
            out[col] = "Tiêu chuẩn"

    out["area_m2"] = df["area_m2"].astype(float)
    out["log_area_m2"] = np.log1p(out["area_m2"])
    out["bedrooms"] = df["bedrooms"].astype(int)
    out["bathrooms"] = df["bathrooms"].astype(int)
    out["area_per_bedroom"] = out["area_m2"] / np.maximum(out["bedrooms"], 1)
    out["floor"] = df["floor"].astype(int)
    max_fl = np.maximum(prof_df["max_floors"].astype(float), 1.0)
    out["floor_ratio"] = np.clip(out["floor"] / max_fl, 0.0, 1.2)
    out["is_low_floor"] = (out["floor"] <= 3).astype(int)
    out["is_sweet_floor"] = ((out["floor_ratio"] >= 0.30) & (out["floor_ratio"] <= 0.72)).astype(int)
    out["is_unlucky_floor"] = out["floor"].isin([4, 13]).astype(int)
    out["is_corner"] = df["is_corner"].astype(int)

    # Micro-layout, vertical traffic, parking, 3D view-blocking, & payment structure features
    out["units_per_floor"] = df["units_per_floor"].astype(float) if "units_per_floor" in df.columns else 19.0
    elevs = df["elevators_count"].astype(float) if "elevators_count" in df.columns else 6.0
    pass_elevs = (
        df["passenger_elevators"].astype(float)
        if "passenger_elevators" in df.columns
        else np.maximum(1.0, elevs - 1.0)
    )
    tot_units = (
        df["total_units"].astype(float)
        if "total_units" in df.columns
        else out["units_per_floor"] * np.maximum(1.0, max_fl - 2.0)
    )
    out["units_per_elevator"] = out["units_per_floor"] / np.maximum(elevs, 1.0)
    out["elevator_redundancy_loss"] = 1.0 / np.maximum(pass_elevs, 1.0)
    out["effective_elevator_load"] = (tot_units / np.maximum(pass_elevs, 1.0)) * (max_fl / 30.0)
    out["basement_levels"] = df["basement_levels"].astype(float) if "basement_levels" in df.columns else 2.0
    out["walk_distance_to_parking_garage_m"] = (
        df["walk_distance_to_parking_garage_m"].astype(float)
        if "walk_distance_to_parking_garage_m" in df.columns
        else 100.0
    )
    out["management_fee_vnd_m2"] = (
        df["management_fee_vnd_m2"].astype(float) if "management_fee_vnd_m2" in df.columns else 16000.0
    )
    out["near_trash_room"] = df["near_trash_room"].astype(int) if "near_trash_room" in df.columns else 0
    out["near_elevator"] = df["near_elevator"].astype(int) if "near_elevator" in df.columns else 0
    out["corridor_facing"] = df["corridor_facing"].astype(int) if "corridor_facing" in df.columns else 0
    out["is_irregular_layout"] = df["is_irregular_layout"].astype(int) if "is_irregular_layout" in df.columns else 0
    out["obstructed_inner_view"] = df["obstructed_inner_view"].astype(int) if "obstructed_inner_view" in df.columns else 0
    out["facing_active_construction"] = (
        df["facing_active_construction"].astype(int) if "facing_active_construction" in df.columns else 0
    )
    out["future_blocking_prob"] = (
        df["future_blocking_prob"].astype(float) if "future_blocking_prob" in df.columns else 0.0
    )
    opp_max_fl = (
        df["expected_opposite_max_floors"].astype(float)
        if "expected_opposite_max_floors" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    out["floor_above_planned_height_delta"] = np.where(
        opp_max_fl > 0,
        out["floor"].astype(float) - opp_max_fl,
        20.0,
    ).astype(float)
    out["opposite_building_distance_m"] = (
        df["opposite_building_distance_m"].astype(float)
        if "opposite_building_distance_m" in df.columns
        else 80.0
    )
    out["park_lake_phase_completed_ratio"] = (
        df["park_lake_phase_completed_ratio"].astype(float)
        if "park_lake_phase_completed_ratio" in df.columns
        else 1.0
    )
    out["htls_months_remaining"] = (
        df["htls_months_remaining"].astype(float) if "htls_months_remaining" in df.columns else 0.0
    )
    out["launch_price_m2"] = df["launch_price_m2"].astype(float) if "launch_price_m2" in df.columns else 42.0
    out["unit_quality_index"] = df["unit_quality_index"].astype(float) if "unit_quality_index" in df.columns else 1.0
    if "launch_date" in df.columns:
        launch_dt = pd.to_datetime(df["launch_date"].astype(str) + "-01", errors="coerce").fillna(pd.Timestamp("2019-06-01"))
        out["years_since_launch"] = np.maximum(0.0, (dates - launch_dt).dt.days / 365.25).astype(float)
    else:
        out["years_since_launch"] = np.maximum(0.0, (dates.dt.year - (prof_df["handover_year"].astype(int) - 2))).astype(float)

    # Pillar 03: Surrounding Amenities & Spatial Distances
    for col in ["lat", "lon", "dist_cbd_km", "dist_metro_km", "dist_park_km", "dist_hospital_km", "amenity_score"]:
        out[col] = prof_df[col].astype(float)

    # Pillar 05: Handover Year & Developer Tier
    out["handover_year"] = prof_df["handover_year"].astype(int)
    out["building_age"] = np.maximum(0, dates.dt.year - out["handover_year"]).astype(int)
    out["developer_tier"] = prof_df["developer_tier"].astype(int)

    # Pillar 04: Market Trends
    out["months_since_origin"] = ((dates - pd.Timestamp("2025-01-01")).dt.days / 30.4375).astype(float)
    month_num = dates.dt.month.astype(float)
    out["month_sin"] = np.sin(2.0 * np.pi * month_num / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month_num / 12.0)

    # Pillar 02: Comparable Sales (Comps)
    comps_df = comps_engine.transform_dataframe(df, causal_only=causal_comps)
    for col in comps_df.columns:
        out[col] = comps_df[col].astype(float)

    # Consistent pandas Categorical encoding for LightGBM
    learned_levels: Dict[str, List[str]] = {}
    for col in CATEGORICAL_COLS:
        if category_levels is not None and col in category_levels:
            cats = category_levels[col]
        else:
            cats = sorted(out[col].unique().tolist())
        learned_levels[col] = cats
        out[col] = pd.Categorical(out[col], categories=cats)

    return out[FEATURE_COLS], learned_levels


def compute_recency_weights(posted_dates: pd.Series, half_life_days: float = 180.0) -> np.ndarray:
    """Exponential time-decay sample weights so recent market listings carry more weight."""
    dates = pd.to_datetime(posted_dates)
    max_date = dates.max()
    days_ago = (max_date - dates).dt.days.clip(lower=0).astype(float).values
    weights = np.exp(-np.log(2.0) * days_ago / half_life_days)
    return weights / np.mean(weights)
