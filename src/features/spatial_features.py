"""Spatial and POI proximity features for Hanoi apartment projects (OneHousing Pillar 03)."""

from __future__ import annotations

import math
from typing import Dict, Tuple

from src.config import (
    HANOI_CBD,
    HANOI_HOSPITALS,
    HANOI_METRO_STATIONS,
    HANOI_PARKS,
    PROJECT_BY_NAME,
    ProjectInfo,
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in kilometers between two lat/lon points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _nearest_poi(lat: float, lon: float, pois: Dict[str, Tuple[float, float]]) -> Tuple[str, float]:
    best_name, best_dist = "", 999.0
    for name, (plat, plon) in pois.items():
        d = haversine_km(lat, lon, plat, plon)
        if d < best_dist:
            best_name, best_dist = name, d
    return best_name, round(best_dist, 2)


def get_project_spatial_profile(project_name: str) -> Dict[str, float | int | str]:
    """Return full spatial, amenity, and handover metadata for a Hanoi project."""
    proj: ProjectInfo | None = PROJECT_BY_NAME.get(project_name)
    if proj is None:
        # Neutral fallback for unseen projects
        return {
            "lat": HANOI_CBD[0],
            "lon": HANOI_CBD[1],
            "dist_cbd_km": 8.0,
            "dist_metro_km": 3.0,
            "nearest_metro": "N/A",
            "dist_park_km": 2.0,
            "nearest_park": "N/A",
            "dist_hospital_km": 3.0,
            "nearest_hospital": "N/A",
            "amenity_score": 7.5,
            "handover_year": 2020,
            "developer_tier": 2,
            "max_floors": 30,
        }

    dist_cbd = round(haversine_km(proj.lat, proj.lon, HANOI_CBD[0], HANOI_CBD[1]), 2)
    metro_name, dist_metro = _nearest_poi(proj.lat, proj.lon, HANOI_METRO_STATIONS)
    park_name, dist_park = _nearest_poi(proj.lat, proj.lon, HANOI_PARKS)
    hosp_name, dist_hosp = _nearest_poi(proj.lat, proj.lon, HANOI_HOSPITALS)

    return {
        "lat": proj.lat,
        "lon": proj.lon,
        "dist_cbd_km": dist_cbd,
        "dist_metro_km": dist_metro,
        "nearest_metro": metro_name,
        "dist_park_km": dist_park,
        "nearest_park": park_name,
        "dist_hospital_km": dist_hosp,
        "nearest_hospital": hosp_name,
        "amenity_score": proj.amenity_score,
        "handover_year": proj.handover_year,
        "developer_tier": proj.developer_tier,
        "max_floors": proj.max_floors,
    }
