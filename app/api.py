"""FastAPI backend for Hanoi Apartment Automated Valuation Model (OneHousing-style)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    DIRECTIONS,
    DISTRICTS,
    FURNITURE_LEVELS,
    HANOI_PROJECTS,
    LEGAL_STATUSES,
    MODELS_DIR,
    PAYMENT_PLANS,
    VIEW_TYPES,
)
from src.data.unit_inventory import FLAGSHIP_PROJECTS, get_building_inventory_payload
from src.models.predictor import HanoiApartmentAVM

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Hanoi Apartment AVM API",
    description=(
        "Hệ thống định giá chung cư Hà Nội cấp Mã Căn tham khảo thuật toán AVM của OneHousing "
        "(LightGBM + Quantile + Comps + SHAP + Micro-layout + 3D View-Blocking + TTS/HTLS + Dự báo sóng 2011/2022/2024)"
    ),
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_avm_instance: Optional[HanoiApartmentAVM] = None


def get_avm() -> HanoiApartmentAVM:
    global _avm_instance
    if _avm_instance is None:
        _avm_instance = HanoiApartmentAVM()
    return _avm_instance


class ValuationRequest(BaseModel):
    project_name: str = Field(..., examples=["Masteri Lakeside"])
    district: Optional[str] = Field(None, examples=["Gia Lam"])
    building: Optional[str] = Field("L3", examples=["L3"])
    axis_code: Optional[str] = Field(None, examples=["01"])
    area_m2: float = Field(..., ge=24.0, le=280.0, examples=[82.1])
    bedrooms: int = Field(..., ge=1, le=5, examples=[3])
    bathrooms: int = Field(2, ge=1, le=4, examples=[2])
    floor: int = Field(..., ge=1, le=60, examples=[31])
    balcony_direction: str = Field("Đông Bắc")
    furniture: str = Field("Nguyên bản CĐT")
    legal_status: str = Field("Hợp đồng mua bán (chờ sổ)")
    view_type: str = Field("View thành phố thoáng")
    payment_plan: str = Field("Thanh toán sớm (TTS)")
    htls_months_remaining: Optional[int] = Field(None, ge=0, le=36)
    is_corner: int = Field(0, ge=0, le=1)
    near_trash_room: Optional[int] = Field(None, ge=0, le=1)
    near_elevator: Optional[int] = Field(None, ge=0, le=1)
    corridor_facing: Optional[int] = Field(None, ge=0, le=1)
    is_irregular_layout: Optional[int] = Field(None, ge=0, le=1)
    obstructed_inner_view: Optional[int] = Field(None, ge=0, le=1)
    facing_active_construction: Optional[int] = Field(None, ge=0, le=1)
    future_blocking_prob: Optional[float] = Field(None, ge=0.0, le=1.0)
    expected_opposite_max_floors: Optional[int] = Field(None, ge=0, le=60)
    units_per_floor: Optional[int] = Field(None, ge=4, le=45)
    launch_price_m2: Optional[float] = Field(None, gt=5.0, le=250.0)
    asking_price_billion: Optional[float] = Field(None, gt=0.0, le=80.0)
    horizon_years: int = Field(5, ge=1, le=5)


class FacebookPostRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=10,
        examples=[
            "Masteri Lakeside 3PN căn góc tòa U38A căn 3101, 82.1m2 thông thủy, ban công Đông Bắc, "
            "nguyên bản CĐT, HĐMB thanh toán sớm, giá 5.95 tỷ thu về"
        ],
    )
    horizon_years: int = Field(5, ge=1, le=5)


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/projects")
def list_projects() -> Dict[str, Any]:
    flagship_set = set(FLAGSHIP_PROJECTS)
    projects: List[Dict[str, Any]] = [
        {
            "name": p.name,
            "district": p.district,
            "ward": p.ward,
            "developer": p.developer,
            "handover_year": p.handover_year,
            "max_floors": p.max_floors,
            "buildings": list(p.buildings),
            "has_unit_inventory": p.name in flagship_set,
        }
        for p in HANOI_PROJECTS
    ]
    return {
        "districts": DISTRICTS,
        "flagship_projects": FLAGSHIP_PROJECTS,
        "projects": projects,
        "options": {
            "directions": DIRECTIONS,
            "furniture": FURNITURE_LEVELS,
            "legal_statuses": LEGAL_STATUSES,
            "view_types": VIEW_TYPES,
            "payment_plans": PAYMENT_PLANS,
        },
    }


@app.get("/api/inventory")
def get_building_inventory(
    project_name: str = Query(..., description="Tên dự án"),
    building: str = Query(..., description="Tên tòa nhà"),
) -> Dict[str, Any]:
    """Return typical floor plan, launch date/price, and ranked unit axes for a tower."""
    return get_building_inventory_payload(project_name, building)


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    metrics_file = MODELS_DIR / "metrics.json"
    if metrics_file.exists():
        return json.loads(metrics_file.read_text(encoding="utf-8"))
    avm = get_avm()
    return avm.metrics


@app.post("/api/predict")
def predict_valuation(req: ValuationRequest) -> Dict[str, Any]:
    try:
        avm = get_avm()
        return avm.predict(
            unit=req.model_dump(exclude={"asking_price_billion", "horizon_years"}),
            asking_price_billion=req.asking_price_billion,
            horizon_years=req.horizon_years,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict-facebook")
def predict_from_facebook(req: FacebookPostRequest) -> Dict[str, Any]:
    try:
        avm = get_avm()
        return avm.predict_from_facebook_post(req.text, horizon_years=req.horizon_years)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
