"""FastAPI backend for Hanoi Apartment Automated Valuation Model (OneHousing-style)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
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
    VIEW_TYPES,
)
from src.models.predictor import HanoiApartmentAVM

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Hanoi Apartment AVM API",
    description=(
        "Hệ thống định giá chung cư Hà Nội tham khảo thuật toán AVM của OneHousing "
        "(LightGBM + Quantile + Comps + SHAP + Dự báo quỹ đạo sóng 2011/2022/2024)"
    ),
    version="1.1.0",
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
    project_name: str = Field(..., examples=["Vinhomes Smart City"])
    district: Optional[str] = Field(None, examples=["Nam Tu Liem"])
    building: Optional[str] = Field("S2.05", examples=["S2.05"])
    area_m2: float = Field(..., ge=24.0, le=280.0, examples=[68.5])
    bedrooms: int = Field(..., ge=1, le=5, examples=[2])
    bathrooms: int = Field(2, ge=1, le=4, examples=[2])
    floor: int = Field(..., ge=1, le=60, examples=[18])
    balcony_direction: str = Field("Đông Nam")
    furniture: str = Field("Đầy đủ nội thất")
    legal_status: str = Field("Sổ đỏ / Sổ hồng lâu dài")
    view_type: str = Field("View nội khu / công viên")
    is_corner: int = Field(0, ge=0, le=1)
    asking_price_billion: Optional[float] = Field(None, gt=0.0, le=80.0)
    horizon_years: int = Field(5, ge=1, le=5)


class FacebookPostRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=10,
        examples=[
            "Chính chủ bán gấp căn góc 2PN 2VS 68.5m2 tòa S2.05 Vinhomes Smart City, "
            "tầng 18, ban công Đông Nam, full nội thất cao cấp, SĐCC, giá 5.25 tỷ"
        ],
    )
    horizon_years: int = Field(5, ge=1, le=5)


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/projects")
def list_projects() -> Dict[str, Any]:
    projects: List[Dict[str, Any]] = [
        {
            "name": p.name,
            "district": p.district,
            "ward": p.ward,
            "developer": p.developer,
            "handover_year": p.handover_year,
            "max_floors": p.max_floors,
            "buildings": list(p.buildings),
        }
        for p in HANOI_PROJECTS
    ]
    return {
        "districts": DISTRICTS,
        "projects": projects,
        "options": {
            "directions": DIRECTIONS,
            "furniture": FURNITURE_LEVELS,
            "legal_statuses": LEGAL_STATUSES,
            "view_types": VIEW_TYPES,
        },
    }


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
