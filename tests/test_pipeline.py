"""Unit and integration tests for Hanoi Apartment AVM pipeline, parsers, and FastAPI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api import app
from src.data.facebook_parser import parse_facebook_post
from src.models.predictor import HanoiApartmentAVM


def test_facebook_parser_extracts_all_fields() -> None:
    text = (
        "CHÍNH CHỦ CẦN BÁN GẤP căn góc 2PN 2VS 68,5m2 tòa S2.05 Vinhomes Smart City, "
        "tầng 18, BC ĐN, view công viên, full nội thất cao cấp, SĐCC, giá 5.25 tỷ"
    )
    parsed = parse_facebook_post(text, posted_date="2026-12-15")
    assert parsed["project_name"] == "Vinhomes Smart City"
    assert parsed["district"] == "Nam Tu Liem"
    assert parsed["building"] == "S2.05"
    assert parsed["area_m2"] == 68.5
    assert parsed["bedrooms"] == 2
    assert parsed["bathrooms"] == 2
    assert parsed["floor"] == 18
    assert parsed["balcony_direction"] == "Đông Nam"
    assert parsed["furniture"] == "Nội thất cao cấp"
    assert parsed["legal_status"] == "Sổ đỏ / Sổ hồng lâu dài"
    assert parsed["is_corner"] == 1
    assert parsed["total_price_billion"] == 5.25
    assert parsed["price_per_m2"] is not None


def test_facebook_parser_compound_price_and_missing_price() -> None:
    p1 = parse_facebook_post("Bán căn Times City tòa Park 5, 80m2, 2PN, tầng 12, giá 7 tỷ 850")
    assert p1["project_name"] == "Vinhomes Times City"
    assert p1["total_price_billion"] == 7.85

    p2 = parse_facebook_post("Bán căn 2PN 70m2 Vinhomes Ocean Park, giá tốt inbox trực tiếp")
    assert p2["project_name"] == "Vinhomes Ocean Park"
    assert p2["total_price_billion"] is None


def test_avm_predictor_structured_and_monotonic() -> None:
    avm = HanoiApartmentAVM()
    res = avm.predict(
        {
            "project_name": "Vinhomes Smart City",
            "district": "Nam Tu Liem",
            "building": "S2.05",
            "area_m2": 68.5,
            "bedrooms": 2,
            "bathrooms": 2,
            "floor": 18,
            "balcony_direction": "Đông Nam",
            "furniture": "Đầy đủ nội thất",
            "legal_status": "Sổ đỏ / Sổ hồng lâu dài",
            "view_type": "View nội khu / công viên",
            "is_corner": 1,
        },
        asking_price_billion=5.5,
    )
    v = res["valuation"]
    assert v["price_m2_low"] < v["price_per_m2_million"] < v["price_m2_high"]
    assert v["total_price_low_billion"] < v["total_price_billion"] < v["total_price_high_billion"]
    assert 60.0 <= v["confidence_score"] <= 99.0
    assert len(res["comps"]) >= 3
    assert len(res["shap_drivers"]) >= 3
    assert res["asking_analysis"] is not None

    fc = res["trajectory_forecast"]
    assert set(fc["scenarios"].keys()) == {"base", "wave_2024", "wave_2022", "wave_2011"}
    assert len(fc["scenarios"]["base"]["points"]) == 6  # 2026 + 5 years
    assert fc["scenarios"]["wave_2024"]["summary_metrics"]["end_total_billion"] > fc["scenarios"]["wave_2011"]["summary_metrics"]["end_total_billion"]
    assert fc["scenarios"]["wave_2011"]["summary_metrics"]["max_drawdown_pct"] < 0
    assert 2.5 <= fc["structural_profile"]["net_rental_yield_pct"] <= 6.0


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200

    proj_resp = client.get("/api/projects")
    assert proj_resp.status_code == 200
    assert len(proj_resp.json()["projects"]) >= 35

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()["hybrid_avm_metrics"]
    assert m["mdape_pct"] < 6.0
    assert m["r2"] > 0.90

    pred_resp = client.post(
        "/api/predict",
        json={
            "project_name": "Vinhomes Times City",
            "building": "Park 5",
            "area_m2": 82.0,
            "bedrooms": 2,
            "bathrooms": 2,
            "floor": 16,
            "balcony_direction": "Đông Nam",
            "furniture": "Đầy đủ nội thất",
            "legal_status": "Sổ đỏ / Sổ hồng lâu dài",
            "view_type": "View nội khu / công viên",
            "is_corner": 0,
            "asking_price_billion": 8.0,
            "horizon_years": 5,
        },
    )
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["valuation"]["total_price_billion"] > 5.0
    assert body["asking_analysis"]["verdict"]
    assert "wave_2011" in body["trajectory_forecast"]["scenarios"]
    assert "wave_2022" in body["trajectory_forecast"]["scenarios"]
    assert "wave_2024" in body["trajectory_forecast"]["scenarios"]

    fb_resp = client.post(
        "/api/predict-facebook",
        json={
            "text": "Chính chủ bán gấp căn 2PN 72m2 Vinhomes Ocean Park tòa S2.08 tầng 15, BC Đông Nam, full nội thất, sổ đỏ, giá 4.5 tỷ"
        },
    )
    assert fb_resp.status_code == 200
    fb_body = fb_resp.json()
    assert fb_body["error"] is None
    assert fb_body["valuation_result"]["valuation"]["price_per_m2_million"] > 40.0
    assert fb_body["valuation_result"]["trajectory_forecast"]["horizon_years"] == 5


def test_unit_inventory_and_micro_layout_valuation(tmp_path) -> None:
    from src.data.launch_sheet_loader import load_launch_sheet_csv

    client = TestClient(app)

    inv_resp = client.get("/api/inventory", params={"project_name": "Vinhomes Smart City", "building": "S2.05"})
    assert inv_resp.status_code == 200
    inv = inv_resp.json()
    assert inv["has_unit_inventory"] is True
    assert inv["units_per_floor"] == 19
    assert len(inv["axes"]) == 19

    # Compare VIP corner axis 01 vs near-trash-room axis 06 on exact same floor & building
    vip_resp = client.post(
        "/api/predict",
        json={
            "project_name": "Vinhomes Smart City",
            "building": "S2.05",
            "axis_code": "01",
            "area_m2": 63.6,
            "bedrooms": 2,
            "bathrooms": 2,
            "floor": 18,
            "balcony_direction": "Đông Nam",
            "furniture": "Đầy đủ nội thất",
            "legal_status": "Sổ đỏ / Sổ hồng lâu dài",
            "view_type": "View nội khu / công viên",
            "is_corner": 1,
            "near_trash_room": 0,
            "near_elevator": 0,
            "corridor_facing": 0,
            "launch_price_m2": 37.5,
        },
    )
    trash_resp = client.post(
        "/api/predict",
        json={
            "project_name": "Vinhomes Smart City",
            "building": "S2.05",
            "axis_code": "06",
            "area_m2": 54.5,
            "bedrooms": 2,
            "bathrooms": 1,
            "floor": 18,
            "balcony_direction": "Đông Nam",
            "furniture": "Đầy đủ nội thất",
            "legal_status": "Sổ đỏ / Sổ hồng lâu dài",
            "view_type": "View nội khu / công viên",
            "is_corner": 0,
            "near_trash_room": 1,
            "near_elevator": 0,
            "corridor_facing": 0,
            "launch_price_m2": 32.9,
        },
    )
    assert vip_resp.status_code == 200 and trash_resp.status_code == 200
    vip_data, trash_data = vip_resp.json(), trash_resp.json()
    assert vip_data["valuation"]["price_per_m2_million"] > trash_data["valuation"]["price_per_m2_million"]
    assert any("phòng rác" in w.lower() for w in trash_data["unit_micro_profile"]["warnings"])
    assert "Savills" in vip_data["trajectory_forecast"]["historical_data_sources"]

    # Test developer launch price sheet CSV importer
    csv_file = tmp_path / "launch_sheet.csv"
    csv_file.write_text(
        "du_an,toa,ma_can,dien_tich,ngay_mo_ban,gia_mo_ban_m2,gan_phong_rac\n"
        "Vinhomes Smart City,S2.05,01,63.6,2019-02,38.0,0\n"
        "Vinhomes Smart City,S2.05,06,54.5,2019-02,32.5,1\n"
        "Vinhomes Smart City,S2.05,08,62.9,2019-02,35.0,0\n",
        encoding="utf-8",
    )
    df_sheet = load_launch_sheet_csv(csv_file)
    assert len(df_sheet) == 3
    assert df_sheet.loc[df_sheet["axis_code"] == "01", "unit_quality_index"].iloc[0] > 1.05
    assert df_sheet.loc[df_sheet["axis_code"] == "06", "unit_quality_index"].iloc[0] < 0.95
