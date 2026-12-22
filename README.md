# Hanoi Apartment AVM — Mô hình Machine Learning Định Giá Chung Cư Hà Nội

Hệ thống **Automated Valuation Model (AVM)** định giá chung cư dự án tại Hà Nội, thiết kế tham khảo kiến trúc 5 trụ cột của công cụ định giá [OneHousing](https://onehousing.vn/cong-cu/dinh-gia), kết hợp dữ liệu từ **Batdongsan.com.vn** và **các bài đăng rao bán trên Facebook**.

## Kiến trúc Hybrid AVM (Tham khảo OneHousing)

1. **Vị trí & Đặc điểm căn hộ:** Quận/huyện, dự án, tòa nhà, diện tích thông thủy, số phòng ngủ/vệ sinh, tầng (tỷ lệ tầng, tầng đẹp, tầng thấp, tầng 4/13), căn góc, hướng ban công, tình trạng nội thất, pháp lý (sổ đỏ / HĐMB / 50 năm), tầm nhìn (view).
2. **Giá trị tham chiếu — Comparable Sales (`CompsEngine`):** Tìm top-K căn hộ tương đồng nhất cùng dự án/quận, có trọng số theo độ tương đồng đặc trưng và suy giảm theo thời gian đăng tin (đảm bảo **causal / không rò rỉ dữ liệu tương lai** khi huấn luyện).
3. **Tiện ích xung quanh (Spatial / POI):** Khoảng cách Haversine đến Hồ Hoàn Kiếm (CBD), ga Metro gần nhất (tuyến Cát Linh – Hà Đông & Nhổn – Ga Hà Nội), công viên, bệnh viện và điểm tiện ích nội khu.
4. **Xu hướng thị trường:** Chỉ số thời gian, mùa vụ và trọng số mẫu giảm dần theo thời gian (recency weighting) để bám sát mặt bằng giá mới nhất.
5. **Thời điểm bàn giao & Chủ đầu tư:** Năm bàn giao, tuổi công trình và phân hạng chủ đầu tư.

### Mô hình & Giải thích
- **Point Estimate:** `LightGBMRegressor` dự đoán `log(giá/m²)`.
- **Khoảng giá tin cậy:** `LightGBM Quantile Regression` (`P10` – `P90`).
- **Giải thích kết quả:** `SHAP TreeExplainer` quy đổi trực tiếp sang tác động `± triệu/m²` cho từng yếu tố.
- **Dự báo quỹ đạo giá tương lai (1–5 năm):** Mô phỏng 4 kịch bản cho nhà đầu tư dựa trên 3 cơn sóng lịch sử chung cư Hà Nội (**2011** đảo chiều lãi suất cao, **2022** siết tín dụng đi ngang rồi bật lại, **2024** tăng nóng khan hiếm nguồn cung, và **Kịch bản Cơ sở** trọng số chu kỳ), hiệu chỉnh theo alpha/beta riêng của từng dự án (gần Metro/CBD, hạng CĐT, tuổi nhà, pháp lý) kèm ước tính **CAGR lãi vốn, lợi suất cho thuê ròng và Stress-test drawdown**.
- **Facebook NLP Parser:** Tự động bóc tách bài rao bán văn bản tự do trên Facebook (`2PN+1`, `68.5m2`, `BC ĐN`, `SĐCC`, `giá 5.25 tỷ`...) sang dữ liệu có cấu trúc và so sánh giá chủ rao với giá thị trường.

## Cấu trúc dự án

```text
hanoi-apartment-avm/
├── src/
│   ├── config.py                   # Danh mục 38 dự án chung cư Hà Nội, tọa độ & POIs
│   ├── data/
│   │   ├── bds_loader.py           # Nạp & chuẩn hóa CSV từ Batdongsan.com.vn + JSONL Facebook
│   │   ├── facebook_parser.py      # Bộ bóc tách NLP/Regex cho bài đăng Facebook tiếng Việt
│   │   ├── deduplicator.py         # Khử trùng lặp chéo nguồn & lọc giá ảo (MAD outlier filter)
│   │   └── dataset_builder.py      # Pipeline ETL & sinh dữ liệu mẫu chuẩn schema
│   ├── features/
│   │   ├── spatial_features.py     # Tính khoảng cách Haversine tới CBD, Metro, Công viên, Bệnh viện
│   │   └── avm_features.py         # Feature Engineering 5 trụ cột + CompsEngine
│   └── models/
│       ├── train_avm.py            # Huấn luyện theo temporal split (80/20) & đánh giá AVM
│       ├── trajectory_forecaster.py# Dự báo quỹ đạo giá 1–5 năm theo chu kỳ sóng 2011 / 2022 / 2024
│       └── predictor.py            # Inference engine (Structured + Facebook post + SHAP + Comps + Forecast)
├── app/
│   ├── api.py                      # FastAPI REST API
│   └── static/index.html           # Giao diện Web App định giá tương tự OneHousing
└── tests/
    └── test_pipeline.py            # Unit & integration tests
```

## Hướng dẫn sử dụng

```bash
# 1. Cài đặt thư viện
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Chạy ETL (dùng dữ liệu mẫu có sẵn hoặc truyền file CSV Batdongsan / JSONL Facebook thật của bạn)
python -m src.data.dataset_builder --generate
# Hoặc nạp dữ liệu thật:
# python -m src.data.dataset_builder --bds-csv path/to/bds.csv --fb-jsonl path/to/fb_posts.jsonl

# 3. Huấn luyện mô hình AVM & đánh giá out-of-time
python -m src.models.train_avm

# 4. Chạy bộ kiểm thử
pytest -v

# 5. Khởi chạy Web App & API
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

## Định dạng nạp dữ liệu thật của bạn

- **Batdongsan.com.vn CSV:** Hỗ trợ cột tiếng Việt (`tieu_de`, `du_an`, `dien_tich`, `gia`, `so_phong_ngu`, `tang`, `huong_ban_cong`, `noi_that`, `phap_ly`, `ngay_dang`) hoặc tiếng Anh (`title`, `project_name`, `area_m2`, `price_text`...).
- **Facebook JSONL:** Mỗi dòng là một JSON object `{"post_id": "...", "posted_date": "2026-12-18", "text": "nội dung bài rao..."}`.
