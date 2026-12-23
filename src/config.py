"""Domain configuration for Hanoi Apartment AVM (inspired by OneHousing AVM).

Contains real Hanoi apartment projects, geographic coordinates, handover years,
developer tiers, and major Points of Interest (POIs) such as CBD, Metro stations,
parks, hospitals, and universities.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_VERIFIED_DIR = ROOT_DIR / "data" / "verified"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"


@dataclass(frozen=True)
class ProjectInfo:
    name: str
    aliases: Tuple[str, ...]
    district: str
    ward: str
    lat: float
    lon: float
    handover_year: int
    developer: str
    developer_tier: int  # 1 = Top tier (Vinhomes, Masterise, CapitaLand, Sun...), 2 = Strong, 3 = Standard
    max_floors: int
    amenity_score: float  # 1.0 - 10.0 (internal parks, pool, mall, parking, schools)
    base_price_m2_2026: float  # Reference market baseline (million VND/m2, Q4 2026)
    buildings: Tuple[str, ...]


# Reference Points of Interest (POIs) in Hanoi (lat, lon)
HANOI_CBD = (21.0285, 105.8542)  # Ho Hoan Kiem

HANOI_METRO_STATIONS: Dict[str, Tuple[float, float]] = {
    "Ga Cat Linh": (21.0283, 105.8266),
    "Ga Thai Ha": (21.0125, 105.8213),
    "Ga Lang": (21.0050, 105.8152),
    "Ga Thuong Dinh": (20.9977, 105.8114),
    "Ga Vanh Dai 3": (20.9906, 105.8021),
    "Ga Phung Khoang": (20.9854, 105.7924),
    "Ga Van Quan": (20.9781, 105.7834),
    "Ga Ha Dong": (20.9708, 105.7755),
    "Ga Yen Nghia": (20.9502, 105.7478),
    "Ga Nhon": (21.0537, 105.7366),
    "Ga Cau Dien": (21.0410, 105.7647),
    "Ga Le Duc Tho": (21.0365, 105.7793),
    "Ga Dai Hoc Quoc Gia": (21.0365, 105.7835),
    "Ga Chua Ha": (21.0355, 105.7944),
    "Ga Cau Giay": (21.0292, 105.8035),
}

HANOI_PARKS: Dict[str, Tuple[float, float]] = {
    "Cong vien Thong Nhat": (21.0127, 105.8435),
    "Cong vien Cau Giay": (21.0273, 105.7905),
    "Cong vien Nghia Do": (21.0411, 105.7966),
    "Cong vien Hoa Binh": (21.0644, 105.7867),
    "Cong vien Yen So": (20.9647, 105.8623),
    "Cong vien Thien Van Hoc": (20.9857, 105.7524),
    "Cong vien Trung Tam Smart City": (21.0049, 105.7418),
    "Ho Tay": (21.0583, 105.8236),
    "Ho Linh Dam": (20.9669, 105.8295),
    "Cong vien Ho dieu hoa Gia Lam": (21.0085, 105.9405),
}

HANOI_HOSPITALS: Dict[str, Tuple[float, float]] = {
    "Benh vien Bach Mai": (21.0023, 105.8409),
    "Benh vien Viet Duc": (21.0289, 105.8466),
    "Benh vien Vinmec Times City": (20.9963, 105.8673),
    "Benh vien Hong Ngoc My Dinh": (21.0148, 105.7623),
    "Benh vien 108": (21.0182, 105.8603),
    "Benh vien E": (21.0484, 105.7897),
    "Benh vien 103": (20.9685, 105.7896),
}

HANOI_PROJECTS: List[ProjectInfo] = [
    # --- Nam Tu Liem ---
    ProjectInfo(
        name="Vinhomes Smart City",
        aliases=("smart city", "vhsc", "vin smart", "vinhomes tay mo", "vin tay mo"),
        district="Nam Tu Liem",
        ward="Tay Mo",
        lat=21.0045, lon=105.7438,
        handover_year=2021, developer="Vinhomes", developer_tier=1,
        max_floors=38, amenity_score=9.2, base_price_m2_2026=76.0,
        buildings=("S1.01", "S1.02", "S2.01", "S2.05", "S3.01", "S4.01", "TK1", "TK2", "SA2", "GS1", "GS3"),
    ),
    ProjectInfo(
        name="Masteri West Heights",
        aliases=("masteri west heights", "mwh", "masteri smart city", "west heights"),
        district="Nam Tu Liem",
        ward="Tay Mo",
        lat=21.0061, lon=105.7412,
        handover_year=2023, developer="Masterise Homes", developer_tier=1,
        max_floors=39, amenity_score=9.5, base_price_m2_2026=92.0,
        buildings=("West A", "West B", "West C", "West D"),
    ),
    ProjectInfo(
        name="The Matrix One",
        aliases=("matrix one", "the matrix one", "matrix me tri"),
        district="Nam Tu Liem",
        ward="Me Tri",
        lat=21.0112, lon=105.7728,
        handover_year=2022, developer="MIK Group", developer_tier=1,
        max_floors=44, amenity_score=9.1, base_price_m2_2026=108.0,
        buildings=("Tòa A", "Tòa B"),
    ),
    ProjectInfo(
        name="Vinhomes West Point",
        aliases=("west point", "vhwp", "vinhomes do duc duc"),
        district="Nam Tu Liem",
        ward="Me Tri",
        lat=21.0093, lon=105.7852,
        handover_year=2020, developer="Vinhomes", developer_tier=1,
        max_floors=39, amenity_score=8.9, base_price_m2_2026=98.0,
        buildings=("W1", "W2", "W3"),
    ),
    ProjectInfo(
        name="Vinhomes Skylake",
        aliases=("skylake", "vinhomes pham hung", "vhsl"),
        district="Nam Tu Liem",
        ward="My Dinh 1",
        lat=21.0198, lon=105.7812,
        handover_year=2019, developer="Vinhomes", developer_tier=1,
        max_floors=41, amenity_score=9.0, base_price_m2_2026=104.0,
        buildings=("S1", "S2", "S3"),
    ),
    ProjectInfo(
        name="Vinhomes Gardenia",
        aliases=("gardenia", "ham nghi", "vinhomes my dinh"),
        district="Nam Tu Liem",
        ward="Cau Dien",
        lat=21.0318, lon=105.7642,
        handover_year=2018, developer="Vinhomes", developer_tier=1,
        max_floors=39, amenity_score=8.8, base_price_m2_2026=86.0,
        buildings=("A1", "A2", "A3"),
    ),
    ProjectInfo(
        name="The Zei My Dinh",
        aliases=("the zei", "zei my dinh", "le duc tho"),
        district="Nam Tu Liem",
        ward="My Dinh 2",
        lat=21.0315, lon=105.7695,
        handover_year=2021, developer="HD Mon", developer_tier=2,
        max_floors=42, amenity_score=8.6, base_price_m2_2026=95.0,
        buildings=("Tháp A", "Tháp B"),
    ),
    # --- Gia Lam ---
    ProjectInfo(
        name="Vinhomes Ocean Park",
        aliases=("ocean park", "vhop", "vin gia lam", "ocean park 1", "op1"),
        district="Gia Lam",
        ward="Da Ton",
        lat=20.9958, lon=105.9432,
        handover_year=2021, developer="Vinhomes", developer_tier=1,
        max_floors=31, amenity_score=9.3, base_price_m2_2026=58.0,
        buildings=("S1.01", "S1.05", "S2.02", "S2.08", "S2.16", "R1.02", "P1", "P2", "ZR1"),
    ),
    ProjectInfo(
        name="Masteri Waterfront",
        aliases=("masteri waterfront", "mwf", "waterfront ocean park"),
        district="Gia Lam",
        ward="Da Ton",
        lat=20.9964, lon=105.9461,
        handover_year=2023, developer="Masterise Homes", developer_tier=1,
        max_floors=37, amenity_score=9.5, base_price_m2_2026=70.0,
        buildings=("M1", "M2", "M3", "H1", "H2", "H3"),
    ),
    ProjectInfo(
        name="Masteri Lakeside",
        aliases=(
            "masteri lakeside",
            "lakeside ocean park",
            "the liberty",
            "the harmony",
            "the majesty",
            "lakeside gia lam",
            "lakeside",
        ),
        district="Gia Lam",
        ward="Trau Quy",
        lat=21.0052, lon=105.9428,
        handover_year=2027, developer="Masterise Homes", developer_tier=1,
        max_floors=38, amenity_score=9.4, base_price_m2_2026=73.5,
        buildings=("L1", "L2", "L3"),
    ),
    # --- Hai Ba Trung ---
    ProjectInfo(
        name="Vinhomes Times City",
        aliases=("times city", "time city", "park hill", "minh khai", "times"),
        district="Hai Ba Trung",
        ward="Vinh Tuy",
        lat=20.9949, lon=105.8682,
        handover_year=2016, developer="Vinhomes", developer_tier=1,
        max_floors=35, amenity_score=9.4, base_price_m2_2026=96.0,
        buildings=("T1", "T4", "T6", "T8", "T11", "T18", "Park 1", "Park 5", "Park 8", "Park 11"),
    ),
    ProjectInfo(
        name="Imperia Sky Garden",
        aliases=("imperia sky garden", "imperia minh khai", "423 minh khai"),
        district="Hai Ba Trung",
        ward="Vinh Tuy",
        lat=20.9966, lon=105.8669,
        handover_year=2019, developer="MIK Group", developer_tier=1,
        max_floors=27, amenity_score=8.7, base_price_m2_2026=88.0,
        buildings=("Sky A", "Sky B", "Sky C", "Sky D"),
    ),
    ProjectInfo(
        name="Hinode City",
        aliases=("hinode city", "hinode minh khai", "201 minh khai"),
        district="Hai Ba Trung",
        ward="Minh Khai",
        lat=20.9971, lon=105.8622,
        handover_year=2020, developer="WTO", developer_tier=2,
        max_floors=26, amenity_score=8.5, base_price_m2_2026=92.0,
        buildings=("Hi-Mark", "Asahi", "Sachi"),
    ),
    ProjectInfo(
        name="Sun Grand City Ancora",
        aliases=("ancora", "sun ancora", "luong yen", "sun grand city"),
        district="Hai Ba Trung",
        ward="Bach Dang",
        lat=21.0124, lon=105.8639,
        handover_year=2018, developer="Sun Group", developer_tier=1,
        max_floors=25, amenity_score=9.1, base_price_m2_2026=122.0,
        buildings=("T1", "T2", "T3"),
    ),
    # --- Thanh Xuan ---
    ProjectInfo(
        name="Vinhomes Royal City",
        aliases=("royal city", "royal", "72 nguyen trai", "vin royal"),
        district="Thanh Xuan",
        ward="Thuong Dinh",
        lat=21.0031, lon=105.8155,
        handover_year=2014, developer="Vinhomes", developer_tier=1,
        max_floors=35, amenity_score=9.3, base_price_m2_2026=102.0,
        buildings=("R1", "R2", "R3", "R4", "R5", "R6"),
    ),
    ProjectInfo(
        name="Imperia Garden",
        aliases=("imperia garden", "203 nguyen huy tuong", "143 nguyen tuan"),
        district="Thanh Xuan",
        ward="Thanh Xuan Trung",
        lat=20.9979, lon=105.8038,
        handover_year=2017, developer="MIK Group", developer_tier=1,
        max_floors=35, amenity_score=8.6, base_price_m2_2026=86.0,
        buildings=("A", "B", "C", "D"),
    ),
    ProjectInfo(
        name="Thanh Xuan Complex",
        aliases=("thanh xuan complex", "24t3 hapulico", "hapulico"),
        district="Thanh Xuan",
        ward="Thanh Xuan Trung",
        lat=20.9992, lon=105.8068,
        handover_year=2018, developer="Hapulico", developer_tier=2,
        max_floors=24, amenity_score=8.3, base_price_m2_2026=84.0,
        buildings=("24T3", "17T1", "21T2"),
    ),
    ProjectInfo(
        name="GoldSeason 47 Nguyen Tuan",
        aliases=("goldseason", "gold season", "47 nguyen tuan"),
        district="Thanh Xuan",
        ward="Thanh Xuan Trung",
        lat=20.9958, lon=105.8045,
        handover_year=2019, developer="TNR Holdings", developer_tier=2,
        max_floors=35, amenity_score=8.2, base_price_m2_2026=80.0,
        buildings=("Autumn", "Summer 2", "Spring"),
    ),
    ProjectInfo(
        name="BRG Diamond Residence",
        aliases=("brg diamond", "25 le van luong", "brg le van luong"),
        district="Thanh Xuan",
        ward="Nhan Chinh",
        lat=21.0046, lon=105.8041,
        handover_year=2022, developer="BRG Group", developer_tier=1,
        max_floors=35, amenity_score=8.9, base_price_m2_2026=112.0,
        buildings=("Tòa 1", "Tòa 2"),
    ),
    # --- Cau Giay ---
    ProjectInfo(
        name="Vinhomes D'Capitale",
        aliases=("d'capitale", "dcapitale", "tran duy hung", "vin tran duy hung"),
        district="Cau Giay",
        ward="Trung Hoa",
        lat=21.0072, lon=105.7948,
        handover_year=2019, developer="Vinhomes", developer_tier=1,
        max_floors=45, amenity_score=9.2, base_price_m2_2026=105.0,
        buildings=("C1", "C2", "C3", "C5", "C6", "C7"),
    ),
    ProjectInfo(
        name="Mandarin Garden",
        aliases=("mandarin garden", "mandarin hoang minh giam", "hoa phat mandarin"),
        district="Cau Giay",
        ward="Trung Hoa",
        lat=21.0053, lon=105.7985,
        handover_year=2014, developer="Hoa Phat", developer_tier=1,
        max_floors=29, amenity_score=8.8, base_price_m2_2026=98.0,
        buildings=("A", "B", "C", "D"),
    ),
    ProjectInfo(
        name="The Park Home",
        aliases=("the park home", "park home cau giay", "thanh thai"),
        district="Cau Giay",
        ward="Dich Vong",
        lat=21.0268, lon=105.7915,
        handover_year=2021, developer="Handico 52", developer_tier=2,
        max_floors=29, amenity_score=8.5, base_price_m2_2026=94.0,
        buildings=("Tòa chính",),
    ),
    ProjectInfo(
        name="Discovery Complex",
        aliases=("discovery complex", "302 cau giay"),
        district="Cau Giay",
        ward="Dich Vong",
        lat=21.0352, lon=105.7938,
        handover_year=2018, developer="Kinh Do TCI", developer_tier=2,
        max_floors=54, amenity_score=8.4, base_price_m2_2026=86.0,
        buildings=("Tháp A",),
    ),
    ProjectInfo(
        name="Ha Do Park View",
        aliases=("ha do park view", "hado dich vong"),
        district="Cau Giay",
        ward="Dich Vong",
        lat=21.0281, lon=105.7924,
        handover_year=2015, developer="Ha Do Group", developer_tier=2,
        max_floors=32, amenity_score=8.4, base_price_m2_2026=85.0,
        buildings=("Tòa A",),
    ),
    # --- Tay Ho & Bac Tu Liem ---
    ProjectInfo(
        name="Starlake Tay Ho Tay",
        aliases=("starlake", "tay ho tay", "h9 starlake"),
        district="Bac Tu Liem",
        ward="Xuan Tao",
        lat=21.0558, lon=105.7962,
        handover_year=2021, developer="Daewoo E&C", developer_tier=1,
        max_floors=24, amenity_score=9.5, base_price_m2_2026=138.0,
        buildings=("901", "902", "903"),
    ),
    ProjectInfo(
        name="Sunshine Riverside",
        aliases=("sunshine riverside", "ciputra sunshine", "phu thuong"),
        district="Tay Ho",
        ward="Phu Thuong",
        lat=21.0764, lon=105.8058,
        handover_year=2019, developer="Sunshine Group", developer_tier=2,
        max_floors=34, amenity_score=8.6, base_price_m2_2026=88.0,
        buildings=("R1", "R2", "R3"),
    ),
    ProjectInfo(
        name="Lumi / Heritage West Lake",
        aliases=("heritage west lake", "capita land tay ho", "lac long quan"),
        district="Tay Ho",
        ward="Phu Thuong",
        lat=21.0725, lon=105.8124,
        handover_year=2024, developer="CapitaLand", developer_tier=1,
        max_floors=25, amenity_score=9.4, base_price_m2_2026=155.0,
        buildings=("Soho", "Residence"),
    ),
    ProjectInfo(
        name="Goldmark City",
        aliases=("goldmark city", "goldmark", "136 ho tung mau"),
        district="Bac Tu Liem",
        ward="Phu Dien",
        lat=21.0412, lon=105.7689,
        handover_year=2018, developer="TNR Holdings", developer_tier=2,
        max_floors=40, amenity_score=8.5, base_price_m2_2026=74.0,
        buildings=("Ruby 1", "Ruby 2", "Ruby 3", "Sapphire 1", "Sapphire 2", "Sapphire 4"),
    ),
    ProjectInfo(
        name="Ngoai Giao Doan",
        aliases=("ngoai giao doan", "n01t3", "n03t5", "n04b", "xuan tao"),
        district="Bac Tu Liem",
        ward="Xuan Tao",
        lat=21.0628, lon=105.7955,
        handover_year=2019, developer="Hancorp", developer_tier=2,
        max_floors=28, amenity_score=8.4, base_price_m2_2026=84.0,
        buildings=("N01-T3", "N01-T8", "N02-T3", "N03-T5", "N04-T1"),
    ),
    # --- Ba Dinh & Dong Da ---
    ProjectInfo(
        name="Vinhomes Metropolis",
        aliases=("metropolis", "lieu giai", "vin lieu giai", "29 lieu giai"),
        district="Ba Dinh",
        ward="Ngoc Khanh",
        lat=21.0315, lon=105.8143,
        handover_year=2019, developer="Vinhomes", developer_tier=1,
        max_floors=45, amenity_score=9.6, base_price_m2_2026=152.0,
        buildings=("M1", "M2", "M3"),
    ),
    ProjectInfo(
        name="Vinhomes Nguyen Chi Thanh",
        aliases=("vinhomes nguyen chi thanh", "54a nguyen chi thanh"),
        district="Dong Da",
        ward="Lang Thuong",
        lat=21.0226, lon=105.8091,
        handover_year=2016, developer="Vinhomes", developer_tier=1,
        max_floors=30, amenity_score=9.2, base_price_m2_2026=125.0,
        buildings=("Tòa A",),
    ),
    ProjectInfo(
        name="Mipec Tower 229 Tay Son",
        aliases=("mipec tay son", "229 tay son", "mipec tower"),
        district="Dong Da",
        ward="Nga Tu So",
        lat=21.0061, lon=105.8235,
        handover_year=2012, developer="Mipec", developer_tier=2,
        max_floors=27, amenity_score=8.3, base_price_m2_2026=88.0,
        buildings=("Tòa A", "Tòa B"),
    ),
    # --- Ha Dong ---
    ProjectInfo(
        name="The Terra An Hung",
        aliases=("terra an hung", "the terra", "an hung"),
        district="Ha Dong",
        ward="La Khe",
        lat=20.9772, lon=105.7568,
        handover_year=2021, developer="Van Phu Invest", developer_tier=2,
        max_floors=45, amenity_score=8.3, base_price_m2_2026=64.0,
        buildings=("V1", "V2", "V3"),
    ),
    ProjectInfo(
        name="Anland Complex Duong Noi",
        aliases=("anland", "anland complex", "duong noi", "nam cuong"),
        district="Ha Dong",
        ward="Duong Noi",
        lat=20.9835, lon=105.7549,
        handover_year=2019, developer="Nam Cuong", developer_tier=2,
        max_floors=25, amenity_score=8.2, base_price_m2_2026=61.0,
        buildings=("Anland 1", "Anland 2", "Anland Lakeview"),
    ),
    ProjectInfo(
        name="Seasons Avenue",
        aliases=("seasons avenue", "mo lao", "capitaland ha dong"),
        district="Ha Dong",
        ward="Mo Lao",
        lat=20.9831, lon=105.7838,
        handover_year=2018, developer="CapitaLand", developer_tier=1,
        max_floors=40, amenity_score=8.9, base_price_m2_2026=76.0,
        buildings=("S1", "S2", "S3", "S4"),
    ),
    # --- Hoang Mai & Long Bien ---
    ProjectInfo(
        name="Gamuda Gardens (The Zen)",
        aliases=("gamuda", "the zen", "the two", "gamuda gardens"),
        district="Hoang Mai",
        ward="Tran Phu",
        lat=20.9678, lon=105.8712,
        handover_year=2019, developer="Gamuda Land", developer_tier=1,
        max_floors=35, amenity_score=8.7, base_price_m2_2026=70.0,
        buildings=("Zen A", "Zen B", "Zen C", "The Two"),
    ),
    ProjectInfo(
        name="New Horizon City 87 Linh Nam",
        aliases=("new horizon", "new horizon city", "87 linh nam", "chung cu 87 linh nam", "nhc 87 linh nam"),
        district="Hoang Mai",
        ward="Mai Dong",
        lat=20.9905, lon=105.8705,
        handover_year=2018, developer="Vinaenco", developer_tier=2,
        max_floors=30, amenity_score=7.8, base_price_m2_2026=76.5,
        buildings=("N01", "N02", "N03", "HH01"),
    ),
    ProjectInfo(
        name="HH Linh Dam",
        aliases=("hh linh dam", "hh1", "hh2", "hh3", "hh4", "linh dam"),
        district="Hoang Mai",
        ward="Hoang Liet",
        lat=20.9642, lon=105.8261,
        handover_year=2016, developer="Muong Thanh", developer_tier=3,
        max_floors=41, amenity_score=6.8, base_price_m2_2026=44.0,
        buildings=("HH1A", "HH1B", "HH2A", "HH3C", "HH4A"),
    ),
    ProjectInfo(
        name="Mipec Riverside Long Bien",
        aliases=("mipec long bien", "mipec riverside", "ngoc thuy"),
        district="Long Bien",
        ward="Ngoc Lam",
        lat=21.0445, lon=105.8648,
        handover_year=2016, developer="Mipec", developer_tier=2,
        max_floors=35, amenity_score=8.5, base_price_m2_2026=78.0,
        buildings=("Tháp A", "Tháp B"),
    ),
    ProjectInfo(
        name="Berriver Jardin Long Bien",
        aliases=("berriver", "berriver jardin", "390 nguyen van cu"),
        district="Long Bien",
        ward="Bo De",
        lat=21.0428, lon=105.8756,
        handover_year=2021, developer="BRG Group", developer_tier=1,
        max_floors=20, amenity_score=8.3, base_price_m2_2026=74.0,
        buildings=("N01", "N02", "N03", "N04"),
    ),
]

PROJECT_BY_NAME: Dict[str, ProjectInfo] = {p.name: p for p in HANOI_PROJECTS}
DISTRICTS: List[str] = sorted({p.district for p in HANOI_PROJECTS})

DIRECTIONS = [
    "Đông Nam",
    "Nam",
    "Đông",
    "Đông Bắc",
    "Bắc",
    "Tây Nam",
    "Tây Bắc",
    "Tây",
]

FURNITURE_LEVELS = [
    "Nguyên bản CĐT",
    "Cơ bản",
    "Đầy đủ nội thất",
    "Nội thất cao cấp",
]

LEGAL_STATUSES = [
    "Sổ đỏ / Sổ hồng lâu dài",
    "Hợp đồng mua bán (chờ sổ)",
    "Sở hữu 50 năm",
]

VIEW_TYPES = [
    "View nội khu / công viên",
    "View hồ / sông",
    "View thành phố thoáng",
    "View đường lớn / chắn view",
]

PAYMENT_PLANS = [
    "Tiêu chuẩn",
    "Thanh toán sớm (TTS)",
    "Vay HTLS 0%",
]
