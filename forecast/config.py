"""Cấu hình nguyên bản từ chương trình của tác giả Lê Minh Trí.

Các số ngày nghỉ là giả định đầu vào và có thể được sửa trên giao diện,
không phải lịch nghỉ được xác minh tự động.
"""

DEFAULT_HOLIDAYS = [
    {"Năm": 2023, "Tháng": 1, "Tết Âm": 7, "Lễ Nhỏ": 1},
    {"Năm": 2023, "Tháng": 4, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2023, "Tháng": 5, "Tết Âm": 0, "Lễ Nhỏ": 3},
    {"Năm": 2023, "Tháng": 9, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2024, "Tháng": 1, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2024, "Tháng": 2, "Tết Âm": 7, "Lễ Nhỏ": 0},
    {"Năm": 2024, "Tháng": 4, "Tết Âm": 0, "Lễ Nhỏ": 3},
    {"Năm": 2024, "Tháng": 5, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2024, "Tháng": 9, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2025, "Tháng": 1, "Tết Âm": 7, "Lễ Nhỏ": 1},
    {"Năm": 2025, "Tháng": 2, "Tết Âm": 2, "Lễ Nhỏ": 0},
    {"Năm": 2025, "Tháng": 4, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2025, "Tháng": 5, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2025, "Tháng": 9, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2026, "Tháng": 1, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2026, "Tháng": 2, "Tết Âm": 7, "Lễ Nhỏ": 0},
    {"Năm": 2026, "Tháng": 4, "Tết Âm": 0, "Lễ Nhỏ": 3},
    {"Năm": 2026, "Tháng": 5, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2026, "Tháng": 9, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2027, "Tháng": 1, "Tết Âm": 0, "Lễ Nhỏ": 1},
    {"Năm": 2027, "Tháng": 2, "Tết Âm": 7, "Lễ Nhỏ": 0},
    {"Năm": 2027, "Tháng": 4, "Tết Âm": 0, "Lễ Nhỏ": 2},
    {"Năm": 2027, "Tháng": 5, "Tết Âm": 0, "Lễ Nhỏ": 1},
]

# Điều 2 Nghị quyết 28/2026/QH16, có hiệu lực ngày 01/07/2026.
def culture_day_rows(years):
    return [{'Ngày': f'24/11/{year}', 'Loại': 'Lễ', 'Ghi chú': 'Ngày Văn hóa Việt Nam'}
            for year in sorted(set(years)) if year >= 2026]


DEFAULT_HOLIDAYS.extend({'Năm': year, 'Tháng': 11, 'Tết Âm': 0, 'Lễ Nhỏ': 1}
                        for year in (2026, 2027))
DEFAULT_HOLIDAYS.sort(key=lambda row: (row['Năm'], row['Tháng']))

DEFAULT_K = {"T2": 0.95, "T7": 0.94, "CN": 0.79,
             "Le": 0.56, "Tet": 0.40, "CatDien": 0.50}

FEATURES = ["Tháng", "Năm", "Nhiệt độ TB", "Độ ẩm", "Mua_Nong", "Mua_Mua", "Bien_Ngoai_Sinh"]

ENERGY = 'Tổng thương phẩm'
ISSUE = 'Ngày phát hành'
ESTIMATE = 'Ước thương phẩm tháng phát hành'
WEATHER = ['Nhiệt độ TB', 'Độ ẩm']
FUTURE_WEATHER = ['Nhiệt độ dự báo', 'Độ ẩm dự báo']
PLAN_DAYS = 'Ngày tương đương kế hoạch'
SNAP_COLS = [ISSUE, ESTIMATE, *FUTURE_WEATHER, PLAN_DAYS]
EQ = 'Ngay_Tuong_Duong'
LAGS = ['Suất tháng t-2', 'Suất cùng kỳ', 'Suất trung bình 3 tháng chốt']
SIGNAL = 'Tăng trưởng từ số ước'
SEASONAL = 'Cùng kỳ năm trước'
TREND = 'Xu hướng'
RAW = 'XGBoost trên tổng kWh'
DAILY = 'XGBoost trên kWh/ngày tương đương'
DIRECT = 'XGBoost chưa tách xu hướng'
HYBRID = 'XGBoost'
LAG_MODEL = 'Hybrid + độ trễ'
EST_MODEL = 'Hybrid + độ trễ + số ước 14'
EST_BASE = 'Số ước × tỷ lệ chuyển tháng cùng kỳ'
MODELS = [SEASONAL, EST_BASE, TREND, RAW, DAILY, DIRECT, HYBRID, LAG_MODEL, EST_MODEL, 'Random Forest', 'Neural Network']
