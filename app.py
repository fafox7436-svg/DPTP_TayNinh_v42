"""Dự báo điện thương phẩm Tây Ninh tại kỳ phát hành ngày 14."""
from __future__ import annotations

import calendar
import datetime as dt
import html
import re
import warnings
from io import BytesIO
import hashlib

import pandas as pd
import streamlit as st

from data_io import inspect_workbook, read_table, validate_monthly, visible_sheet_names
from reporting import excel_bytes
from forecast.period_report import archived_report_rows, period_report
from forecast.daily_ui import render_empirical_k_calculator
from forecast.calendar_state import dump_calendar, load_calendar
from forecast.calendar_utils import (
    CATEGORY_LABELS,
    build_month_calendar,
    calendar_detail_for_dataframe,
    normalize_holiday_dates,
)
from forecast.config import (DEFAULT_HOLIDAYS, DEFAULT_K, ENERGY, ESTIMATE, EST_MODEL,
                             FUTURE_WEATHER, HYBRID, ISSUE, LAG_MODEL, MODELS, PLAN_DAYS, WEATHER, culture_day_rows)
from forecast.monthly_charts import ACTUAL, daily_energy_figure, issue_figure, validation_figure
from forecast.data import tao_dac_trung
from forecast.evaluation import backtest, estimate_pairs, metrics as error_metrics
from forecast.replay import replay_months
from forecast.issued import closed_history, forecast_one, issue_for, periods, prepare_history, read_snapshots

warnings.filterwarnings('ignore', category=FutureWarning)

# Danh sách ngày nghỉ Lễ / Tết cụ thể mặc định (hỗ trợ nạp nhanh để xử lý trùng T7/CN)
DEFAULT_SPECIFIC_HOLIDAYS = [
    # --- Năm 2023 ---
    {'Ngày': '01/01/2023', 'Loại': 'Lễ', 'Ghi chú': 'Tết Dương lịch'},
    {'Ngày': '02/01/2023', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ bù Tết Dương lịch'},
    {'Ngày': '20/01/2023', 'Loại': 'Tết', 'Ghi chú': '29 Tết Quý Mão'},
    {'Ngày': '21/01/2023', 'Loại': 'Tết', 'Ghi chú': '30 Tết Quý Mão'},
    {'Ngày': '22/01/2023', 'Loại': 'Tết', 'Ghi chú': 'Mùng 1 Tết Quý Mão'},
    {'Ngày': '23/01/2023', 'Loại': 'Tết', 'Ghi chú': 'Mùng 2 Tết Quý Mão'},
    {'Ngày': '24/01/2023', 'Loại': 'Tết', 'Ghi chú': 'Mùng 3 Tết Quý Mão'},
    {'Ngày': '25/01/2023', 'Loại': 'Tết', 'Ghi chú': 'Mùng 4 Tết Quý Mão'},
    {'Ngày': '26/01/2023', 'Loại': 'Tết', 'Ghi chú': 'Mùng 5 Tết Quý Mão'},
    {'Ngày': '29/04/2023', 'Loại': 'Lễ', 'Ghi chú': 'Giỗ Tổ Hùng Vương'},
    {'Ngày': '30/04/2023', 'Loại': 'Lễ', 'Ghi chú': 'Ngày Chiến thắng'},
    {'Ngày': '01/05/2023', 'Loại': 'Lễ', 'Ghi chú': 'Quốc tế Lao động'},
    {'Ngày': '02/05/2023', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ bù 30/4'},
    {'Ngày': '03/05/2023', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ bù Giỗ Tổ'},
    {'Ngày': '01/09/2023', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ Quốc khánh'},
    {'Ngày': '02/09/2023', 'Loại': 'Lễ', 'Ghi chú': 'Quốc khánh'},
    {'Ngày': '03/09/2023', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ Quốc khánh'},
    {'Ngày': '04/09/2023', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ bù Quốc khánh'},
    # --- Năm 2024 ---
    {'Ngày': '01/01/2024', 'Loại': 'Lễ', 'Ghi chú': 'Tết Dương lịch'},
    {'Ngày': '08/02/2024', 'Loại': 'Tết', 'Ghi chú': '29 Tết Giáp Thìn'},
    {'Ngày': '09/02/2024', 'Loại': 'Tết', 'Ghi chú': '30 Tết Giáp Thìn'},
    {'Ngày': '10/02/2024', 'Loại': 'Tết', 'Ghi chú': 'Mùng 1 Tết Giáp Thìn'},
    {'Ngày': '11/02/2024', 'Loại': 'Tết', 'Ghi chú': 'Mùng 2 Tết Giáp Thìn'},
    {'Ngày': '12/02/2024', 'Loại': 'Tết', 'Ghi chú': 'Mùng 3 Tết Giáp Thìn'},
    {'Ngày': '13/02/2024', 'Loại': 'Tết', 'Ghi chú': 'Mùng 4 Tết Giáp Thìn'},
    {'Ngày': '14/02/2024', 'Loại': 'Tết', 'Ghi chú': 'Mùng 5 Tết Giáp Thìn'},
    {'Ngày': '18/04/2024', 'Loại': 'Lễ', 'Ghi chú': 'Giỗ Tổ Hùng Vương'},
    {'Ngày': '29/04/2024', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ hoán đổi 30/4'},
    {'Ngày': '30/04/2024', 'Loại': 'Lễ', 'Ghi chú': 'Ngày Chiến thắng'},
    {'Ngày': '01/05/2024', 'Loại': 'Lễ', 'Ghi chú': 'Quốc tế Lao động'},
    {'Ngày': '02/09/2024', 'Loại': 'Lễ', 'Ghi chú': 'Quốc khánh'},
    {'Ngày': '03/09/2024', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ Quốc khánh'},
    # --- Năm 2025 ---
    {'Ngày': '01/01/2025', 'Loại': 'Lễ', 'Ghi chú': 'Tết Dương lịch'},
    {'Ngày': '27/01/2025', 'Loại': 'Tết', 'Ghi chú': '28 Tết Ất Tỵ'},
    {'Ngày': '28/01/2025', 'Loại': 'Tết', 'Ghi chú': '29 Tết Ất Tỵ'},
    {'Ngày': '29/01/2025', 'Loại': 'Tết', 'Ghi chú': 'Mùng 1 Tết Ất Tỵ'},
    {'Ngày': '30/01/2025', 'Loại': 'Tết', 'Ghi chú': 'Mùng 2 Tết Ất Tỵ'},
    {'Ngày': '31/01/2025', 'Loại': 'Tết', 'Ghi chú': 'Mùng 3 Tết Ất Tỵ'},
    {'Ngày': '01/02/2025', 'Loại': 'Tết', 'Ghi chú': 'Mùng 4 Tết Ất Tỵ'},
    {'Ngày': '02/02/2025', 'Loại': 'Tết', 'Ghi chú': 'Mùng 5 Tết Ất Tỵ'},
    {'Ngày': '07/04/2025', 'Loại': 'Lễ', 'Ghi chú': 'Giỗ Tổ Hùng Vương'},
    {'Ngày': '30/04/2025', 'Loại': 'Lễ', 'Ghi chú': 'Ngày Chiến thắng'},
    {'Ngày': '01/05/2025', 'Loại': 'Lễ', 'Ghi chú': 'Quốc tế Lao động'},
    {'Ngày': '01/09/2025', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ Quốc khánh'},
    {'Ngày': '02/09/2025', 'Loại': 'Lễ', 'Ghi chú': 'Quốc khánh'},
    # --- Năm 2026 ---
    {'Ngày': '01/01/2026', 'Loại': 'Lễ', 'Ghi chú': 'Tết Dương lịch'},
    {'Ngày': '16/02/2026', 'Loại': 'Tết', 'Ghi chú': '29 Tết Bính Ngọ'},
    {'Ngày': '17/02/2026', 'Loại': 'Tết', 'Ghi chú': 'Mùng 1 Tết Bính Ngọ'},
    {'Ngày': '18/02/2026', 'Loại': 'Tết', 'Ghi chú': 'Mùng 2 Tết Bính Ngọ'},
    {'Ngày': '19/02/2026', 'Loại': 'Tết', 'Ghi chú': 'Mùng 3 Tết Bính Ngọ'},
    {'Ngày': '20/02/2026', 'Loại': 'Tết', 'Ghi chú': 'Mùng 4 Tết Bính Ngọ'},
    {'Ngày': '26/04/2026', 'Loại': 'Lễ', 'Ghi chú': 'Giỗ Tổ Hùng Vương'},
    {'Ngày': '27/04/2026', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ bù Giỗ Tổ'},
    {'Ngày': '30/04/2026', 'Loại': 'Lễ', 'Ghi chú': 'Ngày Chiến thắng'},
    {'Ngày': '01/05/2026', 'Loại': 'Lễ', 'Ghi chú': 'Quốc tế Lao động'},
    {'Ngày': '02/05/2026', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ lễ kéo dài 30/4-1/5'},
    {'Ngày': '01/09/2026', 'Loại': 'Lễ', 'Ghi chú': 'Nghỉ Quốc khánh'},
    {'Ngày': '02/09/2026', 'Loại': 'Lễ', 'Ghi chú': 'Quốc khánh'},
]

WEEKDAY_NAMES_VI = ['Thứ Hai', 'Thứ Ba', 'Thứ Tư', 'Thứ Năm', 'Thứ Sáu', 'Thứ Bảy', 'Chủ Nhật']

st.set_page_config(page_title='Dự báo điện thương phẩm Tây Ninh', page_icon='⚡', layout='wide')
st.markdown('''
<style>
:root {--navy:#0b2f4f;--blue:#1769aa;--soft:#eef5fb;--muted:#66788a;}
.stApp {background:#f6f9fc;}
.block-container {padding-top:1.2rem;padding-bottom:4rem;max-width:1500px;}
h1,h2,h3 {color:var(--navy)!important;font-family:'Segoe UI',sans-serif;}
.hero {background:linear-gradient(115deg,#0b2f4f,#1769aa);padding:22px 26px;border-radius:18px;
color:white;margin-bottom:14px;box-shadow:0 8px 24px rgba(11,47,79,.15);}
.hero h2 {color:white!important;margin:0;font-size:1.65rem}.hero p{margin:.35rem 0 0;opacity:.9}
.card {background:white;border:1px solid #e4edf5;border-radius:14px;padding:15px 17px;
box-shadow:0 3px 12px rgba(25,60,90,.05);}
.small-note {color:#66788a;font-size:.9rem}
div[data-testid="stMetric"] {background:white;border:1px solid #e4edf5;padding:12px;border-radius:14px;}
div[data-testid="stTabs"] button {font-weight:650;}
[data-testid="stSidebar"] {background:#eef5fb;}

/* --- Cấu trúc Lịch Trực Quan Đánh Dấu Ngày Nghỉ --- */
.cal-legend {display:flex;flex-wrap:wrap;gap:10px;margin:8px 0 12px 0;font-size:0.84rem;}
.cal-legend-item {display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:20px;font-weight:600;border:1px solid rgba(0,0,0,0.08);}
.cal-grid {display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin-top:6px;margin-bottom:14px;}
.cal-dow {background:#0b2f4f;color:white;text-align:center;padding:8px 4px;border-radius:8px;font-weight:700;font-size:0.85rem;}
.cal-cell {border-radius:10px;padding:8px 10px;min-height:88px;border:1px solid #dce6f0;display:flex;flex-direction:column;justify-content:space-between;transition:transform .12s;}
.cal-cell:hover {transform:translateY(-2px);box-shadow:0 4px 10px rgba(11,47,79,.10);}
.cal-empty {background:transparent;border:1px dashed #e2e8f0;min-height:88px;border-radius:10px;}
.cal-top {display:flex;justify-content:space-between;align-items:center;}
.cal-day-num {font-size:1.05rem;font-weight:800;}
.cal-badge {font-size:0.72rem;padding:2px 6px;border-radius:6px;font-weight:700;}
.cal-outage {background:#fef08a;color:#854d0e;border:1px solid #facc15;font-size:0.72rem;padding:1px 6px;border-radius:6px;font-weight:700;display:inline-block;margin-top:3px;}
.cal-note {font-size:0.74rem;opacity:0.85;margin-top:2px;line-height:1.15;}
.cal-k {font-size:0.76rem;font-weight:600;text-align:right;margin-top:4px;opacity:0.9;}

/* Màu sắc phân loại ngày trong lịch */
.cat-Thuong {background:#ffffff;color:#1e293b;border-left:4px solid #94a3b8;}
.cat-T2 {background:#f0f9ff;color:#0369a1;border-left:4px solid #38bdf8;}
.cat-T7 {background:#fffbeb;color:#b45309;border-left:4px solid #f59e0b;}
.cat-CN {background:#fff1f2;color:#be123c;border-left:4px solid #fb7185;}
.cat-Le {background:#fee2e2;color:#991b1b;border-left:4px solid #ef4444;}
.cat-Tet {background:#fae8ff;color:#86198f;border-left:4px solid #d946ef;}
</style>
''', unsafe_allow_html=True)


def load_monthly(upload, history):
    if upload is None:
        return None
    try:
        content = upload.getvalue()
        sheets = inspect_workbook(content)
        preferred = ('Lich_su', 'Bang tinh 5 tppt') if history else ('Du_bao', 'Sheet1')
        default = next((i for name in preferred for i, entry in enumerate(sheets) if entry[0] == name), 0)
        selected = st.selectbox('Sheet lịch sử' if history else 'Sheet tháng dự báo',
                                sheets, index=default, format_func=lambda item: item[0])
        raw = read_table(content, *selected)
        if history and 'Trạng thái' in raw:
            status = raw['Trạng thái'].astype(str).str.strip().str.casefold()
            if not status.isin(['chốt', 'đã chốt', 'ước', 'ước tính']).all():
                raise ValueError('Trạng thái cần ghi Chốt hoặc Ước cho từng tháng.')
            raw['Trạng thái'] = status
        if not history:
            raw = raw.drop(columns=ENERGY, errors='ignore')
        result = validate_monthly(raw, history=history)
        if result.errors:
            raise ValueError(' '.join(result.errors))
        frame = result.frame.sort_values(['Năm', 'Tháng']).reset_index(drop=True)
        if frame.duplicated(['Năm', 'Tháng']).any():
            raise ValueError('Có nhiều dòng cho cùng tháng. Kiểm tra lại dữ liệu.')
        if not frame['Số ngày'].eq(frame['Date'].dt.days_in_month).all():
            raise ValueError('Số ngày phải khớp số ngày theo lịch.')
        if (frame['Số ngày cắt điện'] % 1 != 0).any():
            raise ValueError('Mô hình lịch cần số ngày cắt điện nguyên hoặc danh sách ngày cụ thể.')
        return frame
    except (ValueError, TypeError, OSError) as exc:
        st.error(str(exc))
        return None


def snapshot_table(upload, *, embedded=False):
    if upload is None:
        return read_snapshots()
    with pd.ExcelFile(BytesIO(upload.getvalue())) as book:
        names = visible_sheet_names(book)
        if 'Ban_luu_14' in names:
            return read_snapshots(pd.read_excel(book, sheet_name='Ban_luu_14'))
        if {'Báo cáo', 'Số liệu'}.issubset(names):
            return archived_report_rows(book)
        return read_snapshots() if embedded else read_snapshots(pd.read_excel(book, sheet_name=names[0]))


def estimates_in_forecast_table(targets):
    if targets is None or not {ISSUE, ESTIMATE}.intersection(targets.columns):
        return read_snapshots()
    if ESTIMATE not in targets or not targets[ESTIMATE].notna().any():
        return read_snapshots()
    if ISSUE not in targets:
        raise ValueError(f'Cột {ESTIMATE} cần đi cùng cột {ISSUE} để xác định ngày lưu.')
    rows = targets.loc[targets[ESTIMATE].notna()]
    archived = read_snapshots(rows[[ISSUE, ESTIMATE]])
    for (_, row), target in zip(rows.iterrows(), periods(rows)):
        # Cùng bộ phân tích ngày và quy tắc tháng đích như bản lưu độc lập.
        date = read_snapshots(row.to_frame().T[[ISSUE, ESTIMATE]]).index[0]
        if date != issue_for(target):
            raise ValueError(f'Tháng dự báo {target} cần số ước của kỳ {issue_for(target):%d/%m/%Y}.')
    return archived


def read_issue_files(history_upload, forecast_upload, optional_upload, targets):
    records = estimates_in_forecast_table(targets)
    for upload, embedded in ((history_upload, True), (forecast_upload, True), (optional_upload, False)):
        incoming = snapshot_table(upload, embedded=embedded)
        if incoming.empty:
            continue
        existing, incoming = records.align(incoming)
        conflict = existing.notna() & incoming.notna() & existing.ne(incoming)
        if conflict.any().any():
            day = conflict.index[conflict.any(axis=1)][0]
            field = conflict.loc[day].idxmax()
            raise ValueError(f'Hai file có giá trị khác nhau cho {field} ngày {day:%d/%m/%Y}.')
        records = existing.combine_first(incoming)
    return records.sort_index()


FILE_FORECAST = 'Hybrid XGBoost theo thời tiết trong file'
ISSUE_VALUE = 'Sản lượng tháng phát hành trong file lịch sử'


def reference_holidays(*frames, years=()):
    chosen = {2026, 2027, *years}
    for frame in frames:
        if frame is not None:
            chosen.update(frame['Năm'].astype(int))
    return pd.DataFrame(DEFAULT_SPECIFIC_HOLIDAYS + culture_day_rows(chosen))


# Streamlit's data cache hashes the wrapper and its arguments, not imported model code.
MODEL_COLUMNS = tuple(MODELS)


def require_model_columns(frame, model_columns):
    missing = [name for name in model_columns if name not in frame.columns]
    if missing:
        raise ValueError('Kết quả tính thiếu cột mô hình: ' + ', '.join(missing))


@st.cache_data(show_spinner=False)
def run_forecasts(history, targets, snapshots, holidays_map, holiday_dates, outages, k, latest_issue_value, model_columns):
    training_history = closed_history(history, periods(targets).max() - 2)
    if training_history.empty:
        return pd.DataFrame(), pd.DataFrame([{'Tháng đích': str(t), 'Lý do': 'Chưa có số chốt trước kỳ phát hành.'}
                                             for t in periods(targets)])
    prepared = prepare_history(training_history, reference_holidays(training_history))
    calendars = tao_dac_trung(targets, holidays_map, holiday_dates, outages, k)
    rows, unavailable = [], []
    for idx, target in zip(calendars.index, periods(calendars)):
        try:
            calendar_row = calendars.loc[[idx]]
            result = forecast_one(prepared, target, snapshots, calendar_row)
            issue = issue_for(target)
            archive = snapshots.reindex([issue]).iloc[0]
            file_weather = any(name in history and pd.notna(calendar_row.iloc[0].get(name))
                               and pd.isna(archive[column]) for name, column in zip(WEATHER, FUTURE_WEATHER))
            if file_weather:
                scenario = forecast_one(prepared, target, snapshots, calendar_row, use_file_weather=True)
                result[FILE_FORECAST] = scenario[HYBRID]
                result['Nguồn thời tiết kịch bản'] = scenario['Nguồn thời tiết']
                for name in WEATHER:
                    if name in calendar_row:
                        result[name + ' trong file'] = calendar_row.iloc[0][name]
            if latest_issue_value is not None and latest_issue_value[0] == target - 1:
                value = latest_issue_value[1]
                result[ISSUE_VALUE] = value
            rows.append(result)
        except ValueError as exc:
            unavailable.append({'Tháng đích': str(target), 'Lý do': str(exc)})
    result = pd.DataFrame(rows)
    if not result.empty:
        require_model_columns(result, model_columns)
    return result, pd.DataFrame(unavailable)


@st.cache_data(show_spinner=False)
def run_backtest(history, snapshots, n, holdout, model_columns):
    scores, detail = backtest(history, snapshots, reference_holidays(history), n, holdout)
    require_model_columns(detail, model_columns)
    return scores, detail


@st.cache_data(show_spinner=False)
def recent_validation(closed, snapshots, months, end, model_columns):
    detail = replay_months(closed, snapshots, reference_holidays(closed), months, end=end)
    require_model_columns(detail, model_columns)
    return detail


def show_figure(figure, key):
    st.plotly_chart(figure, key=key, width='stretch', theme=None, config={
        'displaylogo': False, 'displayModeBar': True,
        'toImageButtonOptions': {'format': 'png', 'filename': key, 'scale': 2}})


def signature(*items):
    digest = hashlib.sha256()
    for item in items:
        if isinstance(item, pd.DataFrame):
            digest.update(item.to_csv().encode())
        else:
            digest.update(repr(item).encode())
        digest.update(b'\0')
    return digest.hexdigest()


def dataframe_outage_map(df_editor: pd.DataFrame) -> dict:
    result = {}
    if df_editor is None or df_editor.empty:
        return result
    for _, row in df_editor.iterrows():
        try:
            y, m = int(row['Năm']), int(row['Tháng'])
        except (ValueError, TypeError):
            continue
        value = row.get('Ngày cắt điện cụ thể', '')
        if pd.notna(value) and str(value).strip():
            result[(y, m)] = str(value).strip()
    return result


# ---------------- HỖ TRỢ CẤU TRÚC LỊCH & ĐÁNH DẤU NGÀY NGHỈ ----------------
def _extract_day_number(val, fallback_day: int) -> int:
    if isinstance(val, (int, float)) and not pd.isna(val):
        return int(val)
    if hasattr(val, 'day'):
        return int(val.day)
    try:
        return int(pd.to_datetime(str(val), dayfirst=True).day)
    except Exception:
        return fallback_day


def _parse_outage_days_set(outage_str: str, year: int, month: int) -> set[int]:
    days_set: set[int] = set()
    if not outage_str or pd.isna(outage_str):
        return days_set
    for part in str(outage_str).replace(';', ',').split(','):
        token = part.strip()
        if not token:
            continue
        if token.isdigit():
            d = int(token)
            if 1 <= d <= 31:
                days_set.add(d)
            continue
        try:
            parsed = pd.to_datetime(token, dayfirst=True)
            if parsed.year == year and parsed.month == month:
                days_set.add(int(parsed.day))
        except Exception:
            continue
    return days_set


def render_visual_month_calendar(cal_df: pd.DataFrame, year: int, month: int,
                                 notes_map: dict[int, str] | None = None):
    """Hiển thị tờ lịch tháng trực quan 7 cột (Thứ Hai -> Chủ Nhật) có đánh dấu màu ngày nghỉ."""
    notes_map = notes_map or {}
    st.markdown('''
    <div class="cal-legend">
        <span class="cal-legend-item cat-Thuong">⬜ Ngày thường</span>
        <span class="cal-legend-item cat-T2">🟦 Thứ Hai (T2)</span>
        <span class="cal-legend-item cat-T7">🟨 Thứ Bảy (T7)</span>
        <span class="cal-legend-item cat-CN">🟥 Chủ Nhật (CN)</span>
        <span class="cal-legend-item cat-Le">🚩 Nghỉ Lễ</span>
        <span class="cal-legend-item cat-Tet">🌸 Nghỉ Tết Âm</span>
        <span class="cal-legend-item" style="background:#fef08a;color:#854d0e;border-color:#facc15;">⚡ Có cắt điện</span>
    </div>
    ''', unsafe_allow_html=True)

    first_weekday, num_days = calendar.monthrange(int(year), int(month))
    cells_html = ['<div class="cal-grid">']
    for dow_name in ['Thứ Hai', 'Thứ Ba', 'Thứ Tư', 'Thứ Năm', 'Thứ Sáu', 'Thứ Bảy', 'Chủ Nhật']:
        cells_html.append(f'<div class="cal-dow">{dow_name}</div>')

    for _ in range(first_weekday):
        cells_html.append('<div class="cal-empty"></div>')

    rows_by_day = {}
    for idx, (_, r) in enumerate(cal_df.iterrows()):
        d_num = _extract_day_number(r.get('Ngày'), idx + 1)
        rows_by_day[d_num] = r

    for d in range(1, num_days + 1):
        r = rows_by_day.get(d)
        if r is not None:
            cat = str(r.get('Category', 'Thuong'))
            label = CATEGORY_LABELS.get(cat, cat)
            is_outage = bool(r.get('Cat_Dien', False))
            k_cuoi = float(r.get('k_Cuoi', 1.0))
        else:
            wd = calendar.weekday(int(year), int(month), d)
            cat = 'T2' if wd == 0 else ('T7' if wd == 5 else ('CN' if wd == 6 else 'Thuong'))
            label = CATEGORY_LABELS.get(cat, cat)
            is_outage = False
            k_cuoi = 1.0

        note_text = html.escape(notes_map.get(d, ''))
        note_html = f'<div class="cal-note">📌 {note_text}</div>' if note_text else ''
        outage_html = '<div class="cal-outage">⚡ Cắt điện</div>' if is_outage else ''

        cell_html = (
            f'<div class="cal-cell cat-{cat}">'
            f'  <div>'
            f'    <div class="cal-top">'
            f'      <span class="cal-day-num">{d:02d}/{int(month):02d}</span>'
            f'      <span class="cal-badge">{html.escape(label)}</span>'
            f'    </div>'
            f'    {outage_html}'
            f'    {note_html}'
            f'  </div>'
            f'  <div class="cal-k">k = {k_cuoi:.3f}</div>'
            f'</div>'
        )
        cells_html.append(cell_html)

    trailing = (7 - ((first_weekday + num_days) % 7)) % 7
    for _ in range(trailing):
        cells_html.append('<div class="cal-empty"></div>')
    cells_html.append('</div>')
    st.markdown(''.join(cells_html), unsafe_allow_html=True)


def render_interactive_day_marker(calendar_period: pd.Period,
                                  holidays_map: dict,
                                  holiday_dates: pd.DataFrame,
                                  outage_dates_map: dict,
                                  k_default: dict,
                                  df_train: pd.DataFrame | None,
                                  df_input: pd.DataFrame | None):
    """Khung tương tác cho phép đánh dấu nhanh ngày nghỉ Lễ/Tết/Cắt điện trên lịch từng tháng."""
    st.subheader('🗓️ Lịch trực quan & Đánh dấu nhanh ngày nghỉ trong tháng')
    st.caption(
        'Chọn tháng để xem tờ lịch trực quan (Thứ Hai → Chủ Nhật) và đánh dấu trực tiếp ngày nào là '
        '**Nghỉ Lễ**, **Nghỉ Tết** hoặc **Cắt điện**. Khi bấm lưu, hệ thống sẽ tự động cập nhật vào bảng ngày cụ thể.'
    )

    c_sel1, c_sel2, c_sel3 = st.columns([2, 2, 2])
    with c_sel1:
        sel_year = int(st.number_input('Năm xem lịch', min_value=2000, max_value=2100,
                                       value=calendar_period.year, step=1, key=f'visual_cal_year_{calendar_period}'))
        sel_month = int(st.selectbox('Tháng xem lịch', list(range(1, 13)),
                                     index=calendar_period.month - 1, key=f'visual_cal_month_{calendar_period}'))
        chosen_label = f'Tháng {sel_month:02d}/{sel_year}'

    fallback_outage_count = 0
    for df_src in [df_input, df_train]:
        if df_src is not None and 'Số ngày cắt điện' in df_src.columns:
            matched = df_src[(df_src['Năm'] == sel_year) & (df_src['Tháng'] == sel_month)]
            if not matched.empty:
                fallback_outage_count = int(matched.iloc[0].get('Số ngày cắt điện', 0) or 0)
                break

    exact_outage_str = outage_dates_map.get((sel_year, sel_month), '')

    seed_df = st.session_state.get('holiday_dates_seed', pd.DataFrame(columns=['Ngày', 'Loại', 'Ghi chú']))
    if 'Ghi chú' not in seed_df.columns:
        seed_df = seed_df.copy()
        seed_df['Ghi chú'] = ''

    month_holiday_type: dict[int, str] = {}
    month_holiday_note: dict[int, str] = {}
    for _, r in seed_df.iterrows():
        raw_d = r.get('Ngày', '')
        if pd.isna(raw_d) or not str(raw_d).strip():
            continue
        try:
            dt_val = pd.to_datetime(str(raw_d).strip(), dayfirst=True)
            if dt_val.year == sel_year and dt_val.month == sel_month:
                month_holiday_type[int(dt_val.day)] = str(r.get('Loại', 'Lễ')).strip()
                month_holiday_note[int(dt_val.day)] = str(r.get('Ghi chú', '') if pd.notna(r.get('Ghi chú', '')) else '').strip()
        except Exception:
            continue

    outage_days_set = _parse_outage_days_set(exact_outage_str, sel_year, sel_month)

    cal_preview_df = build_month_calendar(
        sel_year, sel_month, holidays_map, holiday_dates,
        exact_outage_str, fallback_outage_count, k_default
    )

    with c_sel2:
        total_equiv = float(cal_preview_df['k_Cuoi'].sum())
        st.metric('Tổng ngày tương đương tháng này', f'{total_equiv:.3f} ngày')
    with c_sel3:
        n_off = int(cal_preview_df['Category'].isin(['T7', 'CN', 'Le', 'Tet']).sum())
        st.metric('Số ngày T7, CN, lễ/Tết', f'{n_off} ngày')

    render_visual_month_calendar(cal_preview_df, sel_year, sel_month, notes_map=month_holiday_note)

    with st.expander(f'✍️ Đánh dấu / Chỉnh sửa từng ngày cho {chosen_label}', expanded=False):
        num_days = calendar.monthrange(sel_year, sel_month)[1]
        day_rows = []
        for d in range(1, num_days + 1):
            wd = calendar.weekday(sel_year, sel_month, d)
            auto_label = 'Thứ Bảy (Nghỉ cuối tuần)' if wd == 5 else (
                'Chủ Nhật (Nghỉ cuối tuần)' if wd == 6 else (
                    'Thứ Hai (Đặc thù đầu tuần)' if wd == 0 else 'Ngày làm việc thường'
                )
            )
            current_mark = month_holiday_type.get(d, 'Tự động theo thứ')
            if current_mark not in ['Tự động theo thứ', 'Lễ', 'Tết']:
                current_mark = 'Tự động theo thứ'
            day_rows.append({
                'Ngày': f'{d:02d}/{sel_month:02d}/{sel_year}',
                'Thứ': WEEKDAY_NAMES_VI[wd],
                'Mặc định theo lịch': auto_label,
                'Đánh dấu ngày nghỉ': current_mark,
                'Cắt điện': d in outage_days_set,
                'Ghi chú ngày nghỉ': month_holiday_note.get(d, ''),
            })

        day_marker_df = pd.DataFrame(day_rows)
        edited_month_days = st.data_editor(
            day_marker_df,
            hide_index=True,
            use_container_width=True,
            disabled=['Ngày', 'Thứ', 'Mặc định theo lịch'],
            key=f'interactive_day_marker_{sel_year}_{sel_month}_{st.session_state.get("cal_sync_ver", 0)}',
            column_config={
                'Đánh dấu ngày nghỉ': st.column_config.SelectboxColumn(
                    'Đánh dấu ngày nghỉ',
                    options=['Tự động theo thứ', 'Lễ', 'Tết'],
                    required=True,
                    help='Chọn Lễ hoặc Tết để đánh dấu ngày nghỉ cụ thể; chọn Tự động theo thứ để tính theo T2-CN bình thường.'
                ),
                'Cắt điện': st.column_config.CheckboxColumn(
                    '⚡ Cắt điện',
                    help='Tích chọn nếu ngày này có lịch cắt điện công tác/tiết giảm.'
                ),
                'Ghi chú ngày nghỉ': st.column_config.TextColumn(
                    'Ghi chú',
                    help='Ví dụ: Giỗ Tổ, nghỉ bù, hoạt động của khu công nghiệp...'
                ),
            },
            height=360,
        )

        if st.button(f'💾 Áp dụng đánh dấu của {chosen_label} vào cấu hình', type='primary', use_container_width=True):
            kept_rows = []
            for _, r in seed_df.iterrows():
                raw_d = r.get('Ngày', '')
                if pd.isna(raw_d) or not str(raw_d).strip():
                    continue
                try:
                    dt_val = pd.to_datetime(str(raw_d).strip(), dayfirst=True)
                    if dt_val.year == sel_year and dt_val.month == sel_month:
                        continue
                except Exception:
                    pass
                kept_rows.append({
                    'Ngày': str(raw_d).strip(),
                    'Loại': str(r.get('Loại', 'Lễ')).strip(),
                    'Ghi chú': str(r.get('Ghi chú', '') if pd.notna(r.get('Ghi chú', '')) else '').strip(),
                })

            new_outage_dates = []
            for _, r in edited_month_days.iterrows():
                mark = r['Đánh dấu ngày nghỉ']
                note = r.get('Ghi chú ngày nghỉ', '')
                note = '' if pd.isna(note) else str(note).strip()
                if mark in ['Lễ', 'Tết'] or note:
                    kept_rows.append({
                        'Ngày': r['Ngày'],
                        'Loại': mark if mark in ['Lễ', 'Tết'] else 'Ghi chú',
                        'Ghi chú': note,
                    })
                if bool(r.get('Cắt điện', False)):
                    new_outage_dates.append(r['Ngày'])

            st.session_state['holiday_dates_seed'] = pd.DataFrame(
                kept_rows, columns=['Ngày', 'Loại', 'Ghi chú']
            )
            st.session_state.setdefault('custom_outage_Overrides', {})
            st.session_state['custom_outage_Overrides'][(sel_year, sel_month)] = (
                ', '.join(new_outage_dates) if new_outage_dates else 'Không có'
            )
            st.session_state.setdefault('calendar_confirmed_months', set()).add((sel_year, sel_month))
            st.session_state['cal_sync_ver'] = st.session_state.get('cal_sync_ver', 0) + 1
            st.success(f'Đã cập nhật lịch nghỉ và ngày cắt điện cho {chosen_label}.')
            st.rerun()


# ----------------------------- Header -----------------------------
st.markdown('''<div class="hero"><h2>DỰ BÁO ĐIỆN THƯƠNG PHẨM TÂY NINH</h2>
<p>Tác giả mã nguồn gốc: Lê Minh Trí · Dự báo sản lượng và kiểm định mô hình</p></div>''',
            unsafe_allow_html=True)

# Khởi tạo giá trị mặc định trong session_state cho 6 hệ số k để hỗ trợ cập nhật tự động từ file ngày
for _k_name, _k_val in DEFAULT_K.items():
    st.session_state.setdefault(f'k_input_{_k_name}', float(_k_val))
for _k_name, _k_val in st.session_state.pop('_pending_common_k', {}).items():
    st.session_state[f'k_input_{_k_name}'] = float(_k_val)

with st.sidebar:
    st.header('⚙️ Cấu hình mô hình')
    st.caption('Tham số khởi tạo ngẫu nhiên cố định ở 42 để tái lập kết quả.')
    st.divider()
    st.write('**Hệ số chung mặc định (k)**')
    st.caption('Để tính từ file điện nhận/giao: mở tab 🧮 Tính hệ số k, tải file, '
               'chọn tháng dự báo rồi bấm áp dụng. Hệ số riêng chỉ thay đổi tháng đã chọn.')
    c1, c2 = st.columns(2)
    with c1:
        k_t2 = st.number_input('T2', min_value=0.0, step=0.01, format='%.3f', key='k_input_T2')
        k_t7 = st.number_input('T7', min_value=0.0, step=0.01, format='%.3f', key='k_input_T7')
        k_cn = st.number_input('CN', min_value=0.0, step=0.01, format='%.3f', key='k_input_CN')
    with c2:
        k_le = st.number_input('Lễ', min_value=0.0, step=0.01, format='%.3f', key='k_input_Le')
        k_tet = st.number_input('Tết', min_value=0.0, step=0.01, format='%.3f', key='k_input_Tet')
        k_catdien = st.number_input('Cắt điện', min_value=0.0, step=0.01, format='%.3f', key='k_input_CatDien')
    k_default = {'T2': k_t2, 'T7': k_t7, 'CN': k_cn,
                 'Le': k_le, 'Tet': k_tet, 'CatDien': k_catdien}
    month_overrides = st.session_state.get('monthly_k_overrides', {})
    k_default['__monthly__'] = tuple(
        (int(y), int(m), tuple(sorted(changes.items())))
        for (y, m), changes in sorted(month_overrides.items())
    )
    if month_overrides:
        _k_month_text = ', '.join(f'{m:02d}/{y}' for y, m in sorted(month_overrides))
        st.info('Đã có hệ số riêng cho tháng: ' + _k_month_text + '. Xem chi tiết bên dưới.')
        with st.expander('Hệ số riêng từng tháng'):
            for (y, m), changes in sorted(month_overrides.items()):
                st.write(f'{m:02d}/{y}: ' + ', '.join(f'{k}={v:.4f}' for k, v in sorted(changes.items())))
            remove_ym = st.selectbox('Tháng muốn xóa hệ số riêng', sorted(month_overrides),
                                     format_func=lambda ym: f'{ym[1]:02d}/{ym[0]}')
            if st.button('Xóa hệ số riêng của tháng'):
                st.session_state['monthly_k_overrides'].pop(remove_ym, None)
                st.rerun()
    st.divider()
    st.write('**Lịch tổng hợp tương thích dữ liệu cũ**')
    holidays_edited = st.data_editor(pd.DataFrame(DEFAULT_HOLIDAYS), num_rows='dynamic',
                                     use_container_width=True, key='holiday_count_editor', height=260)
    holidays_map = {}
    for _, row in holidays_edited.dropna(subset=['Năm', 'Tháng']).fillna(0).iterrows():
        try:
            y, m = int(row['Năm']), int(row['Tháng'])
            holidays_map[(y, m)] = (max(0, int(row['Tết Âm'])), max(0, int(row['Lễ Nhỏ'])))
        except (TypeError, ValueError):
            pass
    st.divider()
# Upload nằm cố định phía trên để mọi tab dùng chung.
up1, up2 = st.columns(2)
with up1:
    f_train = st.file_uploader('📚 Số liệu điện thương phẩm lịch sử (Excel)', type=['xlsx', 'xls'])
with up2:
    f_input = st.file_uploader('🔮 Dữ liệu đầu vào cho kỳ dự báo (Excel)', type=['xlsx', 'xls'])

history_file = load_monthly(f_train, True)
target_file = load_monthly(f_input, False)
df_input_main = target_file
df_train_main = history_file
latest_issue_value = None
if target_file is not None:
    options = list(periods(target_file))
    selected = st.multiselect('Tháng cần dự báo', options, default=[options[-1]],
                              format_func=lambda p: p.strftime('%m/%Y'), key='targets_' + signature(options))
    df_input_main = target_file.loc[periods(target_file).isin(selected)].copy() if selected else None
active_period = periods(df_input_main).max() if df_input_main is not None else None
calendar_period = active_period or pd.Period(pd.Timestamp.now(tz='Asia/Ho_Chi_Minh').date(), freq='M') + 1
if history_file is not None:
    last = history_file.iloc[-1]
    last_period = periods(history_file)[-1]
    last_closed = last_period
    status = last.get('Trạng thái')
    if status is None:
        status = st.radio(
            f'Trạng thái sản lượng tháng {last_period.strftime("%m/%Y")} trong tệp lịch sử',
            ['chốt', 'ước'], index=None, horizontal=True,
            format_func={'chốt': 'Đã chốt', 'ước': 'Ước thực hiện'}.get,
            key='latest_status_' + signature(last_period, last[ENERGY]),
            help='Đây là tháng cuối có sản lượng trong tệp lịch sử. Chọn theo trạng thái của số liệu đơn vị đã nạp.')
        if status is None:
            st.info((f'Chọn trạng thái của {last[ENERGY]:,.0f} kWh trong dòng cuối tháng '
                     f'{last_period.strftime("%m/%Y")} để ứng dụng dùng đúng mốc chốt số liệu.').replace(',', '.'))
        if status != 'chốt':
            last_closed = last_period - 1
    if status in ('ước', 'ước tính'):
        latest_issue_value = last_period, float(last[ENERGY])
    # Lưu toàn bộ thực hiện đã xác nhận để đối chiếu. forecast_one tự cắt theo từng ngày phát hành.
    df_train_main = closed_history(history_file, last_closed)
    if df_train_main.empty:
        st.warning('Chưa có tháng chốt trước kỳ phát hành đã chọn.')
        df_train_main = None
with st.expander('Bổ sung bản lưu ngày 14 nếu đã có'):
    f_snapshot = st.file_uploader('Bản lưu tại ngày 14 (Excel)', type=['xlsx', 'xls'], key='snapshot_input')
    st.caption('Có thể nạp báo cáo kỳ trước hoặc tệp có bảng Ban_luu_14. Hai tệp nghiệp vụ vẫn đủ để chạy dự báo cơ sở.')
try:
    snapshots = read_issue_files(f_train, f_input, f_snapshot, target_file)
except Exception as exc:
    st.error(f'Bảng lưu ngày 14 chưa hợp lệ. {exc}')
    snapshots = None
tabs = st.tabs(['Tổng quan', 'Dữ liệu & lịch', '🧮 Tính hệ số k', 'Dự báo', 'Đánh giá mô hình', 'Xuất báo cáo'])

# ----------------------------- Dữ liệu & lịch -----------------------------
with tabs[1]:
    st.subheader('Dữ liệu đầu vào')
    c1, c2, c3 = st.columns(3)
    c1.metric('Số tháng đã chốt', len(df_train_main) if df_train_main is not None else 0)
    c2.metric('Tháng cần dự báo', len(df_input_main) if df_input_main is not None else 0)
    total_missing = 0
    for df in [df_train_main, df_input_main]:
        if df is not None:
            total_missing += int(df.isna().sum().sum())
    c3.metric('Ô trống', total_missing)
    if df_train_main is not None:
        with st.expander('Xem dữ liệu lịch sử'):
            st.dataframe(df_train_main, hide_index=True, use_container_width=True)
    if df_input_main is not None:
        with st.expander('Xem dữ liệu dự báo'):
            st.dataframe(df_input_main, hide_index=True, use_container_width=True)

    st.divider()
    st.subheader('📅 Lịch lễ theo ngày cụ thể')
    st.info('Lịch mẫu chỉ để tham khảo. Hãy đối chiếu và đánh dấu đủ các ngày ảnh hưởng thực tế; '
            'nếu một tháng có ngày Lễ/Tết cụ thể, danh sách cụ thể thay thế số lượng tổng hợp tháng đó. '
            'Dòng chỉ có ghi chú không làm thay đổi loại ngày.')

    references = reference_holidays(history_file, target_file,
                                     years=[dt.date.today().year, st.session_state.get(f'visual_cal_year_{calendar_period}', calendar_period.year)])
    culture_rows = references.loc[references['Ghi chú'].eq('Ngày Văn hóa Việt Nam')]
    # Bổ sung vào phiên cũ hoặc năm mới xem, giữ các tháng người dùng đã xác nhận.
    known = st.session_state.get('culture_dates_seen', set())
    if 'holiday_dates_seed' not in st.session_state:
        st.session_state['holiday_dates_seed'] = references.copy()
    else:
        existing = st.session_state['holiday_dates_seed']
        confirmed = st.session_state.get('calendar_confirmed_months', set())
        added = culture_rows.loc[~culture_rows['Ngày'].isin(known | set(existing['Ngày']))]
        added = added.loc[[ (int(d[-4:]), 11) not in confirmed for d in added['Ngày'] ]]
        if not added.empty:
            st.session_state['holiday_dates_seed'] = pd.concat([existing, added], ignore_index=True)
            st.session_state['cal_sync_ver'] = st.session_state.get('cal_sync_ver', 0) + 1
    st.session_state['culture_dates_seen'] = known | set(culture_rows['Ngày'])

    btn_col1, btn_col2, btn_col3 = st.columns([2, 2, 2])
    with btn_col1:
        if st.button('📥 Nạp lại lịch Lễ/Tết tham khảo', use_container_width=True):
            st.session_state['holiday_dates_seed'] = references.copy()
            st.session_state['calendar_confirmed_months'] = set()
            st.session_state['cal_sync_ver'] = st.session_state.get('cal_sync_ver', 0) + 1
            st.rerun()
    with btn_col2:
        with st.popover('➕ Thêm nhanh khoảng ngày nghỉ Lễ/Tết', use_container_width=True):
            p_start = st.date_input('Từ ngày', value=calendar_period.start_time.date(), key=f'range_hol_start_{calendar_period}')
            p_end = st.date_input('Đến ngày', value=calendar_period.start_time.date(), key=f'range_hol_end_{calendar_period}')
            p_type = st.selectbox('Loại ngày nghỉ', ['Lễ', 'Tết'], key='range_hol_type')
            p_note = st.text_input('Ghi chú kỳ nghỉ', value='', key=f'range_hol_note_{calendar_period}')
            if st.button('✅ Thêm vào bảng ngày nghỉ', type='primary', use_container_width=True):
                if p_end < p_start:
                    st.error('Ngày kết thúc phải lớn hơn hoặc bằng ngày bắt đầu.')
                else:
                    cur_df = st.session_state.get(
                        'holiday_dates_seed',
                        pd.DataFrame(columns=['Ngày', 'Loại', 'Ghi chú'])
                    ).copy()
                    if 'Ghi chú' not in cur_df.columns:
                        cur_df['Ghi chú'] = ''
                    new_dates = pd.date_range(p_start, p_end, freq='D')
                    add_rows = [
                        {'Ngày': d.strftime('%d/%m/%Y'), 'Loại': p_type, 'Ghi chú': p_note}
                        for d in new_dates
                    ]
                    combined = pd.concat([cur_df, pd.DataFrame(add_rows)], ignore_index=True)
                    combined = combined.drop_duplicates(subset=['Ngày'], keep='last').reset_index(drop=True)
                    st.session_state['holiday_dates_seed'] = combined
                    st.session_state['cal_sync_ver'] = st.session_state.get('cal_sync_ver', 0) + 1
                    st.rerun()
    with btn_col3:
        if st.button('🧹 Xóa trống bảng ngày cụ thể (dùng tổng hợp cũ)', use_container_width=True):
            st.session_state['holiday_dates_seed'] = pd.DataFrame(columns=['Ngày', 'Loại', 'Ghi chú'])
            st.session_state['calendar_confirmed_months'] = set()
            st.session_state['cal_sync_ver'] = st.session_state.get('cal_sync_ver', 0) + 1
            st.rerun()

    initial_holiday_dates = st.session_state.get(
        'holiday_dates_seed',
        pd.DataFrame(columns=['Ngày', 'Loại', 'Ghi chú'])
    )
    if 'Ghi chú' not in initial_holiday_dates.columns:
        initial_holiday_dates = initial_holiday_dates.copy()
        initial_holiday_dates['Ghi chú'] = ''

    holiday_dates_editor = st.data_editor(
        initial_holiday_dates, num_rows='dynamic', hide_index=True, use_container_width=True,
        key=f"holiday_dates_editor_{st.session_state.get('cal_sync_ver', 0)}",
        column_config={
            'Ngày': st.column_config.TextColumn('Ngày', help='Nhập ngày theo định dạng dd/mm/yyyy hoặc yyyy-mm-dd'),
            'Loại': st.column_config.SelectboxColumn('Loại', options=['Lễ', 'Tết', 'Ghi chú'], required=True),
            'Ghi chú': st.column_config.TextColumn('Ghi chú sự kiện', help='Tên ngày nghỉ lễ/Tết'),
        })
    st.session_state['holiday_dates_seed'] = holiday_dates_editor
    holiday_dates = normalize_holiday_dates(holiday_dates_editor[['Ngày', 'Loại']])
    for _idx, _entry in holiday_dates_editor.iterrows():
        _text = _entry.get('Ngày', '')
        if pd.notna(_text) and str(_text).strip() and pd.isna(pd.to_datetime(str(_text), dayfirst=True, errors='coerce')):
            st.warning(f"Ngày '{_text}' không hợp lệ và chưa được dùng; hãy sửa theo dạng dd/mm/yyyy.")
    # A month explicitly reviewed in the visual calendar must not silently
    # reintroduce legacy holiday counts after all marked holidays are removed.
    for confirmed_y, confirmed_m in st.session_state.get('calendar_confirmed_months', set()):
        holidays_map[(int(confirmed_y), int(confirmed_m))] = (0, 0)
    if not holiday_dates.empty:
        st.success(f'Đã nhận {len(holiday_dates)} ngày lễ/Tết cụ thể.')

    st.divider()
    st.subheader('⚡ Ngày cắt điện cụ thể')
    st.caption('Nhập các ngày cắt điện theo dạng dd/mm/yyyy, cách nhau bằng dấu phẩy. Khi để trống, chương trình sử dụng cột Số ngày cắt điện trong Excel.')
    custom_outage_overrides = st.session_state.get('custom_outage_Overrides', {})
    months_rows = []
    for df in [df_train_main, df_input_main]:
        if df is not None:
            for _, r in df.iterrows():
                ym_pair = (int(r['Năm']), int(r['Tháng']))
                months_rows.append({
                    'Năm': ym_pair[0],
                    'Tháng': ym_pair[1],
                    'Ngày cắt điện cụ thể': custom_outage_overrides.get(ym_pair, ''),
                })
    for (oy, om), oval in sorted(custom_outage_overrides.items()):
        months_rows.append({'Năm': oy, 'Tháng': om, 'Ngày cắt điện cụ thể': oval})

    outage_seed = (
        pd.DataFrame(months_rows).drop_duplicates(['Năm', 'Tháng'])
        if months_rows
        else pd.DataFrame(columns=['Năm', 'Tháng', 'Ngày cắt điện cụ thể'])
    )
    outage_editor = st.data_editor(
        outage_seed, num_rows='dynamic', hide_index=True,
        use_container_width=True,
        key=f"outage_dates_editor_{st.session_state.get('cal_sync_ver', 0)}"
    )
    outage_dates_map = dataframe_outage_map(outage_editor)
    st.session_state['custom_outage_Overrides'] = dict(outage_dates_map)

    with st.expander('💾 Sao lưu / khôi phục lịch và ghi chú'):
        st.caption('Lịch và hệ số trong phiên làm việc có thể mất khi tải lại trang. '
                   'Hãy tải bản sao lưu lịch sau khi chỉnh sửa; bản sao lưu không chứa các file điện.')
        calendar_backup = dump_calendar(holiday_dates_editor, outage_dates_map,
                                        st.session_state.get('calendar_confirmed_months', set()),
                                        k_default, st.session_state.get('monthly_k_overrides', {}))
        st.download_button('Tải bản sao lưu lịch (.json)', data=calendar_backup,
                           file_name='lich_va_ghi_chu.json', mime='application/json')
        calendar_import = st.file_uploader('Chọn bản sao lưu lịch để khôi phục', type=['json'],
                                           key='calendar_backup_upload')
        if st.button('Khôi phục lịch từ tệp', disabled=calendar_import is None):
            try:
                restored_rows, restored_outages, restored_months, restored_common, restored_k = load_calendar(calendar_import.getvalue())
                st.session_state['holiday_dates_seed'] = restored_rows
                st.session_state['culture_dates_seen'] = set()
                st.session_state['custom_outage_Overrides'] = restored_outages
                st.session_state['calendar_confirmed_months'] = restored_months
                st.session_state['_pending_common_k'] = restored_common
                st.session_state['monthly_k_overrides'] = restored_k
                st.session_state['cal_sync_ver'] = st.session_state.get('cal_sync_ver', 0) + 1
                st.rerun()
            except (ValueError, TypeError, KeyError) as exc:
                st.error(f'Không khôi phục được lịch: {exc}')

    st.divider()
    render_interactive_day_marker(
        calendar_period, holidays_map, holiday_dates,
        outage_dates_map, k_default, df_train_main, df_input_main
    )

    if df_input_main is not None:
        st.divider()
        st.subheader('Kiểm tra cơ cấu lịch tháng dự báo')
        features_preview = tao_dac_trung(df_input_main, holidays_map, holiday_dates,
                                         outage_dates_map, k_default)
        preview_cols = ['Năm', 'Tháng', 'So_Ngay_Thuong', 'So_Ngay_T2', 'So_Ngay_T7',
                        'So_Ngay_CN', 'So_Ngay_Le_Nho', 'So_Ngay_Tet_Am',
                        'So_Ngay_Cat_Dien', 'Ngay_Tuong_Duong', 'Che_Do_Le', 'Che_Do_Cat_Dien']
        st.dataframe(features_preview[preview_cols], hide_index=True, use_container_width=True)

# ----------------------- Phân tích hệ số k -----------------------
with tabs[2]:
    render_empirical_k_calculator(holiday_dates, outage_dates_map, k_default,
                                  holidays_map=holidays_map, holiday_notes=holiday_dates_editor,
                                  forecast_input=df_input_main)

# Tách khóa của dự báo với kiểm định để cấu hình/kết quả luôn đi cùng nhau.
forecast_id = signature(MODEL_COLUMNS, df_train_main, df_input_main, snapshots, latest_issue_value, holidays_map, holiday_dates,
                        outage_dates_map, k_default)
if st.session_state.get('forecast_id') != forecast_id:
    st.session_state.pop('res_output', None)
    st.session_state.pop('unavailable', None)
    st.session_state['forecast_id'] = forecast_id

previous_forecast = st.session_state.get('res_output')
refresh_forecast = previous_forecast is not None and not set(MODEL_COLUMNS).issubset(previous_forecast.columns)
if refresh_forecast:
    st.session_state.pop('res_output', None)

with tabs[3]:
    st.subheader('Dự báo điện thương phẩm tháng n+1')
    st.write('Dự báo phát hành ngày 14 tháng n cho tháng n+1. Tập huấn luyện sử dụng điện thương phẩm đã chốt đến hết tháng n−1.')
    if df_train_main is None or df_input_main is None or snapshots is None:
        st.info('Cần tệp lịch sử đã chốt và tệp tháng đích hợp lệ.')
    elif st.button('Chạy dự báo', type='primary') or refresh_forecast:
        try:
            result, unavailable = run_forecasts(df_train_main, df_input_main, snapshots,
                                                holidays_map, holiday_dates, outage_dates_map, k_default, latest_issue_value, MODEL_COLUMNS)
            st.session_state.unavailable = unavailable
            if not result.empty:
                st.session_state.res_output = result
        except ValueError as exc:
            st.error(str(exc))
    unavailable = st.session_state.get('unavailable')
    if unavailable is not None and not unavailable.empty:
        st.warning('Các kỳ sau chưa thể phát hành dự báo.')
        st.dataframe(unavailable, hide_index=True)
    if 'res_output' in st.session_state:
        res = st.session_state.res_output
        if len(res) == 1:
            row = res.iloc[0]
            label = f"{int(row['Tháng']):02d}/{int(row['Năm'])}"
            cards = st.columns(2 if pd.notna(row.get(FILE_FORECAST)) else 1)
            cards[0].metric(f'Dự báo Hybrid tháng {label} · kỳ ngày 14',
                            f"{row[HYBRID]:,.0f} kWh".replace(',', '.'))
            if pd.notna(row.get(FILE_FORECAST)):
                cards[1].metric(f'Dự báo Hybrid tháng {label} · thời tiết trong file',
                                f"{row[FILE_FORECAST]:,.0f} kWh".replace(',', '.'))
                st.caption('Cột theo file dùng thời tiết đã nhập cho tháng đích. Ngày lưu của các giá trị này chưa được xác minh.')
            st.caption(f"Huấn luyện trên {int(row['Số tháng học'])} tháng có số liệu đã chốt đến {row['Tháng chốt cuối']}. "
                       f"Thời tiết cho dự báo kỳ ngày 14: {row['Nguồn thời tiết']}.")
        targets = list(periods(res))
        chart_target = (targets[0] if len(targets) == 1 else
                        st.selectbox('Kỳ phân tích trên đồ thị', targets, index=len(targets)-1,
                                     format_func=lambda month: month.strftime('%m/%Y')))
        chart_row = res.iloc[targets.index(chart_target)]
        closed = closed_history(df_train_main, chart_target)
        estimate = chart_row.get(ESTIMATE)
        archived = pd.notna(estimate)
        if not archived:
            estimate = chart_row.get(ISSUE_VALUE)
        settled_through = min(chart_target - 1, periods(closed).max())
        end = min(chart_target - 1, settled_through + 1)
        first = max(settled_through - 11, periods(closed).min() + 13)
        n_recent = end.ordinal - first.ordinal + 1
        replay = pd.DataFrame()
        if n_recent > 0:
            try:
                with st.spinner('Đang tái lập dự báo theo từng kỳ phát hành…'):
                    replay = recent_validation(closed, snapshots, n_recent, end, MODEL_COLUMNS)
            except ValueError as exc:
                st.warning(f'Chưa thể đối chiếu các kỳ dự báo. {exc}')
        visual_detail = replay.dropna(subset=[ACTUAL]).tail(12) if not replay.empty else replay
        st.subheader('Điện thương phẩm thực hiện và dự báo tháng ' + chart_target.strftime('%m/%Y'))
        series_fig = issue_figure(closed, chart_target, chart_row, estimate, replay if not replay.empty else None,
                                  estimate_archived=archived)
        error_fig = None
        show_figure(series_fig, 'san_luong_' + str(chart_target))
        st.caption(f'Đường màu đậm biểu diễn điện thương phẩm đã chốt. Mỗi đường màu còn lại nối dự báo của cùng '
                   f'một mô hình qua các kỳ. Điểm tháng {chart_target.strftime("%m/%Y")} là kết quả kỳ '
                   f'{issue_for(chart_target):%d/%m/%Y}. Các điểm trước đó là dự báo tái lập từ dữ liệu lịch sử.')
        last_actual = closed.loc[periods(closed) == chart_target - 1, ENERGY]
        if not last_actual.empty:
            text = (f'Điện thương phẩm thực hiện tháng {(chart_target - 1).strftime("%m/%Y")} '
                    f'đã chốt {last_actual.iloc[0]:,.0f} kWh. Số này được cập nhật sau ngày phát hành '
                    f'{issue_for(chart_target):%d/%m/%Y} và chỉ dùng để đối chiếu trong kỳ này.')
            if archived:
                text += (f' Ước thực hiện tại ngày 14 là {estimate:,.0f} kWh. '
                         f'Chênh lệch ước trừ thực hiện là {estimate - last_actual.iloc[0]:+,.0f} kWh.')
            st.caption(text.replace(',', '.'))
        if not visual_detail.empty:
            st.subheader('Đối chiếu dự báo ngoài mẫu với điện thương phẩm thực hiện')
            st.caption(f'{len(visual_detail)} tháng có sản lượng đã chốt. Mỗi tháng được dự báo theo dữ liệu '
                       'có tại kỳ phát hành tương ứng. Cách đối chiếu chuỗi thực hiện với chuỗi dự báo '
                       'được vận dụng từ Hình 8–9 của GloElecLoad.')
            show_figure(validation_figure(visual_detail, MODELS), 'thuc_te_va_du_bao_' + str(chart_target))
            st.subheader('Sai lệch dự báo điện thương phẩm theo tháng')
            error_fig = validation_figure(visual_detail, MODELS, errors=True)
            show_figure(error_fig, 'sai_so_' + str(chart_target))
            st.caption('Sai lệch bằng sản lượng dự báo trừ sản lượng thực hiện. Giá trị dương biểu thị dự báo cao, '
                       'giá trị âm biểu thị dự báo thấp. Có thể tải hình PNG bằng biểu tượng máy ảnh.')
            focus = st.selectbox('Phân tích sai số của mô hình',
                                 [m for m in MODELS if visual_detail[m].notna().any()])
            observed = visual_detail.dropna(subset=[focus])
            delta = observed[focus] - observed['Thực tế chốt']
            worst = delta.abs().idxmax()
            month = periods(observed.loc[[worst]])[0].strftime('%m/%Y')
            if delta.abs().max() > 0:
                direction = 'cao' if delta.at[worst] > 0 else 'thấp'
                st.write(f'Trong {len(observed)} tháng có thể đối chiếu, {focus} lệch nhiều nhất ở tháng {month}, '
                         f'dự báo {direction} hơn số chốt {abs(delta.at[worst])/1e6:.2f} triệu kWh.')
            else:
                st.write(f'{focus} trùng với số chốt trong cả {len(observed)} tháng đối chiếu.')
        else:
            st.info('Đồ thị sai số cần ít nhất 14 tháng đã chốt liên tục để có một kỳ đối chiếu.')
        st.subheader('Điện thương phẩm bình quân ngày theo tháng và năm')
        daily_fig = daily_energy_figure(closed)
        show_figure(daily_fig, 'thuong_pham_binh_quan_' + str(chart_target))
        st.caption('Mỗi ô bằng điện thương phẩm đã chốt của tháng chia cho số ngày dương lịch '
                   '(triệu kWh/ngày). Ô trắng là tháng chưa có số chốt. Hình 6 của GloElecLoad phân tích '
                   'phân bố công suất phụ tải AEMO theo vùng. Dữ liệu thương phẩm Tây Ninh cho phép so sánh '
                   'sản lượng bình quân giữa các tháng. Để phân tích phụ tải đỉnh (MW) cần số đo theo chu kỳ trong ngày.')
        main_cols = [c for c in [*MODELS, FILE_FORECAST] if c in res and res[c].notna().any()]
        st.dataframe(res[['Năm', 'Tháng', *main_cols]], hide_index=True, column_config={
            name: st.column_config.NumberColumn(format='localized', step=1) for name in main_cols})
        st.subheader('Đối chiếu điện thương phẩm ước và số đã chốt')
        st.caption('Bảng được tính tự động. Số ước là ước thực hiện cả tháng do đơn vị lưu tại ngày 14. '
                   'Số chốt lấy từ tệp lịch sử của cùng tháng. Chênh lệch dương nghĩa là đơn vị ước cao hơn thực hiện.')
        with st.expander('Số liệu lấy ở đâu?'):
            st.write(f'Nếu đơn vị có số ước, có thể đặt hai cột “{ISSUE}” và “{ESTIMATE}” (kWh) '
                     f'ngay trong tệp dự báo. Ở dòng tháng {chart_target.strftime("%m/%Y")}, ghi ngày '
                     f'{issue_for(chart_target):%d/%m/%Y} và số ước cả tháng {(chart_target-1).strftime("%m/%Y")} '
                     'đã lưu tại ngày đó. Cũng có thể sử dụng bảng Ban_luu_14 hoặc nạp lại báo cáo đã xuất.')
            st.write('Nếu chỉ có số chốt hoặc điện nhận/giao, để trống phần số ước. '
                     'Điện nhận và điện giao phục vụ tính hệ số ngày. Các mô hình cơ sở vẫn chạy.')
            st.caption('WAPE bằng tổng trị tuyệt đối của chênh lệch ước và chốt chia cho tổng sản lượng đã chốt, '
                       'nhân 100%. Chỉ tiêu tại ngày phát hành chỉ dùng các cặp đã chốt đến hết tháng trước đó.')
        audit_rows = []
        for (_, record), target in zip(res.iterrows(), periods(res)):
            pairs = estimate_pairs(df_train_main, snapshots, target)
            current = record.get(ESTIMATE)
            source = 'Bản lưu ngày 14'
            if pd.isna(current):
                current, source = record.get(ISSUE_VALUE), 'Dòng tháng phát hành trong file lịch sử'
            actuals = df_train_main.loc[periods(df_train_main) == target - 1, ENERGY]
            actual = actuals.iloc[0] if len(actuals) else None
            dated = record.get(ESTIMATE)
            gap = dated - actual if pd.notna(dated) and pd.notna(actual) else None
            stats = error_metrics(pairs['Chốt tháng n (kWh)'], pairs['Ước ngày 14 (kWh)']) if len(pairs) else {}
            audit_rows.append({'Tháng đích': str(target), 'Tháng ước': str(target - 1),
                               'Ước cả tháng (kWh)': current, 'Nguồn số ước': source if pd.notna(current) else 'Chưa có',
                               'Thực hiện sau phát hành (kWh)': actual,
                               'Sai lệch ước ngày 14 trừ thực hiện (kWh)': gap,
                               'Sai lệch so với số chốt (%)': 100 * gap / actual if pd.notna(gap) and actual else None,
                               'Số cặp ước – chốt trước kỳ này': len(pairs),
                               'WAPE của số ước (%)': stats.get('WAPE (%)'),
                               'Ước trừ chốt bình quân (kWh)': stats.get('Bias (kWh)')})
        audit = pd.DataFrame(audit_rows)
        if len(audit) == 1:
            item = audit.iloc[0]
            if pd.notna(item['Ước cả tháng (kWh)']):
                st.write(f"Số ước tháng {item['Tháng ước']} là **{item['Ước cả tháng (kWh)']:,.0f} kWh**."
                         .replace(',', '.'))
            if item['Số cặp ước – chốt trước kỳ này'] == 0:
                st.info('Trước kỳ phát hành chưa có cặp ước và chốt để tính WAPE lịch sử. '
                        'Khi có số chốt của tháng phát hành, bảng hiển thị riêng chênh lệch của kỳ đó.')
        st.dataframe(audit, hide_index=True)
        with st.expander('Số ước tháng phát hành và chi tiết đầu vào'):
            if ISSUE_VALUE in res:
                st.caption('Sản lượng tháng phát hành đọc từ dòng cuối file lịch sử. '
                           'Chỉ có bản lưu đúng mốc mới được dùng để kiểm định tín hiệu ước.')
            st.dataframe(res, hide_index=True)
            if res[EST_MODEL].isna().any():
                st.caption('Nhánh hybrid học thêm số ước cần ít nhất 12 kỳ học có số ước lưu ngày 14 và số ước của kỳ đang dự báo.')

with tabs[4]:
    st.subheader('Kiểm định theo ngày phát hành')
    st.write('Tại mỗi kỳ, tập huấn luyện chỉ gồm các tháng đã chốt đến hết n−1. Thời tiết đầu vào lấy từ bản lưu ngày 14 hoặc trung bình cùng tháng trong các năm đã chốt. '
             'Ngày tương đương lấy từ bản lưu của kỳ hoặc lịch tham chiếu của dự án với k mặc định và 0 ngày cắt điện theo kế hoạch.')
    st.caption('Giữ các kỳ cuối để kiểm tra sau khi đã chọn phương án trên giai đoạn phát triển. '
               'Tách một tháng đệm để phản ánh độ trễ chốt số liệu. Cấu hình mô hình và tham số khởi tạo ngẫu nhiên được giữ cố định. Các dòng cùng tập so sánh dùng đúng cùng tháng.')
    available = len(df_train_main) - 13 if df_train_main is not None else 0
    if available < 3 or snapshots is None:
        st.info('Cần ít nhất 16 tháng liên tục đã chốt và bảng ngày 14 hợp lệ nếu đã nạp.')
        n = holdout = 0
    else:
        n = int(st.number_input('Tổng số tháng đánh giá cuối chuỗi', 3, available, min(24, available)))
        holdout = int(st.number_input('Số tháng dành cho kiểm tra cuối', 1, n - 2, min(6, max(1, (n - 1) // 2))))
    eval_id = signature(MODEL_COLUMNS, df_train_main, snapshots, n, holdout)
    if st.session_state.get('eval_id') != eval_id:
        st.session_state.pop('evaluation', None)
        st.session_state['eval_id'] = eval_id
    previous_evaluation = st.session_state.get('evaluation')
    refresh_evaluation = previous_evaluation is not None and not set(MODEL_COLUMNS).issubset(previous_evaluation[1].columns)
    if refresh_evaluation:
        st.session_state.pop('evaluation', None)
    if n and (st.button('Chạy kiểm định') or refresh_evaluation):
        try:
            st.session_state.evaluation = run_backtest(df_train_main, snapshots, n, holdout, MODEL_COLUMNS)
        except ValueError as exc:
            st.error(str(exc))
    if 'evaluation' in st.session_state:
        metrics, detail = st.session_state.evaluation
        st.markdown('**Kiểm định Hybrid theo Bảng III và Hình 8–9 của GloElecLoad**')
        st.caption('MAE và RMSE dùng kWh. MAPE, sMAPE và WAPE dùng %. Bias dương là dự báo cao. Mỗi kỳ tương ứng một tháng Tây Ninh.')
        st.dataframe(metrics, hide_index=True)
        final = detail.loc[detail['Giai đoạn'].eq('Kiểm tra cuối')]
        st.markdown('**Điện thương phẩm thực hiện và dự báo trên tập kiểm tra cuối kỳ**')
        show_figure(validation_figure(final, MODELS), 'kiem_tra_cuoi')
        st.dataframe(detail, hide_index=True)
        model = st.selectbox('Mô hình xem sai số từng tháng', [m for m in MODELS if detail[m].notna().any()])
        st.markdown('**Ảnh hưởng của biến ước thực hiện đến sai số dự báo tháng kế tiếp**')
        paired = final.dropna(subset=[LAG_MODEL, EST_MODEL])
        if paired.empty:
            st.write(f'Có 0/{len(final)} tháng kiểm tra so được hai nhánh Hybrid có và không có số ước. '
                     'Chưa xác định được việc thêm số ước có giảm sai số dự báo.')
        else:
            values = [{'Mô hình': m, **error_metrics(paired['Thực tế chốt'], paired[m])}
                      for m in [LAG_MODEL, EST_MODEL]]
            st.dataframe(pd.DataFrame(values)[['Mô hình','Số kỳ','MAE (kWh)','WAPE (%)','Bias (kWh)']], hide_index=True)
            st.caption('Hai dòng dùng cùng những tháng kiểm tra. So sánh mô hình cùng có độ trễ, chỉ khác biến số ước.')
        errors = detail[['Năm', 'Tháng', 'Tháng có Tết', 'Giai đoạn']].copy()
        errors['Sai số (kWh)'] = detail[model] - detail['Thực tế chốt']
        errors['APE (%)'] = 100 * errors['Sai số (kWh)'].abs() / detail['Thực tế chốt'].where(detail['Thực tế chốt'] != 0)
        st.dataframe(errors, hide_index=True)
        st.download_button('Tải kết quả kiểm định Excel', data=excel_bytes({'Danh_gia': metrics, 'Tung_moc': detail}),
                           file_name='kiem_dinh_ngay_14.xlsx')

with tabs[0]:
    st.subheader('Điện thương phẩm Tây Ninh')
    if 'res_output' in st.session_state:
        res = st.session_state.res_output
        st.dataframe(res[['Năm', 'Tháng', ISSUE, 'Tháng chốt cuối', *[m for m in MODELS if res[m].notna().any()]]], hide_index=True)
    else:
        st.write('Nạp hai tệp Excel của đơn vị, chọn tháng cần dự báo và mở mục Dự báo. Hệ số ngày tương đương có thể tính từ sản lượng điện nhận và điện giao.')
    if df_input_main is not None:
        for target in periods(df_input_main):
            st.caption(f'Kỳ {issue_for(target):%d/%m/%Y} dự báo tháng {target.strftime("%m/%Y")}. '
                       f'Tháng chốt cuối cho huấn luyện là {(target-2).strftime("%m/%Y")}. '
                       f'Số ước tại ngày phát hành thuộc tháng {(target-1).strftime("%m/%Y")}.')
    else:
        st.caption('Mỗi dòng trong tệp dự báo xác định một tháng đích. Ứng dụng tự tính ngày phát hành '
                   'và tháng chốt cuối, kể cả khi chuyển năm.')

with tabs[5]:
    st.subheader('Xuất kết quả dự báo')
    if 'res_output' not in st.session_state:
        st.info('Chạy dự báo để tải kết quả.')
    else:
        result = st.session_state.res_output
        calendar_detail = calendar_detail_for_dataframe(df_input_main, holidays_map, holiday_dates, outage_dates_map, k_default)
        sources = pd.DataFrame({'Tham số': ['Seed', 'Dấu vết đầu vào', 'Hệ số lịch đang dùng', 'Đơn vị'],
                                'Giá trị': ['42', forecast_id, str(k_default), 'kWh']})
        sections = [
            ('Lịch và hệ số theo ngày', calendar_detail, 'Lich_dang_dung'),
            ('Thông số kỳ phát hành', sources, 'Tham_so'),
            ('Dự báo tái lập và thực hiện từng tháng (kWh)', visual_detail, 'Doi_chieu_bieu_do'),
            ('Các kỳ chưa đủ dữ liệu', st.session_state.get('unavailable'), 'Ky_chua_du_bao')]
        if 'evaluation' in st.session_state:
            scores, detail = st.session_state.evaluation
            sections += [('Chỉ tiêu kiểm định', scores, 'Danh_gia'),
                         ('Kiểm định theo từng kỳ phát hành', detail, 'Sai_so_thang'),
                         ('Tập kiểm tra cuối kỳ để đối chiếu Orange', final[['Năm', 'Tháng', ISSUE, 'Tháng chốt cuối', ACTUAL, *MODELS]], 'Kiem_tra_cuoi_Orange')]
        st.write(f'Báo cáo tháng {chart_target.strftime("%m/%Y")} gồm bảng dự báo từng mô hình, đồ thị '
                 'sản lượng, sai lệch theo tháng và điện thương phẩm bình quân ngày. Trang Số liệu tập hợp '
                 'dữ liệu dùng để đối chiếu và kết quả của tất cả các kỳ đã chạy.')
        st.download_button('Tải báo cáo Excel',
                           data=period_report(chart_target, result, audit, series_fig, error_fig, daily_fig, snapshots, sections),
                           file_name=f'Bao_cao_dien_thuong_pham_{chart_target.strftime("%Y_%m")}.xlsx', type='primary')
