"""Dự báo tháng đích t tại ngày 14 tháng t-1 từ số chốt đến t-2."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (DEFAULT_HOLIDAYS, DEFAULT_K, ENERGY, ISSUE, ESTIMATE, WEATHER,
                     FUTURE_WEATHER, PLAN_DAYS, SNAP_COLS, EQ, LAGS, SIGNAL, SEASONAL, EST_BASE)
from .data import tao_dac_trung
from .models import fit_models


HOLIDAY_COUNTS = {(r['Năm'], r['Tháng']): (r['Tết Âm'], r['Lễ Nhỏ']) for r in DEFAULT_HOLIDAYS}


def issue_for(target):
    return (target - 1).start_time + pd.Timedelta(days=13)


def periods(df):
    return pd.PeriodIndex.from_fields(year=df['Năm'].astype(int), month=df['Tháng'].astype(int), freq='M')


def read_snapshots(raw=None):
    if raw is None or raw.empty:
        return pd.DataFrame(columns=SNAP_COLS[1:], index=pd.DatetimeIndex([], name=ISSUE), dtype=float)
    frame = raw.copy()
    frame.columns = frame.columns.astype(str).str.strip()
    if ISSUE not in frame or frame.columns.duplicated().any():
        raise ValueError('Bảng lưu ngày 14 cần cột Ngày phát hành và tên cột duy nhất.')
    if not set(frame.columns).intersection(SNAP_COLS[1:]):
        raise ValueError('Bảng ngày 14 cần ít nhất một cột số ước, thời tiết dự báo hoặc ngày tương đương kế hoạch.')
    def parse_day(value):
        if isinstance(value, (int, float)):
            return pd.NaT
        if isinstance(value, str) and '/' in value:
            return pd.to_datetime(value, format='%d/%m/%Y', errors='coerce')
        return pd.to_datetime(value, errors='coerce')
    dates = pd.to_datetime(frame[ISSUE].map(parse_day)).dt.normalize()
    if dates.isna().any() or not dates.dt.day.eq(14).all() or dates.duplicated().any():
        raise ValueError('Mỗi kỳ cần đúng một ngày phát hành vào ngày 14, dạng ngày Excel, YYYY-MM-DD hoặc dd/mm/yyyy.')
    frame = frame.reindex(columns=SNAP_COLS[1:]).set_axis(dates)
    numeric = frame.apply(pd.to_numeric, errors='coerce')
    if (frame.notna() & numeric.isna()).any().any() or np.isinf(numeric.to_numpy(float)).any():
        raise ValueError('Bảng ngày 14 có giá trị không phải số hữu hạn.')
    if (numeric[ESTIMATE].dropna() < 0).any() or (numeric[PLAN_DAYS].dropna() <= 0).any():
        raise ValueError('Số ước phải không âm, ngày tương đương kế hoạch phải dương.')
    if not numeric[FUTURE_WEATHER[0]].dropna().between(-50, 60).all():
        raise ValueError('Nhiệt độ dự báo dùng °C, kiểm tra lại số ngoài khoảng −50 đến 60.')
    if not numeric[FUTURE_WEATHER[1]].dropna().between(0, 100).all():
        raise ValueError('Độ ẩm dự báo cần ở đơn vị %.')
    return numeric.sort_index()


def prepare_history(history, holiday_dates):
    ordered = history.sort_values(['Năm', 'Tháng']).reset_index(drop=True).copy()
    idx = periods(ordered)
    if idx.empty or idx.has_duplicates:
        raise ValueError('Lịch sử rỗng hoặc trùng tháng.')
    gaps = pd.period_range(idx.min(), idx.max(), freq='M').difference(idx)
    if len(gaps):
        raise ValueError('Thiếu tháng lịch sử: ' + ', '.join(map(str, gaps)) + '. Kiểm tra tệp số chốt.')
    y = pd.to_numeric(ordered[ENERGY], errors='coerce')
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError('Điện thương phẩm chốt phải hữu hạn và không âm.')
    ordered[ENERGY] = y
    # Lịch huấn luyện cố định. Không hồi tố các hệ số đang thử cho tháng tương lai.
    hist = tao_dac_trung(ordered, HOLIDAY_COUNTS, holiday_dates, k_dict=DEFAULT_K)
    hist.index = idx
    return hist


def add_signals(grid, hist, snapshots):
    # Tra theo tháng thực, kể cả khi bảng dự báo chứa nhiều kỳ không liên tiếp.
    rates = hist[ENERGY] / hist.index.days_in_month
    def rate(lag):
        return rates.reindex(grid.index - lag).to_numpy(float)
    grid[LAGS[0]] = rate(2)
    grid[LAGS[1]] = rate(12)
    grid[LAGS[2]] = (rate(2) + rate(3) + rate(4)) / 3
    issues = pd.DatetimeIndex([issue_for(p) for p in grid.index])
    estimates = snapshots[ESTIMATE].reindex(issues).to_numpy(float)
    grid[SIGNAL] = np.log1p(estimates / (grid.index - 1).days_in_month) - np.log1p(rate(2))
    return grid


def closed_history(history, last_closed):
    mask = periods(history) <= last_closed
    if 'Trạng thái' in history:
        mask &= history['Trạng thái'].isin(['chốt', 'đã chốt']).to_numpy()
    return history.loc[mask].copy()


def forecast_one(prepared, target, snapshots, calendar_row, seed=42, *, use_file_weather=False):
    issue = issue_for(target)
    train = prepared.loc[prepared.index <= target - 2].copy()
    if target - 2 not in train.index:
        raise ValueError(f'{target}: thiếu số thương phẩm chốt tháng {target - 2} tại ngày {issue.date()}.')
    if len(train) < 12:
        raise ValueError(f'{target}: cần ít nhất 12 tháng đã chốt đến {target - 2}.')
    train = add_signals(train, train, snapshots)
    current = calendar_row.copy().set_axis(pd.PeriodIndex([target], freq='M'))
    if current.iloc[0]['Năm'] != target.year or current.iloc[0]['Tháng'] != target.month:
        raise ValueError('Tháng trong lịch và kỳ dự báo không khớp.')
    current = add_signals(current, train, snapshots)
    snap = snapshots.reindex([issue]).iloc[0]
    weather_source = []
    for name, forecast_name in zip(WEATHER, FUTURE_WEATHER):
        if name not in train:
            current = current.drop(columns=name, errors='ignore')
            continue
        val = snap[forecast_name]
        if pd.isna(val) and use_file_weather and pd.notna(current.iloc[0].get(name)):
            val = current.iloc[0][name]
            weather_source.append(name + ' từ file dự báo (chưa xác minh ngày lưu)')
        elif pd.isna(val):
            same_month = train.loc[train['Tháng'] == target.month, name].dropna()
            if same_month.empty:
                raise ValueError(f'{target}: thiếu {name} của cùng tháng trong lịch sử.')
            val = same_month.mean()
            weather_source.append(name + ' cùng tháng lịch sử')
        else:
            weather_source.append(name + ' lưu ngày 14')
        current[name] = float(val)
    calendar_days = float(current[EQ].iloc[0])
    if pd.notna(snap[PLAN_DAYS]):
        current[EQ] = float(snap[PLAN_DAYS])
    predictions = fit_models(train, current, seed, compare=True)
    same_year_ago = train[ENERGY].get(target - 12, np.nan)
    previous_year_month = train[ENERGY].get(target - 13, np.nan)
    estimate_baseline = (snap[ESTIMATE] * same_year_ago / previous_year_month
                         if previous_year_month > 0 else np.nan)
    return {
        'Năm': target.year, 'Tháng': target.month, ISSUE: issue.date().isoformat(),
        'Tháng chốt cuối': str(train.index[-1]), 'Số tháng học': len(train),
        ESTIMATE: snap[ESTIMATE], 'Số kỳ học có tín hiệu ước': int(train[SIGNAL].notna().sum()),
        'Nguồn thời tiết': ', '.join(weather_source) or 'Chỉ biến lịch',
        'Nguồn ngày tương đương': 'Bản lưu ngày 14' if pd.notna(snap[PLAN_DAYS]) else 'Lịch đầu vào',
        'Ngày tương đương lịch': calendar_days, 'Ngày tương đương': float(current[EQ].iloc[0]),
        SEASONAL: same_year_ago, EST_BASE: estimate_baseline, **{name: float(value[0]) for name, value in predictions.items()}
    }
