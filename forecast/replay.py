"""Tái lập dự báo theo tháng đích và dữ liệu có tại ngày phát hành."""
import numpy as np
import pandas as pd

from .config import DEFAULT_K, ENERGY
from .data import tao_dac_trung
from .issued import HOLIDAY_COUNTS, forecast_one, prepare_history


def replay_months(history, snapshots, default_holidays, n_months, *, end=None):
    prepared = prepare_history(history, default_holidays)
    # Có thể tái lập cả tháng liền sau số chốt cuối. Số thực hiện tháng đó để trống.
    end = prepared.index[-1] if end is None else end
    first = end - (n_months - 1)
    if n_months < 1 or first < prepared.index[0] + 13 or end > prepared.index[-1] + 1:
        raise ValueError('Chưa đủ lịch sử để tái lập các kỳ đã chọn.')
    selected = pd.period_range(first, end, freq='M')
    months = pd.DataFrame({'Năm': selected.year, 'Tháng': selected.month}, index=selected)
    calendar = tao_dac_trung(months, HOLIDAY_COUNTS, default_holidays, k_dict=DEFAULT_K)
    rows = []
    for target in selected:
        row = forecast_one(prepared, target, snapshots, calendar.loc[[target]])
        row['Thực tế chốt'] = prepared[ENERGY].get(target, np.nan)
        row['Tháng có Tết'] = bool(calendar.at[target, 'So_Ngay_Tet_Am'])
        rows.append(row)
    return pd.DataFrame(rows)
