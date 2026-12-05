"""Kiểm định tái hiện từng lần phát hành ngày 14, ghép cặp theo tháng đích."""
import numpy as np
import pandas as pd

from .config import DEFAULT_K, ENERGY, ESTIMATE, EST_MODEL, EST_BASE, MODELS, SEASONAL
from .data import tao_dac_trung
from .issued import HOLIDAY_COUNTS, forecast_one, periods, prepare_history


def metrics(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    errors = pred - actual
    ae = np.abs(errors)
    nonzero = actual != 0
    denom = np.abs(actual) + np.abs(pred)
    total = np.abs(actual).sum()
    ss = ((actual - actual.mean()) ** 2).sum()
    return {'Số kỳ': len(actual), 'MAE (kWh)': ae.mean(), 'RMSE (kWh)': np.sqrt((errors ** 2).mean()),
            'MAPE (%)': (ae[nonzero] / np.abs(actual[nonzero])).mean() * 100 if nonzero.any() else np.nan,
            'Số kỳ MAPE': int(nonzero.sum()), 'WAPE (%)': 100 * ae.sum() / total if total else np.nan,
            'sMAPE (%)': 200 * np.divide(ae, denom, out=np.zeros_like(ae), where=denom > 0).mean(),
            'Bias (kWh)': errors.mean(), 'R²': 1 - (errors ** 2).sum() / ss if ss else np.nan}


def summarize(detail):
    rows = []
    for stage, segment in detail[detail['Giai đoạn'] != 'Tháng đệm'].groupby('Giai đoạn', sort=False):
        groups = [('Đủ các kỳ', segment)]
        paired = segment.dropna(subset=[EST_MODEL])
        estimate_only = segment.dropna(subset=[EST_BASE])
        if 0 < len(estimate_only) < len(segment) and not estimate_only.index.equals(paired.index):
            groups.append(('Có phương án số ước cùng kỳ', estimate_only))
        if not paired.empty:
            groups.append(('Có dự báo dùng số ước', paired))
        for group, data in groups:
            for model in MODELS:
                if data[model].isna().any():
                    continue
                values = metrics(data['Thực tế chốt'], data[model])
                ref = (data[SEASONAL] - data['Thực tế chốt']).abs().mean()
                skill = 100 * (1 - values['MAE (kWh)'] / ref) if ref > 0 else np.nan
                rows.append({'Giai đoạn': stage, 'Tập so sánh': group, 'Mô hình': model,
                             **values, 'Giảm MAE so với cùng kỳ (%)': skill})
    return pd.DataFrame(rows)


def backtest(history, snapshots, default_holidays, n_months, test_months):
    prepared = prepare_history(history, default_holidays)
    # First eligible target needs 12 closed months plus the current (unchốt) month.
    if not (1 <= test_months <= n_months - 2 and n_months <= len(prepared) - 13):
        raise ValueError('Cần đủ tháng cho tập phát triển và tập kiểm tra cuối, sau 12 tháng chốt ban đầu.')
    selected = prepared.index[-n_months:]
    # Dựng lịch đích chỉ từ năm/tháng. Không truyền thực đo thời tiết, cắt điện hay k của phiên.
    calendar = tao_dac_trung(prepared.loc[selected, ['Năm', 'Tháng']], HOLIDAY_COUNTS,
                             default_holidays, k_dict=DEFAULT_K)
    rows = []
    for i, target in enumerate(selected):
        row = forecast_one(prepared, target, snapshots, calendar.loc[[target]])
        first_test = n_months - test_months
        if i == first_test - 1:
            row['Giai đoạn'] = 'Tháng đệm'
        else:
            row['Giai đoạn'] = 'Phát triển' if i < first_test else 'Kiểm tra cuối'
        row['Thực tế chốt'] = float(prepared.at[target, ENERGY])
        row['Tháng có Tết'] = bool(calendar.at[target, 'So_Ngay_Tet_Am'])
        rows.append(row)
    detail = pd.DataFrame(rows)
    return summarize(detail), detail


def estimate_pairs(history, snapshots, target):
    """Ghép đúng tháng phát hành với số chốt có tại ngày dự báo target."""
    closed = history.loc[periods(history) <= target - 2]
    actual = closed.set_index(periods(closed))[ENERGY].rename('Chốt tháng n (kWh)')
    estimate = snapshots[ESTIMATE].dropna().copy()
    estimate.index = estimate.index.to_period('M')
    paired = pd.concat([estimate.rename('Ước ngày 14 (kWh)'), actual], axis=1, join='inner').dropna().sort_index()
    paired['Sai lệch ước − chốt (kWh)'] = paired['Ước ngày 14 (kWh)'] - paired['Chốt tháng n (kWh)']
    paired.insert(0, 'Tháng phát hành', paired.index.astype(str))
    return paired.reset_index(drop=True)


def transfer_diagnostic(history, targets):
    """Phép thử sau khi chốt tháng n, tách khỏi mọi dự báo phát hành."""
    actual = history.set_index(periods(history))[ENERGY]
    def at(lag):
        return actual.reindex(targets - lag).to_numpy(float)
    denominator = at(13)
    ratio = np.divide(at(12), denominator, out=np.full(len(targets), np.nan), where=denominator > 0)
    return pd.DataFrame({'Tháng đích': targets.astype(str), 'Chốt tháng n+1 (kWh)': at(0),
                         'Đối chiếu dùng số chốt tháng n (kWh)': at(1) * ratio}).dropna()
