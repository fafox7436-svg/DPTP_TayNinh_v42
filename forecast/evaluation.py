"""Kiểm định tái hiện từng lần phát hành ngày 14, ghép cặp theo tháng đích."""
import numpy as np
import pandas as pd

from .config import ENERGY, ESTIMATE, EST_MODEL, MODELS
from .issued import periods
from .replay import replay_months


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
        if not paired.empty:
            groups.append(('Có dự báo dùng số ước', paired))
        for group, data in groups:
            for model in MODELS:
                if data[model].isna().any():
                    continue
                values = metrics(data['Thực tế chốt'], data[model])
                rows.append({'Giai đoạn': stage, 'Tập so sánh': group, 'Mô hình': model,
                             **values})
    return pd.DataFrame(rows)


def backtest(history, snapshots, default_holidays, n_months, test_months):
    if not 1 <= test_months <= n_months - 2:
        raise ValueError('Cần có tháng phát triển, tháng đệm và tháng kiểm tra cuối.')
    detail = replay_months(history, snapshots, default_holidays, n_months)
    development = n_months - test_months - 1
    detail['Giai đoạn'] = ['Phát triển'] * development + ['Tháng đệm'] + ['Kiểm tra cuối'] * test_months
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
