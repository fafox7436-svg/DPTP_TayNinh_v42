"""Xu hướng tuyến tính trong miền log và mô hình học phần dư."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import FEATURES, DAILY, RAW, DIRECT, EQ, EST_MODEL, HYBRID, LAGS, LAG_MODEL, SIGNAL, TREND
from .data import tao_dac_trung


def fit_models(train, future, seed, compare=False):
    # Điểm vào chung cho dự báo thật và mọi mốc kiểm định.
    cols = [c for c in FEATURES if c in train and c in future and c != 'Bien_Ngoai_Sinh']
    x, xp = train[cols], future[cols]
    if not np.isfinite(x).all().all() or not np.isfinite(xp).all().all():
        raise ValueError('Đặc trưng lịch và thời tiết dùng cho mô hình phải có số hữu hạn.')
    if (train[EQ] <= 0).any() or (future[EQ] <= 0).any():
        raise ValueError('Ngày tương đương phải dương.')
    y = np.log1p(train['Tổng thương phẩm'].to_numpy() / train[EQ].to_numpy())

    def time(frame):
        return (frame['Năm'] * 12 + frame['Tháng']).to_numpy().reshape(-1, 1)

    trend = LinearRegression().fit(time(train), y)
    baseline = trend.predict(time(future))
    residual = y - trend.predict(time(train))
    scaler = StandardScaler()
    nn = MLPRegressor(hidden_layer_sizes=(10, 15, 10), activation='relu', solver='lbfgs',
                      alpha=0.1, max_iter=5000, random_state=seed)
    nn.fit(scaler.fit_transform(x), y)
    rf = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1).fit(x, residual)

    def boosted(features, outcome):
        model = XGBRegressor(n_estimators=100, learning_rate=.05, max_depth=4,
                             reg_alpha=.1, random_state=seed, n_jobs=1)
        model.fit(train[features], outcome)
        return model.predict(future[features])

    log_predictions = {
        'Neural Network': nn.predict(scaler.transform(xp)),
        'Random Forest': baseline + rf.predict(xp),
        HYBRID: baseline + boosted(cols, residual), TREND: baseline,
    }
    if compare:
        log_predictions[DIRECT] = boosted(cols, y)
        with_lags = cols + LAGS
        log_predictions[LAG_MODEL] = baseline + boosted(with_lags, residual)
        # XGBoost gère les données historiques manquantes. Aucun remplacement par le réalisé.
        log_predictions[EST_MODEL] = np.full(len(future), np.nan)
        if train[SIGNAL].notna().sum() >= 12 and future[SIGNAL].notna().all():
            log_predictions[EST_MODEL] = baseline + boosted(with_lags + [SIGNAL], residual)

    predictions = {}
    for name, log_value in log_predictions.items():
        values = np.expm1(log_value) * future[EQ].to_numpy()
        if not (compare and name == EST_MODEL and np.isnan(log_value).all()) and not np.isfinite(values).all():
            raise ValueError(f'{name}: dự báo vượt miền số hữu hạn.')
        predictions[name] = np.maximum(values, 0)
    if compare:
        volume = train['Tổng thương phẩm'].to_numpy()
        predictions[RAW] = np.maximum(0, boosted(cols, volume))
        predictions[DAILY] = np.maximum(0, boosted(cols, volume / train[EQ]) * future[EQ].to_numpy())
    return predictions


def chay_mo_hinh_goc(df_train, df_input, holidays_map, k_dict, seed=42,
                     holiday_dates=None, outage_dates_map=None):
    """Giao diện tương thích cho các mã gọi bốn chuỗi dự báo."""
    train = tao_dac_trung(df_train.copy(), holidays_map, holiday_dates, outage_dates_map, k_dict)
    future = tao_dac_trung(df_input.copy(), holidays_map, holiday_dates, outage_dates_map, k_dict)
    result = fit_models(train, future, seed)
    return tuple(pd.Series(result[m], index=future.index)
                 for m in ('Neural Network', 'Random Forest', 'XGBoost', 'Xu hướng'))
