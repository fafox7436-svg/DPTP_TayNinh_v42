"""Biểu đồ sản lượng điện thương phẩm và kiểm định dự báo theo tháng."""
import pandas as pd
import plotly.graph_objects as go

from .config import ENERGY, EST_MODEL, HYBRID, LAG_MODEL, MODELS, NEURAL, RF_HYBRID
from .issued import periods

ACTUAL = 'Thực tế chốt'  # Tên cột trong báo cáo Excel.
ACTUAL_LABEL = 'Điện thương phẩm thực hiện (đã chốt)'
UNIT = 'Điện thương phẩm (triệu kWh)'
COLORS = {ACTUAL: '#172f46', HYBRID: '#007c72', RF_HYBRID: '#ae500c',
          NEURAL: '#7445a5', LAG_MODEL: '#296ab4', EST_MODEL: '#ba3863'}
MARKERS = {HYBRID: 'diamond', RF_HYBRID: 'square', NEURAL: 'triangle-up',
           LAG_MODEL: 'cross', EST_MODEL: 'star'}
DASHES = {HYBRID: 'solid', RF_HYBRID: 'dash', NEURAL: 'dot',
          LAG_MODEL: 'dashdot', EST_MODEL: 'longdash'}
HOVER = '%{y:,.3f} triệu kWh<extra>%{fullData.name}</extra>'


def format_chart(fig, unit):
    fig.update_layout(height=475, template='plotly_white', hovermode='x unified', showlegend=True,
                      margin=dict(l=12, r=18, t=16, b=10),
                      legend=dict(orientation='h', y=-.24, x=0),
                      xaxis=dict(title='Tháng', type='date', tickformat='%m/%Y', hoverformat='%m/%Y'),
                      yaxis=dict(title=unit, gridcolor='#e3e9ee', separatethousands=True))
    return fig


def coordinates(series):
    # Gửi mảng JSON thông thường cho trình vẽ của Streamlit, kể cả tháng thiếu.
    dates = series.index.to_timestamp().strftime('%Y-%m-%d').tolist()
    values = [None if pd.isna(v) else float(v) / 1e6 for v in series]
    return dates, values


def add_series(fig, series, name, *, errors=False):
    if not series.notna().any():
        return
    dates, values = coordinates(series)
    if errors:
        fig.add_bar(x=dates, y=values, name=name, marker_color=COLORS[name],
                    hovertemplate='%{y:+,.3f} triệu kWh<extra>%{fullData.name}</extra>')
        return
    actual = name == ACTUAL
    fig.add_scatter(x=dates, y=values, name=ACTUAL_LABEL if actual else name,
                    mode='lines+markers', connectgaps=False, hovertemplate=HOVER,
                    line=dict(color=COLORS[name], width=3 if actual else 2, dash=DASHES.get(name, 'solid')),
                    marker=dict(symbol=MARKERS.get(name, 'circle'), size=6 if actual else 8))


def issue_figure(closed, target, forecast, estimate, replay=None, *, estimate_archived=False):
    fig = go.Figure()
    observed = closed.set_index(periods(closed))[ENERGY]
    observed = observed.loc[observed.index <= target]
    first = min(target - 12, observed.index.max() - 11) if not observed.empty else target - 12
    grid = pd.period_range(first, target, freq='M')
    observed = observed.reindex(grid)
    if observed.notna().any():
        add_series(fig, observed.loc[observed.first_valid_index():observed.last_valid_index()], ACTUAL)
    if pd.notna(estimate):
        fig.add_scatter(x=[(target - 1).start_time.strftime('%Y-%m-%d')], y=[float(estimate) / 1e6],
                        name='Ước thực hiện tại ngày 14' if estimate_archived else 'Ước thực hiện theo tệp lịch sử',
                        mode='markers', marker=dict(symbol='circle-open', size=14, color='#57636c'),
                        hovertemplate=HOVER)
    prior = pd.DataFrame(index=grid) if replay is None else replay.set_index(periods(replay)).reindex(grid)
    for name in MODELS:
        series = prior[name].copy() if name in prior else pd.Series(float('nan'), index=grid)
        series.at[target] = forecast.get(name)
        if series.notna().any():
            add_series(fig, series.loc[series.first_valid_index():series.last_valid_index()], name)
    return format_chart(fig, UNIT)


def validation_figure(detail, models, *, errors=False):
    indexed = detail.set_index(periods(detail)).sort_index()
    fig = go.Figure()
    if not errors:
        add_series(fig, indexed[ACTUAL], ACTUAL)
    for name in models:
        if name in indexed:
            value = indexed[name] - indexed[ACTUAL] if errors else indexed[name]
            add_series(fig, value, name, errors=errors)
    if errors:
        fig.add_hline(y=0, line_color=COLORS[ACTUAL], line_width=1)
    return format_chart(fig, 'Sai lệch dự báo (triệu kWh)' if errors else UNIT)


def daily_energy_figure(closed):
    dates = periods(closed)
    daily = closed.assign(binh_quan=closed[ENERGY] / dates.days_in_month / 1e6)
    grid = daily.pivot(index='Năm', columns='Tháng', values='binh_quan').reindex(columns=range(1, 13))
    values = [[None if pd.isna(v) else float(v) for v in row] for row in grid.to_numpy()]
    years = [str(y) for y in grid.index]
    fig = go.Figure(go.Heatmap(x=list(grid.columns), y=years, z=values, colorscale='Teal',
                               colorbar=dict(title='Triệu kWh/ngày'), hoverongaps=False,
                               hovertemplate='Tháng %{x}/%{y}<br>%{z:,.3f} triệu kWh/ngày<extra></extra>'))
    fig.update_layout(template='plotly_white', height=max(265, min(600, 120 + 42 * len(years))),
                      margin=dict(l=12, r=12, t=12, b=12),
                      xaxis=dict(title='Tháng', tickmode='linear', dtick=1),
                      yaxis=dict(title='Năm', type='category', autorange='reversed'))
    return fig
