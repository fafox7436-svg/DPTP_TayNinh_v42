"""Đồ thị tháng cho kỳ phát hành và các lần dự báo lại trên lịch sử."""
import pandas as pd
import plotly.graph_objects as go

from .config import ENERGY, EST_MODEL, HYBRID, LAG_MODEL, MODELS, NEURAL, RF_HYBRID
from .issued import periods

ACTUAL = 'Thực tế chốt'
COLORS = {ACTUAL: '#172f46', HYBRID: '#007c72', RF_HYBRID: '#ae500c',
          NEURAL: '#7445a5', LAG_MODEL: '#296ab4', EST_MODEL: '#ba3863'}
MARKERS = {HYBRID: 'diamond', RF_HYBRID: 'square', NEURAL: 'triangle-up',
           LAG_MODEL: 'cross', EST_MODEL: 'star'}


def format_chart(fig, unit):
    fig.update_layout(height=410, template='plotly_white', hovermode='closest',
                      margin=dict(l=12, r=16, t=12, b=10),
                      legend=dict(orientation='h', y=-.24, x=0),
                      xaxis=dict(title='Tháng', type='date', tickformat='%m/%Y'),
                      yaxis=dict(title=unit, gridcolor='#e3e9ee', separatethousands=True))
    return fig


def add_closed(fig, dates, values):
    fig.add_scatter(x=dates, y=values / 1e6, name=ACTUAL, mode='lines+markers',
                    line=dict(color=COLORS[ACTUAL], width=3), marker=dict(size=5),
                    hovertemplate='%{x|%m/%Y} · %{y:,.3f} triệu kWh<extra>%{fullData.name}</extra>')


def issue_figure(closed, target, forecast, estimate):
    fig = go.Figure()
    history = closed.sort_values(['Năm', 'Tháng']).tail(12)
    add_closed(fig, periods(history).to_timestamp(), history[ENERGY])
    if pd.notna(estimate):
        fig.add_scatter(x=[(target - 1).start_time], y=[estimate / 1e6], mode='markers',
                        name='Ước tháng phát hành', marker=dict(symbol='circle-open', size=12, color='#5e6870'))
    for name in MODELS:
        if pd.notna(forecast.get(name)):
            fig.add_scatter(x=[target.start_time], y=[forecast[name] / 1e6], name=name,
                            mode='markers', marker=dict(symbol=MARKERS[name], size=11, color=COLORS[name]))
    return format_chart(fig, 'Điện thương phẩm (triệu kWh)')


def validation_figure(detail, models, *, errors=False):
    dates = periods(detail).to_timestamp()
    fig = go.Figure()
    if not errors:
        add_closed(fig, dates, detail[ACTUAL])
    for name in models:
        if name not in detail or not detail[name].notna().any():
            continue
        if errors:
            delta = (detail[name] - detail[ACTUAL]) / 1e6
            fig.add_bar(x=dates, y=delta, name=name, marker_color=COLORS[name],
                        hovertemplate='%{x|%m/%Y} · %{y:+,.3f} triệu kWh<extra>%{fullData.name}</extra>')
        else:
            fig.add_scatter(x=dates, y=detail[name] / 1e6, name=name, mode='lines+markers',
                            connectgaps=False, line=dict(color=COLORS[name], dash='dash'),
                            marker=dict(symbol=MARKERS[name], size=6),
                            hovertemplate='%{x|%m/%Y} · %{y:,.3f} triệu kWh<extra>%{fullData.name}</extra>')
    if errors:
        fig.add_hline(y=0, line_color=COLORS[ACTUAL], line_width=1)
    return format_chart(fig, 'Dự báo trừ thực tế (triệu kWh)' if errors else 'Điện thương phẩm (triệu kWh)')
