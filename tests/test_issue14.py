import unittest
from io import BytesIO

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from forecast.config import DEFAULT_K, ENERGY, ESTIMATE, ISSUE, EST_MODEL, HYBRID, RF_HYBRID, NEURAL, LAG_MODEL, MODELS, PLAN_DAYS, SNAP_COLS
from forecast.data import tao_dac_trung
from forecast.evaluation import backtest, metrics
from forecast.issued import forecast_one, issue_for, prepare_history, read_snapshots
from reporting import excel_bytes


def dataset():
    idx = pd.period_range('2023-01', periods=48, freq='M')
    x = np.arange(len(idx))
    history = pd.DataFrame({'Năm': idx.year, 'Tháng': idx.month, ENERGY: 50_000 + x * 740 + x % 5 * 300,
                            'Nhiệt độ TB': 25 + x % 5, 'Độ ẩm': 70 + x % 10})
    snapshots = pd.DataFrame({ISSUE: [issue_for(p) for p in idx],
                              ESTIMATE: 52_000 + x * 720, 'Nhiệt độ dự báo': 28.0})
    return history, snapshots


class IssuedTests(unittest.TestCase):
    def setUp(self):
        self.history, self.raw = dataset()
        self.target = pd.Period('2026-12', freq='M')
        self.calendar = tao_dac_trung(self.history.iloc[[-1]][['Năm', 'Tháng']], {}, k_dict=DEFAULT_K)

    def predict(self, history, raw):
        snapshots = read_snapshots(raw)
        return forecast_one(prepare_history(history, None), self.target, snapshots, self.calendar)

    def test_cutoff_excludes_current_month_and_all_future_actuals_and_snapshots(self):
        original = self.predict(self.history, self.raw)
        self.assertEqual(original[ISSUE], '2026-11-14')
        self.assertEqual(original['Tháng chốt cuối'], '2026-10')
        self.assertEqual(original[ESTIMATE], self.raw.iloc[-1][ESTIMATE])
        contaminated = self.history.copy()
        contaminated.loc[46:, [ENERGY, 'Nhiệt độ TB', 'Độ ẩm', 'Số ngày cắt điện']] = [99_000_000, 50, 99, 14]
        contaminated['Số ngày cắt điện'] = contaminated['Số ngày cắt điện'].fillna(0)
        future = pd.concat([self.raw, pd.DataFrame([{ISSUE: pd.Timestamp('2026-12-14'), ESTIMATE: 1}])])
        changed = self.predict(contaminated, future)
        for model in MODELS:
            self.assertAlmostEqual(original[model], changed[model])
        self.assertEqual(set(MODELS), {HYBRID, RF_HYBRID, NEURAL, LAG_MODEL, EST_MODEL})
        for removed in ('Cùng kỳ năm trước', 'Xu hướng', 'XGBoost trên tổng kWh',
                        'XGBoost trên kWh/ngày tương đương', 'XGBoost chưa tách xu hướng',
                        'Số ước × tỷ lệ chuyển tháng cùng kỳ'):
            self.assertNotIn(removed, original)

    def test_missing_estimate_keeps_only_eligible_branches(self):
        raw = self.raw.copy()
        raw.loc[raw.index[-1], ESTIMATE] = np.nan
        partial = self.predict(self.history, raw)
        self.assertTrue(np.isnan(partial[EST_MODEL]))
        self.assertTrue(np.isfinite(partial[HYBRID]))
        self.assertTrue(np.isnan(self.predict(self.history, self.raw.iloc[[-1]])[EST_MODEL]))

    def test_frozen_days_scale_all_calendar_models(self):
        old = self.predict(self.history, self.raw)
        new = self.raw.copy()
        new.loc[new.index[-1], PLAN_DAYS] = 20.
        changed = self.predict(self.history, new)
        self.assertAlmostEqual(changed[HYBRID] / old[HYBRID], 20. / old['Ngày tương đương'])
        self.assertEqual(changed['Nguồn ngày tương đương'], 'Bản lưu ngày 14')

    def test_malformed_vintages_and_gaps(self):
        with self.assertRaises(ValueError):
            read_snapshots(pd.concat([self.raw, self.raw]))
        with self.assertRaises(ValueError):
            read_snapshots(pd.DataFrame({ISSUE: ['15/11/2026'], ESTIMATE: [345]}))
        with self.assertRaisesRegex(ValueError, 'thiếu số thương phẩm chốt tháng 2026-10'):
            self.predict(self.history.iloc[:-3], self.raw)
        with self.assertRaisesRegex(ValueError, '2023-12'):
            prepare_history(self.history.drop(11), None)
        self.assertEqual(issue_for(pd.Period('2027-01', freq='M')), pd.Timestamp('2026-12-14'))

    def test_file_weather_scenario_and_archive_precedence(self):
        train = prepare_history(self.history, None)
        archive = read_snapshots()
        input_row = self.calendar.assign(**{'Nhiệt độ TB': 31.5, 'Độ ẩm': 92.0})
        before = forecast_one(train, self.target, archive, input_row)
        after = forecast_one(train, self.target, archive, input_row, use_file_weather=True)
        dated = read_snapshots(pd.DataFrame([{ISSUE: issue_for(self.target),
                                               'Nhiệt độ dự báo': 31.5, 'Độ ẩm dự báo': 92.0}]))
        recorded = forecast_one(train, self.target, dated, self.calendar)
        self.assertIn('cùng tháng lịch sử', before['Nguồn thời tiết'])
        self.assertIn('từ file dự báo', after['Nguồn thời tiết'])
        self.assertAlmostEqual(after[HYBRID], recorded[HYBRID])
        changed = input_row.assign(**{'Nhiệt độ TB': 15.0})
        self.assertEqual(forecast_one(train, self.target, dated, changed, use_file_weather=True)[HYBRID],
                         recorded[HYBRID])

    def test_closed_months_and_vietnam_culture_day(self):
        from forecast.config import culture_day_rows
        from forecast.calendar_utils import build_month_calendar
        from forecast.issued import closed_history
        history = self.history.copy()
        history['Trạng thái'] = 'chốt'
        history.loc[history.index[-2], 'Trạng thái'] = 'ước'
        eligible = closed_history(history, self.target - 2)
        self.assertEqual(len(eligible), 46)
        self.assertNotIn(history.index[-2], closed_history(history, self.target).index)
        holidays = pd.DataFrame(culture_day_rows([2025, 2026, 2027, 2026]))
        self.assertEqual(holidays['Ngày'].tolist(), ['24/11/2026', '24/11/2027'])
        for year, category in [(2025, 'T2'), (2026, 'Le'), (2027, 'Le')]:
            cal = build_month_calendar(year, 11, {}, holidays, k_dict=DEFAULT_K)
            self.assertEqual(cal.loc[cal['Ngày'].dt.day.eq(24), 'Category'].item(), category)
            self.assertEqual(cal['Category'].eq('Le').sum(), int(year >= 2026))

        fallback = build_month_calendar(2026, 11, {(2026, 11): (0, 1)}, None, k_dict=DEFAULT_K)
        self.assertEqual(fallback.loc[fallback['Category'].eq('Le'), 'Ngày'].dt.day.tolist(), [24])

    def test_estimate_accuracy_only_uses_closed_matching_issue_months(self):
        from forecast.evaluation import estimate_pairs
        archived = read_snapshots(self.raw)
        observed = estimate_pairs(self.history, archived, self.target)
        self.assertEqual(observed['Tháng phát hành'].iloc[-1], '2026-10')
        self.assertEqual(len(observed), 46)
        october = self.history.iloc[-3][ENERGY]
        self.assertEqual(observed['Chốt tháng n (kWh)'].iloc[-1], october)
        current_only = archived.loc[[issue_for(self.target)]]
        self.assertTrue(estimate_pairs(self.history, current_only, self.target).empty)

    def test_plots_keep_estimates_and_unknown_targets_separate_from_actuals(self):
        from forecast.charts import ACTUAL, ACTUAL_LABEL, issue_figure, validation_figure
        from forecast.issued import closed_history
        row = self.predict(self.history, self.raw)
        chart = issue_figure(closed_history(self.history, self.target - 2), self.target, row, row[ESTIMATE])
        actual = next(t for t in chart.data if t.name == ACTUAL_LABEL)
        self.assertEqual(pd.Timestamp(actual.x[-1]).month, 10)
        self.assertEqual(pd.Timestamp(chart.data[1].x[0]).month, 11)
        self.assertEqual(pd.Timestamp(chart.data[2].x[0]).month, 12)
        sample = pd.DataFrame({'Năm': [2026, 2026], 'Tháng': [9, 10], ACTUAL: [20e6, 30e6],
                               HYBRID: [15e6, 40e6], EST_MODEL: [np.nan, np.nan]})
        errors = validation_figure(sample, [HYBRID, EST_MODEL, NEURAL], errors=True)
        self.assertEqual(len(errors.data), 1)
        np.testing.assert_allclose(errors.data[0].y, [-5, 10])

    def test_replayed_lines_cross_issue_month_without_using_its_settlement(self):
        from forecast.charts import ACTUAL, ACTUAL_LABEL, daily_energy_figure, issue_figure
        from forecast.evaluation import replay_months
        from forecast.issued import closed_history
        archive = read_snapshots()
        until_oct = closed_history(self.history, self.target - 2)
        until_nov = closed_history(self.history, self.target - 1)
        prior = replay_months(until_oct, archive, None, 3, end=self.target - 1)
        updated = replay_months(until_nov, archive, None, 3, end=self.target - 1)
        self.assertTrue(pd.isna(prior.iloc[-1][ACTUAL]))
        self.assertEqual(updated.iloc[-1][ACTUAL], until_nov.iloc[-1][ENERGY])
        pd.testing.assert_frame_equal(prior[MODELS], updated[MODELS])
        row = self.predict(until_nov, self.raw)
        chart = issue_figure(until_nov, self.target, row, row[ESTIMATE], updated, estimate_archived=True)
        traces = {t.name: t for t in chart.data}
        self.assertEqual(traces[ACTUAL_LABEL].x[-1], '2026-11-01')
        for name in (HYBRID, RF_HYBRID, NEURAL, LAG_MODEL):
            self.assertEqual(traces[name].mode, 'lines+markers')
            self.assertEqual(list(traces[name].x[-2:]), ['2026-11-01', '2026-12-01'])
            self.assertAlmostEqual(traces[name].y[-1], row[name] / 1e6)
        heat = daily_energy_figure(until_nov).data[0]
        self.assertAlmostEqual(heat.z[-1][10], until_nov.iloc[-1][ENERGY] / 30e6)
        self.assertIsNone(heat.z[-1][11])
        leap_feb = until_nov[(until_nov['Năm'] == 2024) & (until_nov['Tháng'] == 2)]
        self.assertAlmostEqual(heat.z[1][1], leap_feb[ENERGY].item() / 29e6)

    def test_test_window_embargo_and_paired_coverage(self):
        raw = self.raw.copy()
        raw.loc[raw.index[-1], ESTIMATE] = np.nan
        scores, detail = backtest(self.history, read_snapshots(raw), None, 7, 3)
        self.assertEqual(detail['Giai đoạn'].tolist(), ['Phát triển']*3 + ['Tháng đệm'] + ['Kiểm tra cuối']*3)
        test = scores[scores['Giai đoạn'].eq('Kiểm tra cuối')]
        full = test[test['Tập so sánh'].eq('Đủ các kỳ')]
        paired = test[test['Tập so sánh'].eq('Có dự báo dùng số ước')]
        self.assertNotIn(EST_MODEL, full['Mô hình'].tolist())
        self.assertEqual(set(paired['Mô hình']), set(MODELS))
        self.assertEqual(set(paired['Số kỳ']), {2})
        self.assertEqual(set(full['Số kỳ']), {3})
        self.assertEqual(metrics([0, 2], [0, 3])['Số kỳ MAPE'], 1)
        self.assertTrue(np.isnan(metrics([0, 0], [0, 0])['R²']))


class InterfaceTests(unittest.TestCase):
    def test_upload_forecast_backtest_export_and_snapshot_roundtrip(self):
        from streamlit.testing.v1 import AppTest
        script = """
from io import BytesIO
import runpy
import streamlit as st
from forecast.config import ISSUE, ESTIMATE, SNAP_COLS, ENERGY
from reporting import excel_bytes
import pandas as pd

idx = pd.period_range('2023-01', periods=28, freq='M')
hist = pd.DataFrame({'Năm':idx.year, 'Tháng':idx.month, ENERGY:range(50000,50028)})
target = pd.DataFrame({'Năm':[2025], 'Tháng':[6]})
snap = pd.DataFrame({ISSUE: [dt.start_time + pd.Timedelta(days=13) for dt in idx], ESTIMATE:range(51000,51028)})
bundle = excel_bytes({'Lich_su':hist, 'Du_bao':target, 'Ban_luu_14':snap})
def uploader(label, **kw):
    if kw.get('key') == 'snapshot_input' or label.startswith(('📚', '🔮')):
        return BytesIO(bundle)
    return [] if kw.get('accept_multiple_files') else None
st.file_uploader = uploader
old = st.download_button
def download(label, **kw):
    if label == 'Tải báo cáo Excel':
        st.session_state['test_export'] = kw['data']
    return old(label, **kw)
st.download_button = download
runpy.run_path('chay_web.py', run_name='__main__')
"""
        app = AppTest.from_string(script).run(timeout=60)
        self.assertFalse(list(app.exception))
        next(r for r in app.radio if r.label.startswith('Trạng thái sản lượng')).set_value('chốt').run(timeout=60)
        next(b for b in app.button if b.label == 'Chạy dự báo').click().run(timeout=60)
        self.assertFalse(list(app.exception))
        self.assertIn('res_output', app.session_state)
        self.assertEqual(len(app.get('plotly_chart')), 4)
        next(n for n in app.number_input if n.label == 'Tổng số tháng đánh giá cuối chuỗi').set_value(4).run(timeout=60)
        next(b for b in app.button if b.label == 'Chạy kiểm định').click().run(timeout=60)
        self.assertFalse(list(app.exception))
        self.assertIn('evaluation', app.session_state)
        # Preserve the current input signatures but simulate a session holding pre-rename tables.
        scores, detail = app.session_state['evaluation']
        old_names = {HYBRID: 'XGBoost', NEURAL: 'Neural Network', RF_HYBRID: 'Random Forest'}
        app.session_state['evaluation'] = scores, detail.rename(columns=old_names)
        app.session_state['res_output'] = app.session_state['res_output'].rename(columns=old_names)
        app.run(timeout=60)
        self.assertFalse(list(app.exception), [e.message for e in app.exception])
        self.assertFalse(list(app.error), [e.value for e in app.error])
        self.assertTrue(set(MODELS).issubset(app.session_state['res_output'].columns))
        pd.testing.assert_frame_equal(detail, app.session_state['evaluation'][1])
        self.assertEqual(len(app.get('plotly_chart')), 5)
        archive = app.session_state['test_export']
        from forecast.period_report import archived_report_rows
        from openpyxl.utils.cell import range_boundaries
        book = load_workbook(BytesIO(archive))
        self.assertEqual(book.sheetnames, ['Báo cáo', 'Số liệu'])
        self.assertEqual(len(book['Báo cáo']._charts), 2)
        data = book['Số liệu']
        self.assertTrue({'Du_bao_mo_hinh', 'Ban_luu_14', 'Danh_gia', 'Kiem_tra_cuoi_Orange',
                         'Doi_chieu_bieu_do', 'Duong_du_bao'}.issubset(data.tables))
        c1, r1, c2, r2 = range_boundaries(data.tables['Kiem_tra_cuoi_Orange'].ref)
        self.assertTrue(set(MODELS).issubset(data.cell(r1, c).value for c in range(c1, c2+1)))
        self.assertEqual(r2-r1, int((detail['Giai đoạn'] == 'Kiểm tra cuối').sum()))
        with pd.ExcelFile(BytesIO(archive)) as upload:
            restored = archived_report_rows(upload)
        self.assertEqual(len(restored), 28)
        self.assertEqual(restored[ESTIMATE].iloc[-1], 51027)
        self.assertTrue(restored[PLAN_DAYS].isna().all())
