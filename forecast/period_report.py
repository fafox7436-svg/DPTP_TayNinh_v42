"""Báo cáo kỳ phát hành và dữ liệu nguồn của các biểu đồ trong cùng một tệp."""
from io import BytesIO

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.chart.data_source import AxDataSource, NumData, NumVal, StrData, StrRef, StrVal
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

from .config import MODELS, SNAP_COLS
from .issued import issue_for, periods, read_snapshots
from .monthly_charts import ACTUAL, ACTUAL_LABEL, COLORS

NAVY, TEAL, LIGHT = '163852', '006F68', 'E5F1F2'
WHOLE = '#,##0;[Red](#,##0);0'
DECIMAL = '#,##0.000;[Red](#,##0.000);0.000'
ARCHIVE_SECTION = 'Bản lưu theo ngày phát hành'


def archived_report_rows(book):
    """Đọc đúng khối lưu ngày 14, bỏ qua những bảng phân tích trong cùng trang."""
    raw = pd.read_excel(book, sheet_name='Số liệu', header=None)
    matches = raw.index[raw.iloc[:, 0].eq(ARCHIVE_SECTION)]
    if len(matches) != 1:
        raise ValueError('Thiếu bảng bản lưu ngày phát hành trong báo cáo.')
    header = matches[0] + 1
    if raw.iloc[header, :len(SNAP_COLS)].tolist() != SNAP_COLS:
        raise ValueError('Tiêu đề bảng bản lưu ngày phát hành không hợp lệ.')
    rows = raw.iloc[header+1:, :len(SNAP_COLS)]
    blank = rows.index[rows.isna().all(axis=1)]
    if len(blank):
        rows = rows.loc[rows.index < blank[0]]
    return read_snapshots(rows.set_axis(SNAP_COLS, axis=1))


def _band(ws, row, title, last_col=13, color=NAVY, size=11):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=last_col)
    cell = ws.cell(row, 1, title)
    cell.fill = PatternFill('solid', fgColor=color)
    cell.font = Font(name='Calibri', size=size, color='FFFFFF', bold=True)
    cell.alignment = Alignment(vertical='center', indent=1)
    ws.row_dimensions[row].height = 27


def _cell(ws, row, column, value):
    cell = ws.cell(row, column)
    if pd.notna(value):
        if hasattr(value, 'item') and not isinstance(value, str):
            value = value.item()
        cell.value = value
        if isinstance(value, str):
            cell.data_type = 's'  # Giữ nguyên nội dung văn bản, kể cả khi bắt đầu bằng dấu bằng.
        elif isinstance(value, (float, int)):
            cell.number_format = WHOLE if isinstance(value, int) else DECIMAL
    return cell


def _data_table(ws, row, title, frame, name):
    width = len(frame.columns)
    _band(ws, row, title, max(2, width))
    header = row + 1
    for col, label in enumerate(frame.columns, 1):
        cell = ws.cell(header, col, str(label))
        cell.font = Font(color='FFFFFF', bold=True)
        cell.fill = PatternFill('solid', fgColor=TEAL)
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    ws.row_dimensions[header].height = 34
    for ix, values in enumerate(frame.itertuples(index=False, name=None), header + 1):
        for col, value in enumerate(values, 1):
            cell = _cell(ws, ix, col, value)
            if frame.columns[col-1] in ('Năm', 'Tháng'):
                cell.number_format = '0'
            if frame.columns[col-1] in MODELS or '(kWh)' in str(frame.columns[col-1]):
                cell.number_format = WHOLE
    if len(frame):
        table = Table(displayName=name, ref=f'A{header}:{get_column_letter(width)}{header + len(frame)}')
        table.tableStyleInfo = TableStyleInfo(name='TableStyleMedium2', showRowStripes=True)
        ws.add_table(table)
    return header


def _plot_table(figure):
    lines = {trace.name: pd.Series(trace.y, index=pd.to_datetime(trace.x), dtype=float)
             for trace in figure.data}
    values = pd.DataFrame(lines).sort_index()
    values.index = values.index.strftime('%m/%Y')
    return values.rename_axis('Tháng').reset_index()


def _chart(ws, header, frame, title, *, bars=False):
    chart = BarChart() if bars else LineChart()
    chart.title = title
    chart.y_axis.title = 'Triệu kWh'
    chart.y_axis.numFmt = '#,##0'
    chart.width, chart.height = 24.4, 9.2
    chart.legend.position = 'b'
    chart.display_blanks = 'gap'
    if bars:
        chart.type, chart.grouping, chart.overlap = 'col', 'clustered', 0
    cats = Reference(ws, min_col=1, min_row=header+1, max_row=header+len(frame))
    labels = [StrVal(idx=i, v=v) for i, v in enumerate(frame.iloc[:, 0])]
    for col, name in enumerate(frame.columns[1:], 2):
        ref = Reference(ws, min_col=col, min_row=header, max_row=header+len(frame))
        chart.add_data(ref, titles_from_data=True)
        series = chart.series[-1]
        series.cat = AxDataSource(strRef=StrRef(f=str(cats), strCache=StrData(ptCount=len(frame), pt=labels)))
        points = [NumVal(idx=i, v=float(v)) for i, v in enumerate(frame[name]) if pd.notna(v)]
        series.val.numRef.numCache = NumData(ptCount=len(frame), pt=points)
        color = COLORS.get(ACTUAL if name == ACTUAL_LABEL else name, '#666666').lstrip('#')
        if bars:
            series.graphicalProperties.solidFill = color
            series.graphicalProperties.line.solidFill = color
        else:
            series.graphicalProperties.line.solidFill = color
            series.marker.symbol = 'circle'
            series.marker.size = 4
            series.marker.graphicalProperties.solidFill = color
            series.marker.graphicalProperties.line.solidFill = color
            if name.startswith('Ước'):
                series.graphicalProperties.line.noFill = True
    return chart


def _line(ws, row, text):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=13)
    cell = ws.cell(row, 1, text)
    cell.font = Font(name='Calibri', size=11, color=NAVY)
    cell.alignment = Alignment(wrap_text=True, vertical='center', indent=1)
    ws.row_dimensions[row].height = 30


def _summary_row(ws, row, label, value, *, header=False):
    for start, end, data in [(1, 8, label), (9, 13, value)]:
        ws.merge_cells(start_row=row, start_column=start, end_row=row, end_column=end)
        cell = _cell(ws, row, start, data)
        cell.font = Font(size=11, bold=header or start==9, color='FFFFFF' if header else NAVY)
        cell.fill = PatternFill('solid', fgColor=TEAL if header else (LIGHT if row % 2 else 'F6F9FA'))
        cell.alignment = Alignment(vertical='center', horizontal='left' if start==1 else 'right', indent=1)
        if start==9 and not header and cell.value is not None:
            cell.number_format = WHOLE
    ws.row_dimensions[row].height = 22


def period_report(target, results, audit, series_fig, error_fig, daily_fig, archive, sections):
    book = Workbook()
    ws = book.active
    ws.title = 'Báo cáo'
    data = book.create_sheet('Số liệu')
    for sheet in (ws, data):
        sheet.sheet_view.showGridLines = False
    for col in range(1, 14):
        ws.column_dimensions[get_column_letter(col)].width = 10.6
    data.sheet_properties.pageSetUpPr.fitToPage = True
    data.freeze_panes = 'B3'
    data.sheet_view.zoomScale = 85
    _band(data, 1, 'SỐ LIỆU DỰ BÁO VÀ ĐỐI CHIẾU')
    issue_row = results.loc[periods(results) == target].iloc[0]
    info = audit.loc[audit['Tháng đích'].eq(str(target))].iloc[0]
    _band(ws, 1, f'ĐIỆN THƯƠNG PHẨM TÂY NINH   |   {target.strftime("%m/%Y")}', size=17)
    ws.row_dimensions[1].height = 39
    _line(ws, 2, f'Kỳ phát hành {issue_for(target):%d/%m/%Y}   •   Huấn luyện đến {issue_row["Tháng chốt cuối"]}   •   {int(issue_row["Số tháng học"])} tháng đã chốt')
    _summary_row(ws, 4, 'Mô hình dự báo', 'Điện thương phẩm (kWh)', header=True)
    row = 5
    for name in MODELS:
        if pd.notna(issue_row.get(name)):
            _summary_row(ws, row, name, float(issue_row[name]))
            row += 1
    _band(ws, row+1, 'ĐỐI CHIẾU SẢN LƯỢNG ƯỚC VÀ SỐ CHỐT')
    _line(ws, row+2, f'Tháng thực hiện {(target-1).strftime("%m/%Y")}   •   Nguồn số ước: {info["Nguồn số ước"]}')
    for offset, field in enumerate(['Ước cả tháng (kWh)', 'Thực hiện sau phát hành (kWh)', 'Sai lệch ước ngày 14 trừ thực hiện (kWh)'], 3):
        value = info[field]
        _summary_row(ws, row+offset, field, value if pd.notna(value) else 'Chưa có dữ liệu')
    count = int(info['Số cặp ước – chốt trước kỳ này'])
    wape = info['WAPE của số ước (%)']
    message = f'Tại ngày phát hành có {count} tháng trước đó ghép được bản ước ngày 14 với số chốt.'
    relative = info['Sai lệch so với số chốt (%)']
    if pd.notna(relative):
        message = f'Chênh lệch của tháng thực hiện là {relative:+.2f}% so với số chốt. ' + message
    if pd.notna(wape):
        message += f' WAPE của số ước là {wape:.2f}%.'
    _line(ws, row+6, message)
    row += 8
    data_row = 3
    frames = [('Kết quả các kỳ dự báo (kWh)', results, 'Du_bao_mo_hinh'),
              ('Đối chiếu số ước (kWh)', audit, 'Do_tin_cay_so_uoc'),
              (ARCHIVE_SECTION, archive.reset_index().reindex(columns=SNAP_COLS), 'Ban_luu_14')]
    for title, frame, name in frames:
        data_row = _data_table(data, data_row, title, frame, name) + len(frame) + 3
    for figure, title, table, bars in [
            (series_fig, 'Sản lượng thực hiện và dự báo theo mô hình', 'Duong_du_bao', False),
            (error_fig, 'Sai lệch dự báo theo tháng', 'Sai_lech_bieu_do', True)]:
        if figure is None or not figure.data:
            continue
        frame = _plot_table(figure)
        header = _data_table(data, data_row, title + ' (triệu kWh)', frame, table)
        data_row = header + len(frame) + 3
        ws.add_chart(_chart(data, header, frame, title, bars=bars), f'A{row}')
        row += 20
    _band(ws, row, 'ĐIỆN THƯƠNG PHẨM BÌNH QUÂN NGÀY   |   TRIỆU kWh/NGÀY')
    heat = daily_fig.data[0]
    for col, label in enumerate(['Năm', *heat.x], 1):
        ws.cell(row+1, col, label).font = Font(bold=True, color=NAVY)
    for ix, (year, values) in enumerate(zip(heat.y, heat.z), row+2):
        ws.cell(ix, 1, int(year)).font = Font(bold=True, color=NAVY)
        for col, v in enumerate(values, 2):
            cell = _cell(ws, ix, col, v)
            cell.number_format = '0.00'
    last = row + 1 + len(heat.y)
    ws.conditional_formatting.add(f'B{row+2}:M{last}', ColorScaleRule(
        start_type='min', start_color='ECF5F2', end_type='max', end_color='49A798'))
    _line(ws, last+1, 'Mỗi ô bằng sản lượng tháng đã chốt chia cho số ngày dương lịch. Ô trống là tháng chưa có số liệu.')
    for title, frame, name in sections:
        if frame is not None and not frame.empty:
            data_row = _data_table(data, data_row, title, frame, name) + len(frame) + 3
    for col in range(1, data.max_column+1):
        data.column_dimensions[get_column_letter(col)].width = 24 if col > 1 else 32
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = 'portrait'
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.print_area = f'A1:M{last+1}'
    out = BytesIO()
    book.save(out)
    return out.getvalue()
