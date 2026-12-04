"""Portable, explicit downloads; no automatic server-side persistence of user data."""
from __future__ import annotations

import io

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

from forecast.config import ENERGY, SNAP_COLS


def excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for title, frame in sheets.items():
            safe = frame.copy()
            for col in safe.select_dtypes(include=["object", "string"]).columns:
                safe[col] = safe[col].map(lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v)
            safe.to_excel(writer, sheet_name=title[:31], index=False)
            ws = writer.sheets[title[:31]]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.fill = PatternFill("solid", fgColor="123D64")
                cell.font = Font(name="Calibri", color="FFFFFF", bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.row_dimensions[1].height = 34
            for cells in ws.columns:
                values = list(cells)
                ws.column_dimensions[values[0].column_letter].width = min(48, max(16, len(str(values[0].value)) + 3))
                for cell in values[1:]:
                    cell.font = Font(name="Calibri", size=11)
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = "#,##0.00;[Red]-#,##0.00"
    return buffer.getvalue()


def input_template() -> bytes:
    """Một tệp có thể nạp ở cả ba ô của ứng dụng."""
    return excel_bytes({
        'Lich_su': pd.DataFrame(columns=['Năm', 'Tháng', ENERGY]),
        'Du_bao': pd.DataFrame(columns=['Năm', 'Tháng']),
        'Ban_luu_14': pd.DataFrame(columns=SNAP_COLS),
        'Huong_dan': pd.DataFrame({'Sheet': ['Lich_su', 'Du_bao', 'Ban_luu_14', 'Ban_luu_14', 'Đơn vị'],
            'Nội dung': [
                'Một dòng mỗi tháng đã chốt. Có thể thêm Nhiệt độ TB và Độ ẩm. Nếu có cả số ước, thêm Trạng thái ghi Chốt hoặc Ước cho từng dòng.',
                'Mỗi dòng là tháng đích của một lần phát hành. Ví dụ tháng 12/2026 cần số chốt đến hết tháng 10/2026.',
                'Ngày phát hành 14/11/2026 đi với ước cả tháng 11 tại thời điểm phát hành. Các cột thời tiết và ngày tương đương là kế hoạch cho tháng 12.',
                'Chỉ dùng số đã lưu tại kỳ phát hành. Để trống trường chưa có. Có thể nạp từ sheet Ban_luu_14 của báo cáo đã xuất.',
                'Thương phẩm và số ước dùng kWh, nhiệt độ dùng °C, độ ẩm dùng %.'
            ]})
    })
