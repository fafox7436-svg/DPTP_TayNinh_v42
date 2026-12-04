# Kiểm tra bản dự báo ngày 14

Chạy bộ unittest bằng Python 3.12, XGBoost 3.4.1, pandas 2.2.3, scikit-learn 1.8.0 và Streamlit 1.65.0.

Các ca thử sử dụng dữ liệu tổng hợp để kiểm tra:

- Thay đổi điện thương phẩm, thời tiết, cắt điện của tháng đang phát hành và tháng đích, hoặc thêm một bản lưu ở kỳ sau, giữ nguyên các dự báo tại mốc đang xét.
- Tách số chốt và số ước, gán đúng tháng của số ước, loại ngày phát hành sai, khóa trùng, tháng thiếu và tính đúng kỳ qua giao năm.
- Thiếu bản ước lịch sử hoặc bản ước hiện tại sẽ để trống nhánh cần thông tin đó. Ngày tương đương đã lưu được dùng lại ở mốc tương ứng.
- Các mô hình được so trên cùng tháng của mỗi tập. Một tháng đệm đứng giữa giai đoạn phát triển và tập kiểm tra. Số kỳ MAPE loại các mẫu số bằng 0.
- Luồng Streamlit thực đi từ nạp workbook qua `chay_web.py` đến dự báo, kiểm định, xuất Excel và đọc lại sheet lưu ngày 14.
- Các kiểm tra kế thừa bao gồm dữ liệu nhận/giao nhiều tháng, trùng tệp, thay đổi điểm đo, ước lượng hệ số và tác động khi áp dụng k riêng theo tháng.

Mục đích của các phép thử là kiểm tra hành vi phần mềm. Để báo cáo sai số vận hành Tây Ninh, cần sản lượng chốt và bản lưu tại từng kỳ phát hành tương ứng.
