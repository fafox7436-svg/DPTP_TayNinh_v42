# Dự báo điện thương phẩm Tây Ninh tại ngày 14

Chương trình của Lê Minh Trí dự báo tháng n+1 vào ngày 14 tháng n. Ví dụ, tại 14/11/2026, số chốt gần nhất là tháng 10, số ước cả tháng 11 là bản lưu ngày 14 và kết quả cần đối chiếu sau này là điện thương phẩm chốt của tháng 12. Dữ liệu điện năng dùng kWh.

## Chạy ứng dụng

Dùng Python 3.12 tại thư mục chứa mã nguồn.

```bash
python -m pip install -r requirements.txt
python -m streamlit run chay_web.py
```

Có thể dùng `app.py` làm điểm khởi động. Trên giao diện, tải mẫu, điền các sheet, rồi nạp cùng tệp vào các ô tương ứng. Nếu dùng các tệp Excel tách rời, chọn đúng sheet lịch sử và dự báo. **Dữ liệu & lịch** quản lý lịch đơn vị. **Tính hệ số k** phân tích Excel điện nhận/giao và áp dụng cho tháng đã chọn. **Dự báo** và **Đánh giá mô hình** có thể chạy riêng. Báo cáo cho phép lưu lại đầu vào đã biết tại ngày phát hành.

| Sheet | Dữ liệu dùng |
|---|---|
| Lich_su | Năm, Tháng, Tổng thương phẩm đã chốt, một dòng mỗi tháng liên tục. Có thể thêm Nhiệt độ TB (°C), Độ ẩm (%), số ngày cắt điện hoặc ngày cắt điện cụ thể. Nếu trộn số chốt và số ước trong cùng bảng, thêm cột Trạng thái ghi Chốt/Ước. Khi thiếu cột này, ứng dụng hiểu các dòng là số chốt. |
| Du_bao | Năm, Tháng của kỳ đích. Có thể kèm thông tin cắt điện theo kế hoạch đã biết ngày 14. Mỗi dòng được tính với một ngày phát hành riêng. Kỳ thiếu tháng chốt n−1 được ghi rõ lý do. |
| Ban_luu_14 | Một dòng cho mỗi Ngày phát hành, định dạng ngày Excel, YYYY-MM-DD hoặc dd/mm/yyyy. Ước thương phẩm tháng phát hành là số ước cả tháng n đúng ngày 14. Nhiệt độ dự báo, Độ ẩm dự báo và Ngày tương đương kế hoạch thuộc tháng n+1. Các giá trị chưa có để trống. |

Nếu chưa lưu thời tiết cho một kỳ, chương trình lấy trung bình đúng tháng dương lịch trong các năm đã chốt. Nếu lịch sử không có cột thời tiết, mô hình dùng các biến lịch và các đặc trưng còn lại. Thời tiết thực đo của tháng đích trong lịch sử chỉ có thể phục vụ huấn luyện ở những kỳ sau khi tháng đó đã chốt.

Khi tính k, kỳ phát hành 14/11 chỉ dùng điện ngày đến hết 13/11. Kiểm tra phạm vi công tơ, số mẫu và các thay đổi ranh giới trước khi áp dụng. Để tái hiện phương án đã phát hành, lưu sheet Ban_luu_14 trong file kết quả. Trường Ngày tương đương kế hoạch chốt tác động gộp của lịch, k và cắt điện. Lịch hiện tại có thể đã được sửa ở kỳ sau. Cần lưu thêm lịch chi tiết và tệp nguồn nếu muốn truy nguyên từng hệ số.

## Đánh giá mô hình hybrid

Mô hình gốc chia sản lượng Y cho số ngày tương đương D rồi lấy z = log(1 + Y/D). Hồi quy tuyến tính theo tháng ước lượng xu hướng của z; XGBoost học phần dư. Dự báo kWh bằng D của tháng đích nhân với [exp(xu hướng + phần dư) − 1].

Ứng dụng so bốn cách dùng XGBoost trên cùng các mốc, cùng biến lịch–thời tiết và cùng cấu hình cây. Bốn đích huấn luyện lần lượt là tổng kWh, kWh/ngày tương đương, log của suất tiêu thụ và phần dư sau tách xu hướng. Nhánh bổ sung độ trễ dùng suất theo ngày lịch của tháng t−2, t−12 và trung bình ba tháng kết thúc ở t−2 (t là tháng đích). Nhánh kế tiếp bổ sung mức thay đổi giữa suất/ngày ước của t−1 và suất/ngày chốt của t−2 trong miền log1p. Có thể so thêm NN, Random Forest học phần dư, xu hướng tuyến tính và sản lượng cùng kỳ năm trước.

Nếu chỉ có một bản ước, vẫn có thể tính đối chứng **ước tháng n × sản lượng tháng n+1 năm trước / sản lượng tháng n năm trước**, khi mẫu số dương và đủ hai số cùng kỳ. Để chạy nhánh XGBoost có ước, chương trình yêu cầu tối thiểu 12 kỳ lịch sử có tín hiệu ước cùng bản ước của kỳ đang dự báo. Đây là lựa chọn triển khai để tránh huấn luyện trên quá ít bản ước. Độ hữu ích phải đo bằng sai số ngoài mẫu.

Kiểm định mỗi tháng bằng số chốt đến n−1 với seed 42. Cần ít nhất 12 tháng đã chốt để huấn luyện một mốc. Giai đoạn phát triển và giai đoạn kiểm tra cuối cách nhau một tháng đệm, vì tại mốc đầu của tập kiểm tra, số chốt tháng ngay trước tháng đích chưa có. Nếu dùng bảng để chọn mô hình, chọn trên giai đoạn phát triển rồi đánh giá một lần trên kỳ cuối. Thay cấu hình sau khi xem kết quả cần có kỳ kiểm tra mới. Kết quả ghi MAE, RMSE, MAPE và số kỳ có mẫu số khác 0, WAPE, sMAPE, R², bias và mức giảm MAE so với cùng kỳ. So các nhánh trên cùng giai đoạn **và cùng tập tháng**. Dấu chia không xác định được xuất thành ô trống. Tháng dự báo cao/thấp và sai số theo kỳ có trong tab Đánh giá.

Trong các tháng đích chưa có ngày tương đương lưu tại ngày 14, kiểm định dùng lịch tham chiếu của dự án, k mặc định, 0 ngày cắt điện kế hoạch. Các tháng lịch sử dùng lịch tham chiếu và cắt điện thực tế nếu có trong tệp lịch sử. Bảng kết quả nêu nguồn của D và thời tiết. Khi còn thiếu hồ sơ gốc, kết quả thể hiện giả định lịch và bộ số chốt được cung cấp. Nếu số chốt từng được hồi tố, cần bản phát hành ban đầu để đo đúng vận hành.

### Đối chiếu GloElecLoad và bằng chứng của dự án

Bài của Reza và cộng sự dùng dữ liệu phụ tải theo giờ ở Đức. Bảng III báo MAPE của XGBoost bằng 1,054% cho một giờ và 3,344% cho 24 giờ. Pipeline dùng cửa sổ 168 giờ, chia 80/10/10 theo thời gian, chuẩn hóa theo tập học và cố định seed. Ứng dụng này áp dụng nguyên tắc giữ thứ tự thời gian, dùng dữ liệu có trước mốc và so nhiều phương pháp cùng kỳ. Độ phân giải và số quan sát của Tây Ninh đòi hỏi dùng độ trễ tháng và đơn vị kWh. Nguồn là bài *Descriptor: Global Electricity Markets Load Forecasting and Planning Dataset (GloElecLoad)*, tr. 347–351, DOI 10.1109/IEEEDATA.2026.3686770.

Đề cương đi kèm nhánh main ghi nhận WAPE 2,01% của XGBoost bậc 4 khi dùng thời tiết từ tệp trên 10 tháng đầu 2026, với mốc học cố định 12/2025. Theo cùng tài liệu, tháng 2 có APE 9,99%, chiếm 34,6% tổng sai số tuyệt đối. Đây là số trích từ nghiên cứu trước. Khi chạy theo ngày 14, đối chiếu riêng các tháng Tết và số kỳ có bản ước, dùng số chốt để chấm, đồng thời xem bias để biết mô hình thường dự báo cao hay thấp. Khoảng Q25–Q75 của bộ hệ số k mô tả độ phân tán mẫu ngày. Khoảng dự báo sản lượng cần hiệu chuẩn bằng sai số ngoài mẫu và đo tỷ lệ bao phủ trên các kỳ kế tiếp.

## Kiểm tra

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

Mã ứng dụng nằm ở `app.py`, `forecast/issued.py`, `forecast/models.py` và `forecast/evaluation.py`. Các hàm ở `loi_du_bao_goc.py` và `forecasting.py` lưu cách tính của bản cũ. Tài liệu Word trong repo ghi kết quả thực nghiệm trước đợt thay đổi này.
