# Dự báo điện thương phẩm Tây Ninh tại ngày 14

Chương trình của Lê Minh Trí dự báo tháng n+1 vào ngày 14 tháng n. Ví dụ, tại 14/11/2026, số chốt gần nhất là tháng 10, số ước cả tháng 11 là bản lưu ngày 14 và kết quả cần đối chiếu sau này là điện thương phẩm chốt của tháng 12. Dữ liệu điện năng dùng kWh.

## Chạy ứng dụng

Dùng Python 3.12 tại thư mục chứa mã nguồn.

```bash
python -m pip install -r requirements.txt
python -m streamlit run chay_web.py
```

Nạp hai file Excel đang dùng tại đơn vị. Ứng dụng chọn sheet **Bang tinh 5 tppt** cho lịch sử và **Sheet1** cho dữ liệu dự báo nếu có. Khi file chứa cả các năm trước, ô **Tháng cần dự báo** ưu tiên các tháng sau dòng cuối lịch sử. Có thể chọn lại kỳ hoặc chọn nhiều tháng. Nhấn **Dự báo → Chạy dự báo** để xem sản lượng kWh.

| Nguồn | Dữ liệu dùng |
|---|---|
| Lịch sử | Năm, Tháng, Tổng thương phẩm. Giữ được các cột thời tiết và ngày cắt điện của đơn vị. Mỗi kỳ học từ số chốt đến hết n−1. Nếu file có cột Trạng thái, các dòng Ước được loại khỏi tập số chốt. |
| File dự báo | Năm, Tháng và các cột thời tiết nếu có. Tab Dự báo hiển thị thêm kết quả Hybrid theo thời tiết của tháng đích trong Excel khi giá trị chưa có bản lưu ngày 14. |
| Bản lưu ngày 14 (tùy chọn) | Ngày phát hành và các trường đã biết tại ngày đó gồm số ước cả tháng n, nhiệt độ, độ ẩm và ngày tương đương kế hoạch của tháng n+1. |

Dự báo kỳ ngày 14 ưu tiên thời tiết đã lưu và dùng trung bình cùng tháng trong lịch sử cho trường còn thiếu. Phần kiểm định cũng áp dụng quy tắc này. Dòng tháng phát hành trong file lịch sử được hiển thị riêng. Độ tin cậy của số ước được đo khi có cặp ước lưu đúng ngày 14 và số chốt cùng tháng. Đối chiếu riêng các mô hình ở tab **Đánh giá mô hình**.

Lịch cụ thể ghi ngày 24/11 là Ngày Văn hóa Việt Nam từ năm 2026 theo Điều 2 Nghị quyết 28/2026/QH16. Tab **Dữ liệu & lịch** cho phép xem và chỉnh lịch nghiệp vụ của đơn vị. Tab **Tính hệ số k** sử dụng điện nhận/giao để tính hệ số cho tháng đã chọn.

Khi tính k, kỳ phát hành 14/11 chỉ dùng điện ngày đến hết 13/11. Kiểm tra phạm vi công tơ, số mẫu và các thay đổi ranh giới trước khi áp dụng. Để tái hiện phương án đã phát hành, lưu sheet Ban_luu_14 trong file kết quả. Trường Ngày tương đương kế hoạch chốt tác động gộp của lịch, k và cắt điện. Lịch hiện tại có thể đã được sửa ở kỳ sau. Cần lưu thêm lịch chi tiết và tệp nguồn nếu muốn truy nguyên từng hệ số.

## Đánh giá mô hình hybrid

Mô hình gốc chia sản lượng Y cho số ngày tương đương D rồi lấy z = log(1 + Y/D). Hồi quy tuyến tính theo tháng ước lượng xu hướng của z; XGBoost học phần dư. Dự báo kWh bằng D của tháng đích nhân với [exp(xu hướng + phần dư) − 1].

Random Forest cũng học phần dư sau khi tách xu hướng. Neural Network của đơn vị dùng MLP (10, 15, 10), đầu vào chuẩn hóa, biến mùa vụ và lịch chuyên gia. MLP học trực tiếp log(1 + Y/D) rồi nhân suất dự báo với D của tháng đích. Hệ số k, lịch lễ, Tết và cắt điện vì thế tác động đến kết quả Neural. Hai biến thể Hybrid XGBoost bổ sung độ trễ tháng, rồi bổ sung tín hiệu số ước lưu ngày 14.

Để chạy nhánh XGBoost có ước, chương trình yêu cầu tối thiểu 12 kỳ lịch sử có tín hiệu ước cùng bản ước của kỳ đang dự báo. Đây là lựa chọn triển khai để tránh huấn luyện trên quá ít bản ước. Độ hữu ích phải đo bằng sai số ngoài mẫu.

Kiểm định mỗi tháng bằng số chốt đến n−1 với seed 42. Cần ít nhất 12 tháng đã chốt để huấn luyện một mốc. Giai đoạn phát triển và giai đoạn kiểm tra cuối cách nhau một tháng đệm, vì tại mốc đầu của tập kiểm tra, số chốt tháng ngay trước tháng đích chưa có. Nếu dùng bảng để chọn mô hình, chọn trên giai đoạn phát triển rồi đánh giá một lần trên kỳ cuối. Thay cấu hình sau khi xem kết quả cần có kỳ kiểm tra mới. Kết quả ghi MAE, RMSE, MAPE và số kỳ có mẫu số khác 0, WAPE, sMAPE, R² và bias. So các nhánh trên cùng giai đoạn **và cùng tập tháng**. Dấu chia không xác định được xuất thành ô trống. Tháng dự báo cao/thấp và sai số theo kỳ có trong tab Đánh giá.

Trong các tháng đích chưa có ngày tương đương lưu tại ngày 14, kiểm định dùng lịch tham chiếu của dự án, k mặc định, 0 ngày cắt điện kế hoạch. Các tháng lịch sử dùng lịch tham chiếu và cắt điện thực tế nếu có trong tệp lịch sử. Bảng kết quả nêu nguồn của D và thời tiết. Khi còn thiếu hồ sơ gốc, kết quả thể hiện giả định lịch và bộ số chốt được cung cấp. Nếu số chốt từng được hồi tố, cần bản phát hành ban đầu để đo đúng vận hành.

### Đối chiếu GloElecLoad và bằng chứng của dự án

Bài của Reza và cộng sự dùng dữ liệu phụ tải theo giờ ở Đức. Bảng III báo MAPE của XGBoost bằng 1,054% cho một giờ và 3,344% cho 24 giờ. Pipeline dùng cửa sổ 168 giờ, chia 80/10/10 theo thời gian, chuẩn hóa theo tập học và cố định seed. Ứng dụng này áp dụng nguyên tắc giữ thứ tự thời gian, dùng dữ liệu có trước mốc và so nhiều phương pháp cùng kỳ. Độ phân giải và số quan sát của Tây Ninh đòi hỏi dùng độ trễ tháng và đơn vị kWh. Nguồn là bài *Descriptor: Global Electricity Markets Load Forecasting and Planning Dataset (GloElecLoad)*, tr. 347–351, DOI 10.1109/IEEEDATA.2026.3686770.

Sau khi nhấn **Chạy dự báo**, tab **Dự báo** hiện đồ thị sản lượng chốt, số ước và dự báo của kỳ đã chọn. Khi có đủ lịch sử, ứng dụng tái lập tối đa 12 kỳ gần nhất và vẽ đường thực tế so với từng mô hình cùng biểu đồ sai số có dấu. Biểu tượng máy ảnh trên đồ thị cho tải PNG. Dữ liệu vẽ được lưu trong sheet `Doi_chieu_bieu_do`.

Để so với Orange, chạy **Đánh giá mô hình → Chạy kiểm định** rồi tải báo cáo đầy đủ. Sheet `Kiem_tra_cuoi_Orange` ghi tháng đích, ngày phát hành, tháng chốt cuối, số thực tế và dự báo Hybrid trên đúng tập kiểm tra cuối. Ghép kết quả Orange theo tháng đích, cùng mốc dữ liệu và đơn vị kWh.

## Kiểm tra

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

Mã ứng dụng nằm ở `app.py`, `forecast/issued.py`, `forecast/models.py` và `forecast/evaluation.py`. Các hàm ở `loi_du_bao_goc.py` và `forecasting.py` lưu cách tính của bản cũ. Tài liệu Word trong repo ghi kết quả thực nghiệm trước đợt thay đổi này.
