# Dùng bản dự báo ngày 14

Bản này phát triển từ commit `8a116ee39c0a0279fb92dd3c3e11b39203385457` trên nhánh `main` của `fafox7436-svg/DPTP_TayNinh_v42`. Tại commit đó, `app.py` nhập `forecast.study_ui` nhưng Git không có mô-đun này. Tab đánh giá của bản mới sử dụng bộ kiểm định trong `forecast/evaluation.py`.

Nếu đang cập nhật một bản checkout Git, áp dụng thay đổi trên nhánh riêng và chạy bộ kiểm tra trong README. Nếu dùng bản mã đầy đủ trong ZIP, giữ cấu trúc thư mục, với `chay_web.py`, `app.py`, `requirements.txt` và thư mục `forecast` ở cùng cấp. Các tệp cũ được bỏ là `ai_assistant.py`, `forecast/ai.py`, `requirements-ai.txt` và `forecast/exporter.py`. Việc chép đè tệp lên một checkout cũ cần xử lý cả các tệp đã bỏ. Ứng dụng chạy bằng Python 3.12. Các thao tác nạp Excel, quản lý lịch, tính k và tải kết quả được mô tả trong README.
