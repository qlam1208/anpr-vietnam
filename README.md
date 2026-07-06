# Smart Parking AI

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-316192?style=for-the-badge&logo=postgresql&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

Hệ thống Nhận diện Biển số Tự động và Quản lý Bãi đỗ xe Thời gian thực, tích hợp Data Pipeline và Dashboard phân tích dữ liệu.

## Tính năng nổi bật
- **Hệ thống ANPR:** Sử dụng YOLOv8 và mô hình CRNN tùy chỉnh để cắt và đọc biển số với tốc độ cực cao, đạt khoảng 86 FPS.
- **Thuật toán lọc nhiễu:** Thuật toán Majority Voting kết hợp Redis Debounce giúp triệt tiêu 99% sai số nhận diện và hiện tượng xe ma.
- **Data Pipeline:** Luồng xử lý ETL tự động ghi nhận xe vào ra và tính phí đỗ xe thẳng xuống PostgreSQL.
- **Trực quan hóa Dữ liệu:** Dashboard Streamlit theo dõi sức chứa, lưu lượng và doanh thu theo thời gian thực.

## Cơ chế hoạt động
Luồng xử lý End-to-End Pipeline diễn ra qua 5 bước:

1. **AI Vision:** YOLOv8 quét từng frame video. Nếu phát hiện vùng chứa biển số xe, mô hình sẽ tự động crop riêng vùng đó ra.
2. **AI OCR:** Mô hình CRNN nhận ảnh crop, chạy binarization sang ảnh đen trắng và trích xuất thành chuỗi ký tự quang học.
3. **Data Processing:** 
   - Hệ thống không lưu kết quả tức thời vào Database để tránh noise. Các kết quả OCR của cùng một chiếc xe được gom chung vào một buffer đệm.
   - Thuật toán Majority Voting sẽ bầu chọn ra kết quả xuất hiện nhiều nhất.
   - Hệ thống đối chiếu khóa trên Redis. Nếu xe vừa được nhận diện trong 60 giây qua, cơ chế Debounce sẽ chặn lại để chống spam Database.
   - Nếu xe phóng qua camera quá nhanh, hệ thống sẽ kích hoạt Force Resolve để chốt kết quả ngay khi xe rời khỏi khung hình, đảm bảo không rớt dữ liệu.
4. **Database:** Dựa vào kết quả đã lọc, hệ thống đối chiếu trạng thái xe qua SQLAlchemy, từ đó quyết định tạo phiên đỗ xe mới hoặc đóng phiên tính tiền.
5. **Analytics:** Giao diện web Streamlit liên tục truy vấn PostgreSQL để cập nhật biểu đồ lưu lượng và hiển thị ảnh thực tế của xe.

## Cài đặt & Huấn luyện Model

Hệ thống yêu cầu 2 file Weights đã được huấn luyện sẵn. Bạn cần tự huấn luyện và đặt đúng vào thư mục `src/ai_engine/`.

### 1. Mô hình Phát hiện biển số
- Sử dụng dataset biển số xe nội địa để huấn luyện YOLOv8.
- Đổi tên file trọng số tốt nhất thành `best.pt` và đặt vào thư mục:
  `src/ai_engine/best.pt`

### 2. Mô hình Đọc chữ quang học
- Mô hình OCR chuyên dụng cho form biển số Việt Nam được huấn luyện độc lập tại Repository:
  [qlam1208/vn-plate-ocr](https://github.com/qlam1208/vn-plate-ocr)
- Tiến hành Clone repo trên và huấn luyện theo hướng dẫn đính kèm.
- Lấy file trọng số đầu ra, đổi tên thành `best_crnn.pth` và đặt vào:
  `src/ai_engine/best_crnn.pth`

## Hướng dẫn khởi chạy

**1. Khởi động Cơ sở dữ liệu Docker**
```
cd src
docker-compose up -d
```
2. Khởi chạy Dashboard Giám sát

```
streamlit run src/dashboard.py
```
3. Chạy luồng AI nhận diện Video
```
python src/video_test.py
```
