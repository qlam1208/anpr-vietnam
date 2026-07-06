import cv2
import re
import os
import numpy as np
from ultralytics import YOLO
from PIL import Image
import torch
import torchvision.transforms as transforms
from ai_engine.model import CRNN
import logging
import redis
from datetime import datetime
from app.database import SessionLocal
from app.models.parking import ParkingSession
from collections import Counter

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def decode_predictions(predictions):
    char_list = []
    for j in range(len(predictions)):
        if predictions[j] != 0 and (not (j > 0 and predictions[j - 1] == predictions[j])):
            char_list.append(CHARS[predictions[j] - 1])
    return "".join(char_list)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Kết nối Redis để làm bộ đệm chống rung (Debounce)
try:
    redis_client = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
    redis_client.ping()
    logger.info("Kết nối Redis thành công!")
except Exception as e:
    logger.error(f"Không thể kết nối Redis. Hãy kiểm tra docker: {e}")
    redis_client = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    NUM_CLASSES = len(CHARS) + 1
    crnn_model = CRNN(img_channels=1, num_classes=NUM_CLASSES, hidden_size=256).to(device)
    crnn_model.load_state_dict(torch.load("ai_engine/best_crnn.pth", map_location=device, weights_only=True))
    crnn_model.eval()

    transform = transforms.Compose([
        transforms.Resize((32, 128)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
except Exception as e:
    logger.error(f"Lỗi khởi tạo CRNN: {e}")
    crnn_model = None

# 2. Khởi tạo YOLO
MODEL_PATH = "ai_engine/best.pt"
try:
    model = YOLO(MODEL_PATH) if os.path.exists(MODEL_PATH) else YOLO("yolov8n.pt")
except Exception as e:
    logger.error(f"Lỗi khởi tạo YOLO: {e}")
    model = None

PLATE_REGEX = r'^\d{2}[A-Z][A-Z0-9]\d{4,5}$'

# BIẾN TOÀN CỤC LƯU TRỮ TRẠNG THÁI
plate_buffer = []  # Mảng lưu trữ tạm các kết quả OCR của 1 chiếc xe


# ==========================================
# HÀM XỬ LÝ GHI DATABASE & REDIS ĐỘC LẬP
# ==========================================
def ghi_database(final_plate, frame_count, cropped_img):
    print(f"[Frame {frame_count}] 🏆 CHỐT KẾT QUẢ CUỐI CÙNG: {final_plate}")

    # CHỐT CHẶN DEBOUNCE BẰNG REDIS
    if redis_client and redis_client.get(final_plate):
        print(f"   ⚠️ Xe {final_plate} đang đỗ. Bỏ qua.")
    else:
        if redis_client:
            redis_client.set(final_plate, "IN", ex=60)

        # GHI DATABASE (IN/OUT)
        db = SessionLocal()
        try:
            existing_session = db.query(ParkingSession).filter(
                ParkingSession.license_plate == final_plate,
                ParkingSession.status == "IN"
            ).first()

            if existing_session:
                existing_session.status = "OUT"
                existing_session.exit_time = datetime.now()
                duration = existing_session.exit_time - existing_session.entry_time
                hours = max(1, int(duration.total_seconds() // 3600) + 1)
                existing_session.fee = hours * 5000
                print(f"   🚪 XE RA: {final_plate} | Thu: {existing_session.fee} đ")
            else:
                new_session = ParkingSession(
                    license_plate=final_plate,
                    entry_time=datetime.now(),
                    status="IN",
                    image_filename=f"{final_plate}_{frame_count}.jpg"
                )
                db.add(new_session)
                print(f"   ✅ XE VÀO: {final_plate}")

            db.commit()
        except Exception as e:
            logger.error(f"Lỗi lưu Postgres: {e}")
        finally:
            db.close()

    # Lưu ảnh crop theo tên chuẩn cuối cùng
    os.makedirs("data/correct_crops", exist_ok=True)
    cv2.imwrite(f"data/correct_crops/{final_plate}_{frame_count}.jpg", cropped_img)


# ==========================================


def process_video(video_path):
    global plate_buffer
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    last_valid_crop = None  # Biến lưu tạm hình ảnh xe để dùng lúc Ép chốt hạ

    print(f"Bắt đầu phân tích video: {video_path}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Đã hết video.")
            break

        frame_count += 1
        if frame_count % 6 != 0:
            continue

        # 1. Chạy YOLO
        results = model(frame)
        if not results or len(results[0].boxes) == 0:
            # FORCE RESOLVE: Nếu xe rời khỏi khung hình mà trong đệm vẫn còn phiếu (do xe chạy quá nhanh)
            if len(plate_buffer) > 0:
                print(f"[Frame {frame_count}] 🚨 ÉP CHỐT HẠ (Xe vọt đi nhanh): Còn {len(plate_buffer)} phiếu trong đệm.")
                final_plate = Counter(plate_buffer).most_common(1)[0][0]
                ghi_database(final_plate, frame_count, last_valid_crop)
                plate_buffer.clear()
            continue

        # 2. Tìm biển số to nhất (Gần nhất)
        largest_area = 0
        best_bbox = None
        for box in results[0].boxes:
            bbox = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(int, bbox)
            area = (x2 - x1) * (y2 - y1)
            if area > largest_area:
                largest_area = area
                best_bbox = (x1, y1, x2, y2)

        x1, y1, x2, y2 = best_bbox
        cropped_img = frame[y1:y2, x1:x2]
        upscaled = cv2.resize(cropped_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
        _, binarized = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        binarized_rgb = cv2.cvtColor(binarized, cv2.COLOR_GRAY2RGB)
        os.makedirs("data/test", exist_ok=True)
        cv2.imwrite(f"data/test/binarized_frame_{frame_count}.jpg", binarized_rgb)

        # 3. Chạy CRNN
        h, w = cropped_img.shape[:2]
        aspect_ratio = w / h
        detected_text = ""
        if aspect_ratio < 2.0:
            top_half = cropped_img[0: h // 2, :]
            bottom_half = cropped_img[h // 2: h, :]

            def run_crnn(img_half):
                pil_img = Image.fromarray(cv2.cvtColor(img_half, cv2.COLOR_BGR2RGB))
                t_input = transform(pil_img).unsqueeze(0).to(device)
                with torch.no_grad():
                    _, p = crnn_model(t_input).max(2)
                    return decode_predictions(p[:, 0])

            text_top = run_crnn(top_half)
            text_bottom = run_crnn(bottom_half)
            detected_text = text_top + text_bottom
        else:
            pil_image = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))
            t_input = transform(pil_image).unsqueeze(0).to(device)
            with torch.no_grad():
                _, p = crnn_model(t_input).max(2)
                detected_text = decode_predictions(p[:, 0])

        # 4. CHỐT CHẶN KIỂM TRA ĐỊNH DẠNG (REGEX FILTER)
        clean_text = re.sub(r'[^A-Z0-9]', '', detected_text.upper())
        if re.match(PLATE_REGEX, clean_text):
            plate_buffer.append(clean_text)
            last_valid_crop = cropped_img.copy()  # Giữ lại hình ảnh để dùng khi ép chốt

            print(f"[Frame {frame_count}] ⏳ Gom phiếu ({len(plate_buffer)}/3): {clean_text}")

            # Đợi gom đủ 3 kết quả từ AI mới bắt đầu chốt bình thường
            if len(plate_buffer) >= 3:
                final_plate = Counter(plate_buffer).most_common(1)[0][0]
                ghi_database(final_plate, frame_count, last_valid_crop)
                plate_buffer.clear()
        else:
            print(f"[Frame {frame_count}] ❌ OCR Lỗi ({clean_text}) -> Bỏ qua, Retake frame kế tiếp...")
            os.makedirs("data/debug_crops", exist_ok=True)
            cv2.imwrite(f"data/debug_crops/failed_frame_{frame_count}_{clean_text}.jpg", cropped_img)

    cap.release()


if __name__ == "__main__":
    process_video("data/test_video.mp4")