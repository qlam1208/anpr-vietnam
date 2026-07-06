import os
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 1. Cấu hình VietOCR
try:
    config = Cfg.load_config_from_name('vgg_transformer')
    # Cấu hình lưu ảnh/mô hình vào cpu (nếu không có gpu mạnh)
    config['device'] = 'cpu'
    detector = Predictor(config)
except Exception as e:
    logger.error(f"Lỗi khởi tạo VietOCR: {e}")
    detector = None

# 2. Khởi tạo YOLO (Giữ nguyên như cũ)
MODEL_PATH = "best.pt"
try:
    model = YOLO(MODEL_PATH) if os.path.exists(MODEL_PATH) else YOLO("yolov8n.pt")
except Exception as e:
    logger.error(f"Lỗi khởi tạo YOLO: {e}")
    model = None


def process_image(image_path: str):
    if not model or not detector:
        return {"error": "AI models chưa sẵn sàng"}

    # YOLO cắt ảnh (Giữ nguyên như cũ)
    results = model(image_path)
    if not results or len(results[0].boxes) == 0:
        return {"error": "Không tìm thấy xe hoặc biển số"}

    boxes = results[0].boxes
    best_box = boxes[0].xyxy[0].cpu().numpy()
    x1, y1, x2, y2 = map(int, best_box)

    img = cv2.imread(image_path)
    if img is None:
        return {"error": "Không thể đọc file ảnh"}

    cropped_img = img[y1:y2, x1:x2]

    # 3. Đưa ảnh vào VietOCR
    # VietOCR yêu cầu định dạng ảnh là PIL Image chứ không phải mảng NumPy của OpenCV
    # Nên ta phải chuyển đổi từ OpenCV (BGR) sang PIL (RGB)
    cropped_img_rgb = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(cropped_img_rgb)

    # Cho VietOCR dự đoán
    detected_text = detector.predict(pil_image)

    if not detected_text:
        return {"error": "Không thể đọc được chữ trên biển số"}

    # Dọn dẹp Text (chỉ lấy chữ và số)
    import re
    clean_text = re.sub(r'[^A-Z0-9]', '', detected_text.upper())

    return {
        "license_plate": clean_text,
        "raw_text": detected_text,  # Để xem VietOCR đọc mộc ra cái gì
        "bbox": [x1, y1, x2, y2]
    }