from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from app.database import engine, Base
from app.routers import parking_api

# Lệnh này yêu cầu SQLAlchemy tự động tạo bảng trong Database (nếu chưa có)
Base.metadata.create_all(bind=engine)

app = FastAPI(title="Smart Parking API", version="1.0.0")

# Cấu hình CORS để Frontend (HTML/JS) gọi được API mà không bị chặn
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cấu hình đường dẫn ảo để Frontend có thể hiển thị ảnh trong thư mục uploads
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Đăng ký các API từ file parking_api.py
app.include_router(parking_api.router)

@app.get("/")
def read_root():
    return {"message": "Welcome to AI Smart Parking API"}