from fastapi import APIRouter, UploadFile, File, Depends
from sqlalchemy.orm import Session
from datetime import datetime
import os
import shutil
import uuid
import re

from app.database import get_db
from app.models.parking import ParkingSession
from app.services.ai_pipeline import process_image

router = APIRouter()
UPLOAD_DIR = "uploads"

FEE_MOTO_PER_HOUR = 5000
FEE_CAR_PER_HOUR = 20000


def detect_vehicle_type(license_plate: str) -> str:

    if re.match(r'^\d{2}[A-Z]\d{4,5}$', license_plate):
        return "CAR"
    return "MOTORBIKE"


@router.post("/upload")
async def upload_image(file: UploadFile = File(...), db: Session = Depends(get_db)):

    if not os.path.exists(UPLOAD_DIR):
        os.makedirs(UPLOAD_DIR)

    ext = file.filename.split('.')[-1]
    filename = f"{uuid.uuid4()}.{ext}"
    filepath = os.path.join(UPLOAD_DIR, filename)

    with open(filepath, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

#image process
    ai_result = process_image(filepath)
    if "error" in ai_result:
        return {"status": "error", "message": ai_result["error"]}

    license_plate = ai_result.get("license_plate")
    if not license_plate:
        return {"status": "error", "message": "Không nhận diện được chữ trên biển số"}

    vehicle_type = detect_vehicle_type(license_plate)

    session = db.query(ParkingSession).filter(
        ParkingSession.license_plate == license_plate,
        ParkingSession.status == "IN"
    ).first()

    if session:

        session.exit_time = datetime.now()
        session.status = "OUT"

        duration = session.exit_time - session.entry_time
        hours = duration.total_seconds() / 3600.0
        if hours < 1: hours = 1

        fee_rate = FEE_CAR_PER_HOUR if vehicle_type == "CAR" else FEE_MOTO_PER_HOUR
        session.fee = round(hours * fee_rate)

        db.commit()
        db.refresh(session)

        return {
            "action": "OUT",
            "vehicle_type": vehicle_type,
            "license_plate": license_plate,
            "entry_time": session.entry_time,
            "exit_time": session.exit_time,
            "fee": session.fee,
            "image": filename
        }
    else:
        new_session = ParkingSession(
            license_plate=license_plate,
            image_filename=filename
        )
        db.add(new_session)
        db.commit()
        db.refresh(new_session)

        return {
            "action": "IN",
            "vehicle_type": vehicle_type,
            "license_plate": license_plate,
            "entry_time": new_session.entry_time,
            "image": filename
        }


@router.get("/sessions")
def get_sessions(db: Session = Depends(get_db)):
    sessions = db.query(ParkingSession).order_by(ParkingSession.entry_time.desc()).all()
    return sessions