from sqlalchemy import Column, Integer, String, DateTime, Float
from datetime import datetime
from app.database import Base
class ParkingSession(Base):
    __tablename__ = "parking_sessions"
    id = Column(Integer, primary_key=True, index=True)
    license_plate = Column(String, index=True)
    entry_time = Column(DateTime, default=datetime.now)
    exit_time = Column(DateTime, nullable=True)
    status = Column(String, default="IN")
    fee = Column(Float, default=0.0)
    image_filename = Column(String, nullable=True)