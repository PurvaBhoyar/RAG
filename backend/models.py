from sqlalchemy import Column, Integer, String, Text, DateTime
from datetime import datetime
from .database import Base

class QueryLog(Base):
    __tablename__ = "query_logs"

    id = Column(Integer, primary_key=True, index=True)
    domain = Column(String)  # 'finance' or 'tech'
    query = Column(Text)
    response = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
