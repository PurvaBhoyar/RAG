from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from . import models, database
from pydantic import BaseModel
import random

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    domain: str

# Dependency
def get_db():
    db = database.SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/query")
async def query_model(request: QueryRequest, db: Session = Depends(get_db)):
    # In a real scenario, you would load the fine-tuned model here
    # and get the response from it.
    # For this demo, we use a mock logic.
    
    mock_responses = {
        "finance": [
            "Based on the latest financial trends, this typically refers to capital allocation strategies.",
            "In a SIP (Systematic Investment Plan), wealth is built over time through disciplined investing.",
            "Equity dilution can be a concern for early investors during new funding rounds."
        ],
        "tech": [
            "Microservices architecture allows for better scalability and fault isolation.",
            "Kubernetes simplifies container orchestration across a cluster of nodes.",
            "CI/CD pipelines are essential for modern DevOps practices."
        ]
    }
    
    response_text = random.choice(mock_responses.get(request.domain.lower(), ["I'm still learning about this specific area."]))
    
    # Save to database
    db_log = models.QueryLog(
        domain=request.domain,
        query=request.query,
        response=response_text
    )
    db.add(db_log)
    db.commit()
    db.refresh(db_log)
    
    return {"response": response_text, "id": db_log.id}

@app.get("/logs")
async def get_logs(db: Session = Depends(get_db)):
    logs = db.query(models.QueryLog).order_by(models.QueryLog.created_at.desc()).all()
    return logs

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
