from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from neutrosophic_analysis import analyze_review_neutrosophic
import uuid
from datetime import datetime

app = FastAPI(
    title="Neutrosophic Sentiment Analysis API",
    description="Advanced Opinion Mining using Neutrosophic Set-Based Sentiment Analysis",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

review_history: List[dict] = []

class ReviewRequest(BaseModel):
    review: str

class ReviewResponse(BaseModel):
    id: str
    review: str
    sentiment: str
    truth: float
    indeterminacy: float
    falsity: float
    timestamp: str

@app.get("/")
def root():
    return {
        "message": "Neutrosophic Sentiment Analysis API is running",
        "docs": "/docs"
    }

@app.post("/analyze-review", response_model=ReviewResponse)
def analyze_review(request: ReviewRequest):
    if not request.review or not request.review.strip():
        raise HTTPException(status_code=400, detail="Review text cannot be empty")

    result = analyze_review_neutrosophic(request.review.strip())

    record = {
        "id": str(uuid.uuid4()),
        "review": request.review.strip(),
        "sentiment": result["sentiment"],
        "truth": result["truth"],
        "indeterminacy": result["indeterminacy"],
        "falsity": result["falsity"],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    review_history.append(record)
    return record

@app.get("/history", response_model=List[ReviewResponse])
def get_history():
    return list(reversed(review_history))

@app.delete("/history")
def clear_history():
    review_history.clear()
    return {"message": "History cleared successfully"}
