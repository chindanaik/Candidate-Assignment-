from fastapi import FastAPI, Query
from pydantic import BaseModel
from typing import List, Optional            
from recommend import (
    get_all_symptoms,
    suggest_symptoms,
    recommend_symptoms,
)

app = FastAPI(title="Symptom Recommender API")

class SymptomRequest(BaseModel):
    gender: Optional[str] = None            
    age: Optional[int] = None               
    symptoms: List[str]
    top_k: int = 5

@app.get("/")
def root():
    return {"message": "Symptom Recommender API is running!"}

@app.get("/symptoms")
def symptoms():
    return {"symptoms": get_all_symptoms()}

@app.get("/suggest")
def suggest(q: str = Query(default="", description="query string")):
    return {"suggestions": suggest_symptoms(q, top_n=12)}

@app.post("/recommend")
def recommend(req: SymptomRequest):
    recs = recommend_symptoms(
        input_symptoms=req.symptoms,
        top_k=req.top_k,
        gender=req.gender,
        age=req.age,
    )
    return {"recommended": recs}
