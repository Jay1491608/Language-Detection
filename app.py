from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib

app = FastAPI(title="Language Detection API")

model = joblib.load("lang_detect_model.pkl")


class TextIn(BaseModel):
    text: str


class PredictionOut(BaseModel):
    language: str
    confidence: float


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/predict", response_model=PredictionOut)
def predict_language(payload: TextIn):
    text = payload.text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Input text is empty")

    probabilities = model.predict_proba([text])[0]
    classes = model.classes_

    best_idx = probabilities.argmax()

    return PredictionOut(
        language=classes[best_idx],
        confidence=round(float(probabilities[best_idx]), 4)
    )


@app.get("/health")
def health_check():
    return {"status": "ok"}