"""
Weather Diary API Server
Scalable Design Participation Lab | Northeastern University
Author: Jas Jain | Advisor: Prof. Carlos Sandoval Olascoaga

Run: uvicorn api:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import shutil
import os
import tempfile

from weather_diary import WeatherDiaryExtractor

MODELS_DIR = os.environ.get("MODELS_DIR", "./models")

app = FastAPI(
    title="Weather Diary Extraction API",
    description="Extract meteorological data from hand-drawn student weather diaries. "
                "6 ResNet-18 models for classification and regression.",
    version="2.0.0",
)

extractor = None

@app.on_event("startup")
async def load_models():
    global extractor
    extractor = WeatherDiaryExtractor(MODELS_DIR)
    print("Models loaded")

@app.post("/extract")
async def extract_diary(file: UploadFile = File(...)):
    """Extract all data from a single diary page image."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        result = extractor.extract(tmp_path)
        return JSONResponse(content=result)
    finally:
        os.remove(tmp_path)

@app.post("/extract_batch")
async def extract_batch(files: list[UploadFile] = File(...)):
    """Extract data from multiple diary page images."""
    results = []
    for file in files:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        try:
            result = extractor.extract(tmp_path)
            result["filename"] = file.filename
            results.append(result)
        finally:
            os.remove(tmp_path)
    return JSONResponse(content=results)

@app.get("/health")
async def health():
    return {
        "status": "running",
        "models_loaded": extractor is not None,
        "models": [
            "nubes_resnet18", "olor_resnet18", "lluvia_binary_resnet18",
            "viento_resnet18", "humidity_resnet18", "temperature_resnet18"
        ],
        "demo": "https://huggingface.co/spaces/jasjain10/weather-diary-extraction"
    }
