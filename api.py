"""
Weather Diary API Server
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
    description="Extract meteorological data from hand-drawn student weather diaries",
    version="1.0.0",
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

@app.post("/extract_wall")
async def extract_wall(file: UploadFile = File(...)):
    """Extract pages from a wall photo and return data for each."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    
    try:
        results = extractor.extract_wall_photo(tmp_path)
        return JSONResponse(content=results)
    finally:
        os.remove(tmp_path)

@app.get("/health")
async def health():
    return {"status": "running", "models_loaded": extractor is not None}
