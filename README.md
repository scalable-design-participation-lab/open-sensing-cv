# Weather Diary Extraction Pipeline

Extract structured meteorological data from hand-drawn student weather diaries using computer vision and language models.

**Scalable Design Participation Lab** | Northeastern University
Author: Jas Jain | Advisor: Prof. Carlos Sandoval Olascoaga

## Live Demo

https://huggingface.co/spaces/jasjain10/weather-diary-extraction

## Pipeline

Wall Photo -> Page Extraction (OpenCV) -> Region Cropping -> Classification + Regression (ResNet-18) -> Spanish Text (Qwen VLM) -> Structured JSON


## Accuracy

| Field | Model | Method | Holdout Accuracy |
|-------|-------|--------|------------------|
| Nubes (Clouds) | ResNet-18 | 5-class classifier | 93.3% |
| Olor (Smell) | ResNet-18 | 4-class classifier | 100% |
| Lluvia (Rain) | ResNet-18 + OpenCV | Binary + asterisk counting | 96.7% |
| Viento (Wind) | ResNet-18 (frozen L1-3) | 5-class classifier | 90.0% |
| Humidity | ResNet-18 | Regression, min-max denorm | MAE 2.8% |
| Temperature | ResNet-18 | Regression, min-max denorm | MAE 1.8C |
| Descripcion | Qwen2.5-VL-7B | VLM text extraction | ~83% accuracy |

Average classification accuracy: **95.0%** on 30-page holdout set.

## Quick Start

### Use the API (Recommended)

```python
from client import WeatherDiaryAPI

api = WeatherDiaryAPI()
result = api.extract("diary_page.png")
print(api.parse(result))
```

### Run Locally (Classification Only, No VLM)

```bash
pip install -r requirements.txt

python -c "
from weather_diary import WeatherDiaryExtractor
e = WeatherDiaryExtractor('./models')
print(e.extract('diary_page.png'))
"

# Or as an API server
uvicorn api:app --host 0.0.0.0 --port 8000
```

## Repository Structure

weather_diary.py Core extraction pipeline (6 ResNet-18 models)
api.py FastAPI server for self-hosting (classification + regression)
app.py HuggingFace Space version (ResNet + Qwen VLM, reference copy)
client.py Production API client for the deployed HuggingFace Space
models/ 6 ResNet-18 model checkpoints (Git LFS, 269 MB total)
API.md Full API documentation with request/response examples
ARCHITECTURE.md Pipeline architecture, training details, deployment options


## Documentation

See [API.md](API.md) for endpoint documentation and integration examples.

See [ARCHITECTURE.md](ARCHITECTURE.md) for pipeline architecture, training details, and deployment options.

## Models

6 ResNet-18 checkpoints stored via Git LFS (~45 MB each, 269 MB total).

Qwen2.5-VL-7B loaded from HuggingFace Hub at runtime (~16 GB, not stored in this repo).
