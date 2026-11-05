# Weather Diary Extraction Pipeline

Extract structured meteorological data from hand-drawn student weather diaries.

**Scalable Design Participation Lab** | Northeastern University  
Author: Jas Jain | Advisor: Prof. Carlos Sandoval Olascoaga

## Live Demo

[HuggingFace Space](https://huggingface.co/spaces/jasjain10/weather-diary-extraction)

## Extracted Fields

| Field | Method | Holdout Accuracy |
|-------|--------|-----------------|
| Nubes (Clouds) | ResNet-18 classifier | 93.3% |
| Olor (Smell) | ResNet-18 classifier | 100% |
| Lluvia (Rain) | ResNet-18 binary + OpenCV counting | 96.7% |
| Viento (Wind) | ResNet-18 classifier | 90.0% |
| Humidity | ResNet-18 regression | MAE 2.8% |
| Temperature | ResNet-18 regression | MAE 1.8C |
| Descripcion | Qwen2.5-VL-7B-Instruct | VLM extraction |

## Usage

```python
from weather_diary import WeatherDiaryExtractor

extractor = WeatherDiaryExtractor(models_dir='./models')
result = extractor.extract('diary_page.jpg')
print(result)
```

## API

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
# POST /extract with image file
```

## Models

6 ResNet-18 models (classification + regression) stored in `models/` via Git LFS.
Qwen2.5-VL-7B-Instruct for Spanish text extraction (hosted on HuggingFace).

## Architecture

- **Classification**: 4 ResNet-18 models for weather symbol categories
- **Regression**: 2 ResNet-18 models with min-max denormalization for humidity/temperature scales
- **Text extraction**: Cropped DESCRIPCION region + Qwen2.5-VL-7B VLM
- **Deployment**: HuggingFace ZeroGPU Space (ResNet on CPU, VLM on GPU)
