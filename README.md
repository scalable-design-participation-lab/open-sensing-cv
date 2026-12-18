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

### Production interface (recommended)

One call reads a page and returns one structured result: weather symbols, measurements and the Spanish description.

```python
from pipeline import process_page, process_folder

result = process_page("diary_page.png")
results = process_folder("diary_pages/", limit=5)
```

Every result has the same structure: `page`, `weather`, `measurements` and `description`. If a page does not complete, `status` (partial or failed) and `errors` are added. Processing details (timing, sources, image fingerprint, `schema_version` 1.0) are kept in the saved file and available with `result.to_dict(full=True)`. Symbols and numbers come from the local ResNet-18 models and the description from the HuggingFace Space. If the Space is unavailable, the result is `partial` and keeps the symbols and numbers. Complete results are saved by image fingerprint (set `OPEN_SENSING_RESULTS_DIR` to choose the folder), so the same image is never processed twice.


### Use the API (Recommended, includes the Spanish description)

```python
from client import extract, extract_batch

result = extract("diary_page.png")
results = extract_batch("diary_pages/", limit=10, save_to="results.json")
```

### Run Locally (Classification and regression only, no VLM)

```bash
pip install -r requirements.txt
```

```python
from weather_diary import extract, extract_batch

result = extract("diary_page.png")
results = extract_batch("diary_pages/", save_to="results.json")
```

For batches, `save_to` saves results after every page. Running the same call again skips pages already saved, so a run that stops (for example when the free GPU quota runs out) continues from where it left off. `limit` sets how many new pages to do in one run.

Both return the same keys:

```json
{
  "nubes": "cumulus", "nubes_confidence": 78.7,
  "olor": "alto", "olor_confidence": 92.0,
  "lluvia": "moderada", "lluvia_confidence": 99.6,
  "viento": "moderada", "viento_confidence": 99.7,
  "humidity_percent": 46,
  "temperature_celsius": 31,
  "image": "diary_page.png"
}
```

The API version also returns `"descripcion"`, exactly as the HuggingFace Space gives it.
Models load once on the first call and are reused after that.
Advanced users can still use the `WeatherDiaryExtractor` and `WeatherDiaryAPI` classes directly.

### Run as a self hosted server

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

### Demo notebook

Open `demo.ipynb` in Google Colab for a step by step demo: one page, a local batch on all pages, a resumable batch through the HuggingFace Space, and a check that both give the same results.

## Repository Structure

weather_diary.py Core extraction pipeline (6 ResNet-18 models)
api.py FastAPI server for self-hosting (classification + regression)
app.py HuggingFace Space version (ResNet + Qwen VLM, reference copy)
pipeline.py Production interface: process_page() and process_folder()
client.py Production API client for the deployed HuggingFace Space
demo.ipynb Colab demo: single page, batch runs with resume, local vs API check
models/ 6 ResNet-18 model checkpoints (Git LFS, 269 MB total)
API.md Full API documentation with request/response examples
ARCHITECTURE.md Pipeline architecture, training details, deployment options


## Documentation

See [API.md](API.md) for endpoint documentation and integration examples.

See [ARCHITECTURE.md](ARCHITECTURE.md) for pipeline architecture, training details, and deployment options.

## Models

6 ResNet-18 checkpoints stored via Git LFS (~45 MB each, 269 MB total).

Qwen2.5-VL-7B loaded from HuggingFace Hub at runtime (~16 GB, not stored in this repo).
