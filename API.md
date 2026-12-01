# Weather Diary Extraction API Documentation

## Deployment Options

### Option 1: HuggingFace Space (Serverless, Recommended)

Live at: https://huggingface.co/spaces/jasjain10/weather-diary-extraction

Includes 6 ResNet-18 models + Qwen2.5-VL-7B for Spanish text extraction.
Free tier: 5 minutes GPU/day (~10 pages). Scales to zero when idle.

#### Python Client

```python
from client import WeatherDiaryAPI

api = WeatherDiaryAPI()
result = api.extract("page_001.png")
parsed = api.parse(result)
print(parsed)
```

#### Batch Processing

```python
api = WeatherDiaryAPI()
results = api.extract_batch("./diary_pages/", limit=10)
for r in results:
    print(r["image"], api.parse(r))
```

#### JavaScript (Dashboard Integration)

```javascript
async function extractDiary(imageFile) {
    const base64 = await toBase64(imageFile);
    const submit = await fetch(
        "https://jasjain10-weather-diary-extraction.hf.space/gradio_api/call/process_image",
        {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({data: [{url: "data:image/png;base64," + base64}]})
        }
    );
    const {event_id} = await submit.json();
    const result = await fetch(
        "https://jasjain10-weather-diary-extraction.hf.space/gradio_api/call/process_image/" + event_id
    );
    const text = await result.text();
    return JSON.parse(text.split("data: ")[1]);
}
```

### Option 2: Self-Hosted FastAPI (Classification Only)

```bash
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

#### POST /extract

```bash
curl -X POST "http://localhost:8000/extract" -F "file=@page_001.png"
```

Response:
```json
{
    "nubes": "cumulus",
    "nubes_confidence": 78.7,
    "olor": "alto",
    "olor_confidence": 92.0,
    "lluvia": "moderada",
    "lluvia_confidence": 99.6,
    "viento": "moderada",
    "viento_confidence": 99.7,
    "humidity_percent": 46,
    "temperature_celsius": 31
}
```

#### POST /extract_batch

```bash
curl -X POST "http://localhost:8000/extract_batch" -F "files=@page_001.png" -F "files=@page_002.png"
```

#### GET /health

```bash
curl "http://localhost:8000/health"
```

## Throughput

| Deployment | Pages/min | Cost | Includes VLM |
|------------|-----------|------|--------------|
| HuggingFace Free | ~4 | $0 (5 min GPU/day) | Yes |
| HuggingFace Pro | ~4 (unlimited) | $9/month | Yes |
| Self-hosted CPU | ~60 | Server cost | No |
| Cluster V100 | ~20 | $0 (university) | Yes |

## Model Inventory

| File | Size | Task | Accuracy |
|------|------|------|----------|
| nubes_resnet18.pth | 44.8 MB | Cloud classification (5 classes) | 93.3% holdout |
| olor_resnet18.pth | 44.8 MB | Smell classification (4 classes) | 100% holdout |
| lluvia_binary_resnet18.pth | 44.8 MB | Rain detection (binary) | 96.7% holdout |
| viento_resnet18.pth | 44.8 MB | Wind classification (5 classes) | 90.0% holdout |
| humidity_resnet18.pth | 44.8 MB | Humidity regression (20-88%) | MAE 2.8% |
| temperature_resnet18.pth | 44.8 MB | Temperature regression (16-40C) | MAE 1.8C |
| Qwen2.5-VL-7B (remote) | ~16 GB | Spanish text extraction | ~83% accuracy |
