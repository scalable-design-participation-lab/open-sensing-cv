# Pipeline Architecture

## Overview

Wall Photo (DSLR)
|
v
[OpenCV Page Extraction]
Canny edge detection -> Contour filtering -> Perspective correction
167 photos -> 260 pages -> 252 unique
|
v
[Region Cropping]
Fixed coordinates on the diary template:
Nubes: 28-50% height, 3-35% width
Olor: 28-55% height, 65-97% width
Lluvia: 45-58% height, 3-30% width
Viento: 55-72% height, 3-35% width
Humidity: 2-25% height, 3-48% width
Temperature: 2-25% height, 48-97% width
Descripcion: 74-97% height, 1-99% width
|
v
[Classification Models: ResNet-18 on CPU]
Nubes: 5 classes -> 93.3% holdout accuracy
Olor: 4 classes -> 100% holdout accuracy
Lluvia: binary (rain/none) -> 96.7% + OpenCV asterisk counting
Viento: 5 classes (aggressive freeze) -> 90.0% holdout accuracy
|
v
[Regression Models: ResNet-18 on CPU]
Humidity: min-max denormalization (20-88%) -> MAE 2.8%
Temperature: min-max denormalization (16-40C) -> MAE 1.8C
|
v
[VLM: Qwen2.5-VL-7B on GPU]
Cropped DESCRIPCION region -> Spanish text extraction
Hallucination guardrail: output < 5 chars -> "(blank page)"
Reduced blank page hallucinations from 24/31 to 1/31
|
v
[Structured Output: JSON]
{nubes, olor, lluvia, viento, humidity, temperature, descripcion}


## Model Training

### Classification (4 models)

Data: 222 train / 30 holdout (stratified, permanent split).
Architecture: ResNet-18 pretrained on ImageNet.
Fine-tuning: all layers (nubes, olor, lluvia) or aggressive freeze layer4+FC only (viento).
Loss: Weighted CrossEntropy with label smoothing 0.1.
Optimizer: Adam (lr=0.0003, weight_decay=1e-4).
Scheduler: ReduceLROnPlateau (patience=5, factor=0.5).
Early stopping: patience=10 epochs.
Validation: 5-fold cross-validation + 30-page holdout.
Augmentation: RandomResizedCrop, HorizontalFlip, ColorJitter.
Comparison: ResNet-18 vs EfficientNet-B0 vs Ensemble 3x vs TTA.
Result: ResNet-18 wins on all categories, 95.0% average holdout.

Viento overfitting fix:
Full fine-tune had 95% train, 82% val (13.1% gap).
Aggressive freeze (layer4+FC only) improved to 96% train, 89.2% val (6.7% gap).
Trainable params reduced from 11M to ~3M.

### Regression (2 models)

Data: 224 train / 24 holdout (humidity), 225 train / 24 holdout (temperature).
Architecture: ResNet-18, FC layer outputs 1 value.
Normalization: targets scaled to 0-1 using train min/max.
Denormalization: prediction * (max - min) + min.
Loss: MSE (Mean Squared Error).
Result: Humidity MAE 2.8%, Temperature MAE 1.8C.
Old models had collapsed to predicting the mean (MAE 59.2% humidity).
Fix: proper min-max normalization with metadata saved in checkpoint.

### Lluvia Two-Stage Pipeline

Problem: 37:1 class imbalance (none vs fuerte) caused model collapse.
Solution: Binary classifier (rain/none at 96.7%) + OpenCV asterisk counting.
Asterisk counting: contour detection with solidity, aspect, and complexity filters.
1 asterisk = suave, 2 = moderada, 3+ = fuerte.
Counting accuracy: 85.2% on rain-positive pages.

### VLM (no training, inference only)

Model: Qwen2.5-VL-7B-Instruct (pretrained, not fine-tuned).
Selection: benchmarked 6 VLMs (Qwen 3B, 7B, 72B, Pixtral 12B, InternVL, Llava).
Qwen 7B chosen: fits V100 32GB, 3s/page, best Spanish quality.
Hallucination fix: crop DESCRIPCION region before sending to VLM.
Consistency: 31.6% exact-match between two runs on same images.
VLM output is non-deterministic (token sampling); human review recommended.

## Deployment

### HuggingFace ZeroGPU Space (Production)

URL: https://huggingface.co/spaces/jasjain10/weather-diary-extraction
ResNet models: CPU (44.8 MB each, millisecond inference).
VLM: GPU via @spaces.GPU decorator (30s allocation per request).
Cost: $0 (free tier, 5 min GPU/day, ~10 pages/day).
Throughput: ~15s per page including VLM.
Cold start: ~25s for first request.

### Self-Hosted FastAPI

Repository: github.com/scalable-design-participation-lab/open-sensing-cv
Classification + regression only (no VLM).
Run: uvicorn api:app --host 0.0.0.0 --port 8000

### Northeastern Explorer Cluster (Batch Processing)

GPU: V100 32GB or A100 80GB.
252 pages in ~12 minutes (3s/page with VLM).
For large batch processing after workshops.
