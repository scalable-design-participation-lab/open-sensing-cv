"""
Weather Diary Extraction Pipeline
Scalable Design Participation Lab | Northeastern University
Author: Jas Jain | Advisor: Prof. Carlos Sandoval Olascoaga

Simple usage (everything else is handled inside this file):

    from weather_diary import extract, extract_batch

    result = extract("page_001.png")           # one page, one dict back
    results = extract_batch("diary_pages/")    # a whole folder, list of dicts
"""

import os
import cv2
import json
import torch
import numpy as np
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


class WeatherDiaryExtractor:

    REGIONS = {
        'nubes':             (0.28, 0.50, 0.03, 0.35),
        'olor':              (0.28, 0.55, 0.65, 0.97),
        'lluvia':            (0.45, 0.58, 0.03, 0.30),
        'viento':            (0.55, 0.72, 0.03, 0.35),
        'humidity_scale':    (0.02, 0.25, 0.03, 0.48),
        'temperature_scale': (0.02, 0.25, 0.48, 0.97),
        'descripcion':       (0.74, 0.97, 0.01, 0.99),
    }

    IMG_SIZE = 224

    def __init__(self, models_dir, device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        self.transform = transforms.Compose([
            transforms.Resize((self.IMG_SIZE, self.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.models_dir = models_dir
        self._load_models()

    def _load_classification_model(self, filename):
        path = os.path.join(self.models_dir, filename)
        data = torch.load(path, map_location=self.device, weights_only=False)
        class_names = data['class_names']
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(512, len(class_names))
        model.load_state_dict(data['model_state'])
        model = model.to(self.device).eval()
        return model, class_names

    def _load_regression_model(self, filename):
        path = os.path.join(self.models_dir, filename)
        data = torch.load(path, map_location=self.device, weights_only=False)
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(512, 1)
        model.load_state_dict(data['state_dict'])
        model = model.to(self.device).eval()
        return model, data['norm_min'], data['norm_max']

    def _load_models(self):
        self.nubes_model, self.nubes_classes = self._load_classification_model('nubes_resnet18.pth')
        self.olor_model, self.olor_classes = self._load_classification_model('olor_resnet18.pth')
        self.lluvia_model, self.lluvia_classes = self._load_classification_model('lluvia_binary_resnet18.pth')
        self.viento_model, self.viento_classes = self._load_classification_model('viento_resnet18.pth')
        self.hum_model, self.hum_min, self.hum_max = self._load_regression_model('humidity_resnet18.pth')
        self.temp_model, self.temp_min, self.temp_max = self._load_regression_model('temperature_resnet18.pth')
        print(f"6 ResNet-18 models loaded on {self.device}")

    def _detect_page(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        kernel = np.ones((5, 5), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return image
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 0.2 * image.shape[0] * image.shape[1]:
            return image
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float32)
            rect = np.zeros((4, 2), dtype=np.float32)
            s = pts.sum(axis=1)
            rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
            d = np.diff(pts, axis=1)
            rect[1], rect[3] = pts[np.argmin(d)], pts[np.argmax(d)]
            w = int(max(np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[2] - rect[3])))
            h = int(max(np.linalg.norm(rect[3] - rect[0]), np.linalg.norm(rect[2] - rect[1])))
            dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(rect, dst)
            return cv2.warpPerspective(image, M, (w, h))
        return image

    def _crop_region(self, page, region_name):
        h, w = page.shape[:2]
        y1p, y2p, x1p, x2p = self.REGIONS[region_name]
        return page[int(y1p*h):int(y2p*h), int(x1p*w):int(x2p*w)]

    def _to_tensor(self, crop_bgr):
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(crop_rgb)
        return self.transform(pil).unsqueeze(0).to(self.device)

    def _classify(self, crop, model, class_names):
        tensor = self._to_tensor(crop)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)
            conf, idx = probs.max(1)
        return class_names[idx.item()], round(conf.item() * 100, 1)

    def _regress(self, crop, model, norm_min, norm_max):
        tensor = self._to_tensor(crop)
        with torch.no_grad():
            raw = model(tensor).item()
        return round(raw * (norm_max - norm_min) + norm_min, 1)

    def _count_asterisks(self, crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop.copy()
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if np.sum(binary > 0) / binary.size < 0.03:
            return 0, "none"
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = crop.shape[:2]
        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 200 or area > h * w * 0.10:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if max(bw, bh) / (min(bw, bh) + 1) > 1.8:
                continue
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0:
                continue
            solidity = area / hull_area
            if solidity > 0.65 or solidity < 0.2:
                continue
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0 or (perimeter ** 2 / (area + 1)) < 30:
                continue
            candidates.append(cnt)
        if len(candidates) > 1:
            areas = [cv2.contourArea(c) for c in candidates]
            median = sorted(areas)[len(areas)//2]
            candidates = [c for c, a in zip(candidates, areas) if median * 0.3 < a < median * 3.0]
        count = len(candidates)
        if count == 0: return 0, "none"
        elif count == 1: return 1, "suave"
        elif count == 2: return 2, "moderada"
        else: return count, "fuerte"

    def extract(self, image_path):
        if isinstance(image_path, np.ndarray):
            img = cv2.cvtColor(image_path, cv2.COLOR_RGB2BGR) if image_path.shape[2] == 3 else image_path
        else:
            img = cv2.imread(image_path)
        if img is None:
            return {"error": f"Cannot read image: {image_path}"}
        page = self._detect_page(img)
        nubes_pred, nubes_conf = self._classify(self._crop_region(page, 'nubes'), self.nubes_model, self.nubes_classes)
        olor_pred, olor_conf = self._classify(self._crop_region(page, 'olor'), self.olor_model, self.olor_classes)
        viento_pred, viento_conf = self._classify(self._crop_region(page, 'viento'), self.viento_model, self.viento_classes)
        lluvia_crop = self._crop_region(page, 'lluvia')
        lluvia_binary, lluvia_conf = self._classify(lluvia_crop, self.lluvia_model, self.lluvia_classes)
        if lluvia_binary == 'none':
            lluvia_pred = 'none'
        else:
            count, label = self._count_asterisks(lluvia_crop)
            lluvia_pred = label if count > 0 else 'suave'
        humidity = self._regress(self._crop_region(page, 'humidity_scale'), self.hum_model, self.hum_min, self.hum_max)
        temperature = self._regress(self._crop_region(page, 'temperature_scale'), self.temp_model, self.temp_min, self.temp_max)
        return {
            "nubes": nubes_pred, "nubes_confidence": nubes_conf,
            "olor": olor_pred, "olor_confidence": olor_conf,
            "lluvia": lluvia_pred, "lluvia_confidence": lluvia_conf,
            "viento": viento_pred, "viento_confidence": viento_conf,
            "humidity_percent": round(humidity),
            "temperature_celsius": round(temperature),
        }

    def extract_batch(self, image_dir):
        results = []
        for fname in sorted(os.listdir(image_dir)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                result = self.extract(os.path.join(image_dir, fname))
                result['image'] = fname
                results.append(result)
        return results

    def crop_descripcion(self, image_path):
        if isinstance(image_path, np.ndarray):
            img = cv2.cvtColor(image_path, cv2.COLOR_RGB2BGR) if image_path.shape[2] == 3 else image_path
        else:
            img = cv2.imread(image_path)
        if img is None:
            return None
        page = self._detect_page(img)
        crop = self._crop_region(page, 'descripcion')
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


# ===============================================================
# Simple public functions
# These are the only functions most people need. Model loading,
# cropping and tensor steps all stay inside the class above.
# ===============================================================

__all__ = ["extract", "extract_batch", "WeatherDiaryExtractor"]

# models folder sits next to this file by default
DEFAULT_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# the models are loaded once and reused for every call
_extractor = None


def _get_extractor(models_dir=None):
    global _extractor
    models_dir = models_dir or DEFAULT_MODELS_DIR
    # load again only if this is the first call or a new folder was given
    if _extractor is None or _extractor.models_dir != models_dir:
        _extractor = WeatherDiaryExtractor(models_dir)
    return _extractor


def extract(image, models_dir=None):
    """Read one diary page and return all fields as a dict.

    image: path to the page image, or an RGB numpy array
    models_dir: optional, folder with the 6 .pth files
    """
    return _get_extractor(models_dir).extract(image)


def _load_saved(save_to):
    # read results saved by an earlier run, so finished pages are skipped
    if save_to and os.path.exists(save_to):
        with open(save_to) as f:
            return {r["image"]: r for r in json.load(f)}
    return {}


def _save(save_to, done):
    # write to a temp file first, then swap, so a crash never breaks the saved file
    tmp = save_to + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sorted(done.values(), key=lambda r: r["image"]), f, indent=2, ensure_ascii=False)
    os.replace(tmp, save_to)


def extract_batch(folder, models_dir=None, save_to=None, limit=None):
    """Read every .png/.jpg page in a folder and return a list of dicts.

    save_to: optional JSON path. Results are saved after every page. If the
             file already exists, pages already in it are skipped, so running
             the same call again continues from where it stopped.
    limit:   optional, only do this many new pages in this run.

    One bad image does not stop the batch. Failed pages get an "error",
    are not saved, and are tried again on the next run.
    """
    extractor = _get_extractor(models_dir)
    pages = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    done = _load_saved(save_to)
    todo = [p for p in pages if p not in done]
    if limit:
        todo = todo[:limit]
    if save_to:
        print(f"{len(done)} pages already saved, {len(todo)} to do now")

    failed = []
    for fname in todo:
        try:
            result = extractor.extract(os.path.join(folder, fname))
        except Exception as e:
            result = {"error": str(e)}
        result["image"] = fname
        if "error" in result:
            failed.append(result)
            continue
        done[fname] = result
        if save_to:
            _save(save_to, done)

    return sorted(list(done.values()) + failed, key=lambda r: r["image"])


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python weather_diary.py <image_path> [models_dir]")
        sys.exit(1)
    models_dir = sys.argv[2] if len(sys.argv) > 2 else None
    print(json.dumps(extract(sys.argv[1], models_dir), indent=2))
