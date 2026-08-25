"""
Weather Diary Extraction Pipeline
Scalable Design Participation Lab | Northeastern University
Author: Jas Jain | Advisor: Prof. Carlos Sandoval Olascoaga

Usage:
    from weather_diary import WeatherDiaryExtractor
    
    extractor = WeatherDiaryExtractor(models_dir='path/to/models')
    result = extractor.extract('diary_page.jpg')
    print(result)
"""

import os
import re
import cv2
import json
import torch
import tempfile
import numpy as np
import torch.nn as nn
from torchvision import models, transforms

# PaddleOCR — use if available, skip if not
try:
    os.environ["FLAGS_enable_pir_api"] = "0"
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except Exception:
    PADDLE_AVAILABLE = False


class WeatherDiaryExtractor:

    REGIONS = {
        'nubes':  (0.28, 0.50, 0.03, 0.35),
        'olor':   (0.28, 0.55, 0.65, 0.97),
        'lluvia': (0.45, 0.58, 0.03, 0.30),
        'viento': (0.55, 0.72, 0.03, 0.35),
        'humidity_scale': (0.02, 0.25, 0.03, 0.48),
        'temperature_scale': (0.02, 0.25, 0.48, 0.97),
    }

    IMG_SIZE = 224

    def __init__(self, models_dir):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.models_dir = models_dir
        self._load_models()
        self.ocr = None
        if PADDLE_AVAILABLE:
            try:
                self.ocr = PaddleOCR(lang='es', use_angle_cls=True, show_log=False)
            except Exception:
                self.ocr = None

    def _load_classification_model(self, filename):
        path = os.path.join(self.models_dir, filename)
        data = torch.load(path, map_location=self.device, weights_only=False)
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(data['classes']))
        model.load_state_dict(data['model_state'])
        model = model.to(self.device)
        model.eval()
        i2c = {v: k for k, v in data['class_to_idx'].items()}
        return model, i2c

    def _load_regression_model(self, filename):
        path = os.path.join(self.models_dir, filename)
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        model.load_state_dict(torch.load(path, map_location=self.device, weights_only=False))
        model = model.to(self.device)
        model.eval()
        return model

    def _load_models(self):
        self.nubes_model, self.nubes_i2c = self._load_classification_model('nubes_wall_model_v3.pth')
        self.olor_model, self.olor_i2c = self._load_classification_model('olor_wall_model_v3.pth')
        self.lluvia_model, self.lluvia_i2c = self._load_classification_model('lluvia_binary_wall_model.pth')
        self.viento_model, self.viento_i2c = self._load_classification_model('viento_wall_model_v3.pth')
        self.humidity_model = self._load_regression_model('humidity_upper_scale.pth')
        self.temperature_model = self._load_regression_model('temperature_upper_scale.pth')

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
            rect[0] = pts[np.argmin(s)]
            rect[2] = pts[np.argmax(s)]
            d = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(d)]
            rect[3] = pts[np.argmax(d)]
            width = int(max(np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[2] - rect[3])))
            height = int(max(np.linalg.norm(rect[3] - rect[0]), np.linalg.norm(rect[2] - rect[1])))
            dst = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(rect, dst)
            return cv2.warpPerspective(image, M, (width, height))
        return image

    def _crop_region(self, page, region_name):
        h, w = page.shape[:2]
        y1p, y2p, x1p, x2p = self.REGIONS[region_name]
        return page[int(y1p*h):int(y2p*h), int(x1p*w):int(x2p*w)]

    def _classify(self, crop, model, i2c):
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_resized = cv2.resize(crop_rgb, (self.IMG_SIZE, self.IMG_SIZE))
        tensor = self.transform(crop_resized).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.softmax(outputs, dim=1)
            conf, pred = probs.max(1)
        return i2c[pred.item()], round(conf.item() * 100, 1)

    def _regress(self, crop, model, scale, round_to):
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_resized = cv2.resize(crop_rgb, (self.IMG_SIZE, self.IMG_SIZE))
        tensor = self.transform(crop_resized).unsqueeze(0).to(self.device)
        with torch.no_grad():
            raw = model(tensor).item() * scale
        return round(raw / round_to) * round_to

    def _count_asterisks(self, crop):
        if len(crop.shape) == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop.copy()
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink_ratio = np.sum(binary > 0) / binary.size
        if ink_ratio < 0.03:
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
            aspect = max(bw, bh) / (min(bw, bh) + 1)
            if aspect > 1.8 or bw > w * 0.25 or bh > h * 0.25:
                continue
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0:
                continue
            solidity = area / hull_area
            if solidity > 0.65 or solidity < 0.2:
                continue
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            complexity = perimeter * perimeter / (area + 1)
            if complexity < 30:
                continue
            candidates.append(cnt)
        if len(candidates) > 1:
            areas = [cv2.contourArea(c) for c in candidates]
            median = sorted(areas)[len(areas)//2]
            candidates = [c for c, a in zip(candidates, areas) if a > median * 0.3 and a < median * 3.0]
        count = len(candidates)
        if count == 0: return 0, "none"
        elif count == 1: return 1, "suave"
        elif count == 2: return 2, "moderada"
        else: return count, "fuerte"

    def _ocr_numbers(self, page):
        """Run PaddleOCR on full page and extract humidity and temperature numbers."""
        if self.ocr is None:
            return None, None
        
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            cv2.imwrite(tmp.name, page)
            result = self.ocr.ocr(tmp.name)
            os.remove(tmp.name)
        
        if not result or not result[0]:
            return None, None
        
        h, w = page.shape[:2]
        hum_val = None
        temp_val = None
        
        for line in result[0]:
            box = line[0]
            text = line[1][0]
            cx = (box[0][0] + box[2][0]) / 2 / w
            cy = (box[0][1] + box[2][1]) / 2 / h
            text_lower = text.lower()
            numbers = re.findall(r'\d+\.?\d*', text)
            
            for num_str in numbers:
                try:
                    val = float(num_str)
                except:
                    continue
                if ('humedad' in text_lower or 'hum' in text_lower) and 0 < val <= 100:
                    hum_val = val
                elif ('temp' in text_lower) and 0 < val <= 50:
                    temp_val = val
                elif 0.60 < cy < 0.78 and cx < 0.50 and 0 < val <= 100 and not hum_val:
                    hum_val = val
                elif 0.60 < cy < 0.78 and cx > 0.50 and 0 < val <= 50 and not temp_val:
                    temp_val = val
        
        return hum_val, temp_val

    def extract(self, image_path):
        """
        Extract all meteorological data from a diary page image.
        
        Args:
            image_path: path to diary page image (jpg, png), or numpy array (RGB)
        
        Returns:
            dict with all extracted fields
        """
        if isinstance(image_path, np.ndarray):
            if len(image_path.shape) == 3 and image_path.shape[2] == 3:
                img = cv2.cvtColor(image_path, cv2.COLOR_RGB2BGR)
            else:
                img = image_path
        else:
            img = cv2.imread(image_path)
        
        if img is None:
            return {"error": f"Cannot read image: {image_path}"}
        
        page = self._detect_page(img)
        
        # Classification
        nubes_pred, nubes_conf = self._classify(self._crop_region(page, 'nubes'), self.nubes_model, self.nubes_i2c)
        olor_pred, olor_conf = self._classify(self._crop_region(page, 'olor'), self.olor_model, self.olor_i2c)
        viento_pred, viento_conf = self._classify(self._crop_region(page, 'viento'), self.viento_model, self.viento_i2c)
        
        # LLUVIA two-stage
        lluvia_crop = self._crop_region(page, 'lluvia')
        lluvia_binary, lluvia_conf = self._classify(lluvia_crop, self.lluvia_model, self.lluvia_i2c)
        if lluvia_binary == 'none':
            lluvia_pred = 'none'
        else:
            count, label = self._count_asterisks(lluvia_crop)
            lluvia_pred = label if count > 0 else 'suave'
        
        # Regression
        hum_reg = self._regress(self._crop_region(page, 'humidity_scale'), self.humidity_model, 100, 5)
        temp_reg = self._regress(self._crop_region(page, 'temperature_scale'), self.temperature_model, 50, 1)
        
        # Hybrid: OCR + regression cross-check
        hum_ocr, temp_ocr = self._ocr_numbers(page)
        
        # Humidity: trust OCR if it agrees with regression, otherwise use regression
        if hum_ocr and 0 < hum_ocr <= 100:
            if abs(hum_ocr - hum_reg) > 20:
                humidity = hum_reg
                hum_source = "regression"
            else:
                humidity = hum_ocr
                hum_source = "ocr"
        else:
            humidity = hum_reg
            hum_source = "regression"
        
        # Temperature: same logic
        if temp_ocr and 0 < temp_ocr <= 50:
            if abs(temp_ocr - temp_reg) > 10:
                temperature = temp_reg
                temp_source = "regression"
            else:
                temperature = temp_ocr
                temp_source = "ocr"
        else:
            temperature = temp_reg
            temp_source = "regression"
        
        return {
            "nubes": nubes_pred,
            "nubes_confidence": nubes_conf,
            "olor": olor_pred,
            "olor_confidence": olor_conf,
            "lluvia": lluvia_pred,
            "lluvia_confidence": lluvia_conf,
            "viento": viento_pred,
            "viento_confidence": viento_conf,
            "humidity_percent": int(humidity),
            "humidity_source": hum_source,
            "temperature_celsius": int(temperature),
            "temperature_source": temp_source,
        }

    def extract_batch(self, image_dir):
        """Extract from all images in a directory."""
        results = []
        for fname in sorted(os.listdir(image_dir)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                fpath = os.path.join(image_dir, fname)
                result = self.extract(fpath)
                result['image'] = fname
                results.append(result)
        return results

    def extract_wall_photo(self, wall_image_path):
        """Extract individual pages from a wall photo, then extract data from each."""
        img = cv2.imread(wall_image_path)
        if img is None:
            return {"error": f"Cannot read image: {wall_image_path}"}
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 30, 100)
        kernel = np.ones((5, 5), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=3)
        edges = cv2.erode(edges, kernel, iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        pages = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 200000:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect = h / w
                if 1.2 < aspect < 1.9 and w > 500 and h > 800:
                    pages.append(img[y:y+h, x:x+w])
        
        results = []
        for i, page_img in enumerate(pages):
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                cv2.imwrite(tmp.name, page_img)
                result = self.extract(tmp.name)
                result['wall_page_index'] = i + 1
                results.append(result)
                os.remove(tmp.name)
        
        return results


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python weather_diary.py <models_dir> <image_path>")
        sys.exit(1)
    
    models_dir = sys.argv[1]
    image_path = sys.argv[2]
    
    extractor = WeatherDiaryExtractor(models_dir)
    result = extractor.extract(image_path)
    print(json.dumps(result, indent=2))
