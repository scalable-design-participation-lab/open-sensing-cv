"""
Weather Diary Extraction Pipeline (HuggingFace Space Version)
Scalable Design Participation Lab | Northeastern University
Author: Jas Jain | Advisor: Prof. Carlos Sandoval Olascoaga

Deployed at: https://huggingface.co/spaces/jasjain10/weather-diary-extraction
6 ResNet-18 models (CPU) + Qwen2.5-VL-7B (ZeroGPU) for Spanish text extraction.
This file is a reference copy. The live version is on HuggingFace Spaces.
"""

# Fix Gradio 5.9.1 schema parsing bug
import gradio_client.utils as _gcu
_orig_json_schema = _gcu._json_schema_to_python_type
def _fixed_json_schema(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    try:
        return _orig_json_schema(schema, defs)
    except Exception:
        return "Any"
_gcu._json_schema_to_python_type = _fixed_json_schema
_orig_get_type = _gcu.get_type
def _fixed_get_type(schema):
    if isinstance(schema, bool):
        return "Any"
    try:
        return _orig_get_type(schema)
    except Exception:
        return "Any"
_gcu.get_type = _fixed_get_type

import os
import cv2
import torch
import spaces
import torch.nn as nn
import numpy as np
import gradio as gr
from torchvision import models, transforms
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

MODELS_DIR = "./models"
DEVICE = torch.device("cpu")


class WeatherDiaryExtractor:
    REGIONS = {
        "nubes":             (0.28, 0.50, 0.03, 0.35),
        "olor":              (0.28, 0.55, 0.65, 0.97),
        "lluvia":            (0.45, 0.58, 0.03, 0.30),
        "viento":            (0.55, 0.72, 0.03, 0.35),
        "humidity_scale":    (0.02, 0.25, 0.03, 0.48),
        "temperature_scale": (0.02, 0.25, 0.48, 0.97),
    }

    def __init__(self, models_dir):
        self.device = DEVICE
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.models_dir = models_dir
        self._load_models()

    def _load_classification_model(self, filename):
        path = os.path.join(self.models_dir, filename)
        data = torch.load(path, map_location="cpu", weights_only=False)
        class_names = data["class_names"]
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(512, len(class_names))
        model.load_state_dict(data["model_state"])
        model = model.to("cpu").eval()
        return model, class_names

    def _load_regression_model(self, filename):
        path = os.path.join(self.models_dir, filename)
        data = torch.load(path, map_location="cpu", weights_only=False)
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(512, 1)
        model.load_state_dict(data["state_dict"])
        model = model.to("cpu").eval()
        return model, data["norm_min"], data["norm_max"]

    def _load_models(self):
        self.nubes_model, self.nubes_classes = self._load_classification_model("nubes_resnet18.pth")
        self.olor_model, self.olor_classes = self._load_classification_model("olor_resnet18.pth")
        self.lluvia_model, self.lluvia_classes = self._load_classification_model("lluvia_binary_resnet18.pth")
        self.viento_model, self.viento_classes = self._load_classification_model("viento_resnet18.pth")
        self.hum_model, self.hum_min, self.hum_max = self._load_regression_model("humidity_resnet18.pth")
        self.temp_model, self.temp_min, self.temp_max = self._load_regression_model("temperature_resnet18.pth")
        print(f"6 ResNet-18 models loaded on CPU")

    def _crop_region(self, page, region_name):
        h, w = page.shape[:2]
        y1p, y2p, x1p, x2p = self.REGIONS[region_name]
        return page[int(y1p * h):int(y2p * h), int(x1p * w):int(x2p * w)]

    def _to_tensor(self, crop_bgr):
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(crop_rgb)
        return self.transform(pil).unsqueeze(0)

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
            median = sorted(areas)[len(areas) // 2]
            candidates = [c for c, a in zip(candidates, areas) if median * 0.3 < a < median * 3.0]
        count = len(candidates)
        if count == 0: return 0, "none"
        elif count == 1: return 1, "suave"
        elif count == 2: return 2, "moderada"
        else: return count, "fuerte"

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
            ww = int(max(np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[2] - rect[3])))
            hh = int(max(np.linalg.norm(rect[3] - rect[0]), np.linalg.norm(rect[2] - rect[1])))
            dst = np.array([[0, 0], [ww, 0], [ww, hh], [0, hh]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(rect, dst)
            return cv2.warpPerspective(image, M, (ww, hh))
        return image

    def _draw_regions(self, page):
        vis = page.copy()
        h, w = vis.shape[:2]
        colors = {
            "nubes": (255, 100, 100), "olor": (100, 255, 100),
            "lluvia": (100, 100, 255), "viento": (255, 255, 100),
            "humidity_scale": (255, 100, 255), "temperature_scale": (100, 255, 255),
        }
        for name, (y1p, y2p, x1p, x2p) in self.REGIONS.items():
            pt1 = (int(x1p * w), int(y1p * h))
            pt2 = (int(x2p * w), int(y2p * h))
            color = colors.get(name, (200, 200, 200))
            cv2.rectangle(vis, pt1, pt2, color, 3)
            cv2.putText(vis, name.upper(), (pt1[0] + 5, pt1[1] + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return vis

    def extract(self, image_input):
        if isinstance(image_input, np.ndarray):
            img = cv2.cvtColor(image_input, cv2.COLOR_RGB2BGR) if image_input.shape[2] == 3 else image_input
        elif isinstance(image_input, str):
            img = cv2.imread(image_input)
        else:
            img = cv2.imread(str(image_input))
        if img is None:
            return None, {}, None
        page = self._detect_page(img)
        nubes_pred, nubes_conf = self._classify(self._crop_region(page, "nubes"), self.nubes_model, self.nubes_classes)
        olor_pred, olor_conf = self._classify(self._crop_region(page, "olor"), self.olor_model, self.olor_classes)
        viento_pred, viento_conf = self._classify(self._crop_region(page, "viento"), self.viento_model, self.viento_classes)
        lluvia_crop = self._crop_region(page, "lluvia")
        lluvia_binary, lluvia_conf = self._classify(lluvia_crop, self.lluvia_model, self.lluvia_classes)
        if lluvia_binary == "none":
            lluvia_pred = "none"
        else:
            asterisk_count, lluvia_pred = self._count_asterisks(lluvia_crop)
            if asterisk_count == 0:
                lluvia_pred = "suave"
        humidity = self._regress(self._crop_region(page, "humidity_scale"), self.hum_model, self.hum_min, self.hum_max)
        temperature = self._regress(self._crop_region(page, "temperature_scale"), self.temp_model, self.temp_min, self.temp_max)
        annotated = self._draw_regions(page)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w = page.shape[:2]
        desc_crop = page[int(0.74 * h):int(0.97 * h), int(0.01 * w):int(0.99 * w)]
        desc_crop_rgb = cv2.cvtColor(desc_crop, cv2.COLOR_BGR2RGB)
        desc_pil = Image.fromarray(desc_crop_rgb)
        results = {
            "nubes": nubes_pred, "nubes_conf": nubes_conf,
            "olor": olor_pred, "olor_conf": olor_conf,
            "lluvia": lluvia_pred, "lluvia_conf": lluvia_conf,
            "viento": viento_pred, "viento_conf": viento_conf,
            "humidity": humidity, "temperature": temperature,
        }
        return annotated_rgb, results, desc_pil


extractor = WeatherDiaryExtractor(MODELS_DIR)

print("Loading Qwen2.5-VL-7B-Instruct...")
vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-7B-Instruct",
    torch_dtype=torch.float16,
    device_map="cpu",
)
vlm_processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
print("VLM loaded")


@spaces.GPU(duration=30)
def run_vlm(desc_pil):
    vlm_model.to("cuda")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": desc_pil},
        {"type": "text", "text": (
            "Read only the handwritten Spanish text in this image. "
            "Write exactly what you see, nothing else. "
            "If the image is blank or has no handwritten text, respond with: BLANK"
        )},
    ]}]
    text_input = vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = vlm_processor(
        text=[text_input], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt"
    ).to("cuda")
    with torch.no_grad():
        ids = vlm_model.generate(**inputs, max_new_tokens=300)
    ids_trimmed = ids[:, inputs.input_ids.shape[1]:]
    text = vlm_processor.batch_decode(ids_trimmed, skip_special_tokens=True)[0].strip()
    vlm_model.to("cpu")
    torch.cuda.empty_cache()
    if len(text) < 5 or text == "BLANK":
        return "(blank page)"
    return text


def process_image(image):
    if image is None:
        return None, "Please upload an image."
    annotated_rgb, results, desc_pil = extractor.extract(image)
    if annotated_rgb is None:
        return None, "Error: could not read image."
    spanish_text = run_vlm(desc_pil)
    sep = "=" * 45
    output = (
        f"EXTRACTION RESULTS\n{sep}\n\n"
        f"  Nubes (Clouds):      {results['nubes']} ({results['nubes_conf']}%)\n"
        f"  Olor (Smell):        {results['olor']} ({results['olor_conf']}%)\n"
        f"  Lluvia (Rain):       {results['lluvia']} ({results['lluvia_conf']}%)\n"
        f"  Viento (Wind):       {results['viento']} ({results['viento_conf']}%)\n"
        f"  Humedad (Humidity):  {results['humidity']}%\n"
        f"  Temperatura:         {results['temperature']} C\n"
        f"\n{sep}\n"
        f"  DESCRIPCION:\n  {spanish_text}\n"
        f"{sep}\n\n"
        f"  Models: 6x ResNet-18 + Qwen2.5-VL-7B\n"
        f"  Pipeline: Scalable Design Participation Lab"
    )
    return annotated_rgb, output


with gr.Blocks(title="Weather Diary Extraction Pipeline") as demo:
    gr.Markdown("# Weather Diary Extraction Pipeline")
    gr.Markdown(
        "Upload a hand-drawn weather diary page to extract meteorological data.\n\n"
        "Scalable Design Participation Lab | Northeastern University | "
        "Author: Jas Jain | Advisor: Prof. Carlos Sandoval Olascoaga"
    )
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="numpy", label="Upload Diary Page")
            submit_btn = gr.Button("Extract", variant="primary")
        with gr.Column():
            output_image = gr.Image(label="Detected Regions")
            output_text = gr.Textbox(label="Extraction Results", lines=16)
    submit_btn.click(fn=process_image, inputs=input_image, outputs=[output_image, output_text])
    gr.Examples(
        examples=[["examples/page_001.png"], ["examples/page_002.png"]],
        inputs=input_image,
    )

demo.launch(show_error=True)
