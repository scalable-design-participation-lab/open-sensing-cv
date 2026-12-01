"""
Weather Diary API Client
Scalable Design Participation Lab | Northeastern University

Usage:
    from client import WeatherDiaryAPI

    api = WeatherDiaryAPI()
    result = api.extract("page_001.png")
    print(api.parse(result))
"""

import requests
import base64
import json
import time
import os


class WeatherDiaryAPI:

    BASE_URL = "https://jasjain10-weather-diary-extraction.hf.space"
    ENDPOINT = "/gradio_api/call/process_image"

    def __init__(self, timeout=180):
        self.timeout = timeout
        self.session = requests.Session()

    def wake_up(self):
        """Wake up the Space if it is sleeping."""
        for attempt in range(5):
            try:
                r = self.session.get(self.BASE_URL, timeout=60)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(30)
        return False

    def extract(self, image_path, retries=1):
        """Extract all fields from a single diary page image."""
        fname = os.path.basename(image_path)
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()

        for attempt in range(retries + 1):
            try:
                resp = self.session.post(
                    f"{self.BASE_URL}{self.ENDPOINT}",
                    json={"data": [{"url": f"data:image/png;base64,{img_b64}",
                                    "orig_name": fname, "mime_type": "image/png",
                                    "is_stream": False, "meta": {}}]},
                    timeout=self.timeout
                )
                event_id = resp.json().get("event_id")

                result_resp = self.session.get(
                    f"{self.BASE_URL}{self.ENDPOINT}/{event_id}",
                    stream=True, timeout=self.timeout
                )

                last_data = None
                for line in result_resp.iter_lines():
                    decoded = line.decode()
                    if decoded.startswith("data: "):
                        try:
                            last_data = json.loads(decoded[6:])
                        except Exception:
                            pass

                if last_data and isinstance(last_data, list) and len(last_data) > 1:
                    return {"image": fname, "results_text": last_data[1], "status": "success"}

                return {"image": fname, "status": "failed", "error": "Empty response"}

            except Exception as e:
                if attempt < retries:
                    time.sleep(10)
                else:
                    return {"image": fname, "status": "failed", "error": str(e)[:100]}

    def extract_batch(self, image_dir, limit=None):
        """Extract from all diary page images in a directory."""
        pages = sorted([f for f in os.listdir(image_dir)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if limit:
            pages = pages[:limit]

        results = []
        for i, fname in enumerate(pages):
            start = time.time()
            result = self.extract(os.path.join(image_dir, fname))
            result["time_seconds"] = round(time.time() - start, 1)
            results.append(result)
            print(f"  [{i+1}/{len(pages)}] {fname}: {result['time_seconds']}s ({result['status']})")
        return results

    def parse(self, result):
        """Parse the text output into a structured dict."""
        text = result.get("results_text", "")
        if not text:
            return None
        parsed = {}
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if ":" in line:
                if "Nubes" in line:
                    parsed["nubes"] = line.split(":")[1].strip()
                elif "Olor" in line:
                    parsed["olor"] = line.split(":")[1].strip()
                elif "Lluvia" in line:
                    parsed["lluvia"] = line.split(":")[1].strip()
                elif "Viento" in line:
                    parsed["viento"] = line.split(":")[1].strip()
                elif "Humedad" in line:
                    parsed["humidity"] = line.split(":")[1].strip()
                elif "Temperatura" in line:
                    parsed["temperature"] = line.split(":")[1].strip()
            if "DESCRIPCION" in line:
                desc_lines = []
                for j in range(i + 1, len(lines)):
                    if "====" in lines[j] or lines[j].strip() == "":
                        break
                    desc_lines.append(lines[j].strip())
                parsed["descripcion"] = " ".join(desc_lines).strip()
        return parsed


if __name__ == "__main__":
    import sys
    api = WeatherDiaryAPI()
    if len(sys.argv) > 1:
        result = api.extract(sys.argv[1])
        print(json.dumps(api.parse(result), indent=2, ensure_ascii=False))
    else:
        print("Usage: python client.py <image_path>")
