"""
Weather Diary API Client
Scalable Design Participation Lab | Northeastern University

Simple usage (calls the HuggingFace Space, no models needed locally):

    from client import extract, extract_batch

    result = extract("page_001.png")                 # one page, one dict back
    results = extract_batch("diary_pages/", limit=10) # a whole folder

Output keys match weather_diary.extract(), plus "descripcion"
(the Spanish text read by Qwen2.5-VL-7B).
"""

import re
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
            # field lines come before DESCRIPCION, so stop checking them after it
            # (otherwise a student sentence like "Olor: fuerte" could overwrite olor)
            if ":" in line and "descripcion" not in parsed:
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


# ===============================================================
# Simple public functions
# These hide the request, polling and text parsing steps above and
# give back a clean dict with the same keys as weather_diary.extract().
# ===============================================================

__all__ = ["extract", "extract_batch", "WeatherDiaryAPI"]

# one client is made once and reused for every call
_api = None


def _get_api():
    global _api
    if _api is None:
        _api = WeatherDiaryAPI()
    return _api


def _label_and_conf(value):
    # "cumulus (78.7%)" gives ("cumulus", 78.7)
    m = re.match(r"^(.*?)\s*\(([\d.]+)%\)$", value or "")
    if m:
        return m.group(1).strip(), float(m.group(2))
    return (value or "").strip(), None


def _number(value):
    # "46.0%" or "31.0 C" gives 46 or 31
    m = re.search(r"-?[\d.]+", value or "")
    return round(float(m.group())) if m else None


def _clean(parsed):
    out = {}
    for field in ["nubes", "olor", "lluvia", "viento"]:
        label, conf = _label_and_conf(parsed.get(field))
        out[field] = label
        out[field + "_confidence"] = conf
    out["humidity_percent"] = _number(parsed.get("humidity"))
    out["temperature_celsius"] = _number(parsed.get("temperature"))
    # description is passed through exactly as the Space returns it
    out["descripcion"] = parsed.get("descripcion", "")
    return out


def extract(image_path):
    """Read one diary page through the HuggingFace Space and return a dict.

    If the call fails, the dict has "image" and "error" instead of fields.
    """
    api = _get_api()
    raw = api.extract(image_path)
    fname = os.path.basename(image_path)
    if raw.get("status") != "success":
        return {"image": fname, "error": raw.get("error", "unknown error")}
    parsed = api.parse(raw)
    if not parsed:
        return {"image": fname, "error": "Could not parse the response"}
    result = _clean(parsed)
    result["image"] = fname
    return result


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


def extract_batch(folder, limit=None, save_to=None, stop_after_failures=3):
    """Read every .png/.jpg page in a folder through the Space and return a list of dicts.

    limit:   optional, only do this many new pages in this run
             (the free GPU quota is about 10 pages a day)
    save_to: optional JSON path. Results are saved after every page. If the
             file already exists, pages already in it are skipped, so running
             the same call again (even another day) continues from where it stopped.
    stop_after_failures: stop early after this many failures in a row, which
             usually means the daily GPU quota is used up or the Space is down.

    Failed pages get an "error", are not saved, and are tried again on the next run.
    """
    pages = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith((".png", ".jpg", ".jpeg")))
    done = _load_saved(save_to)
    todo = [p for p in pages if p not in done]
    if limit:
        todo = todo[:limit]
    print(f"{len(done)} pages already saved, {len(todo)} to do now")

    failed = []
    in_a_row = 0
    for i, fname in enumerate(todo):
        start = time.time()
        result = extract(os.path.join(folder, fname))
        secs = round(time.time() - start, 1)

        if "error" in result:
            failed.append(result)
            in_a_row += 1
            print(f"  [{i+1}/{len(todo)}] {fname}: failed after {secs}s ({result['error']})")
            if in_a_row >= stop_after_failures:
                print(f"Stopped after {in_a_row} failures in a row (quota used up or Space down). "
                      f"Run again later to continue.")
                break
            continue

        in_a_row = 0
        done[fname] = result
        if save_to:
            _save(save_to, done)
        print(f"  [{i+1}/{len(todo)}] {fname}: ok in {secs}s")

    left = len([p for p in pages if p not in done])
    print(f"Saved: {len(done)} of {len(pages)} pages. Left for next run: {left}")
    return sorted(list(done.values()) + failed, key=lambda r: r["image"])


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print(json.dumps(extract(sys.argv[1]), indent=2, ensure_ascii=False))
    else:
        print("Usage: python client.py <image_path>")
