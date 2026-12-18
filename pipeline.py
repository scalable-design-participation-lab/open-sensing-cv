"""
Weather Diary Pipeline: production interface
Scalable Design Participation Lab | Northeastern University
Author: Jas Jain | Advisor: Prof. Carlos Sandoval Olascoaga

Usage:

    from pipeline import process_page, process_folder

    result = process_page("page_001.png")              # one page, one structured result
    results = process_folder("diary_pages/", limit=5)  # many pages, saved as they finish

Every result has the same structure: page, weather symbols, measurements and
the Spanish description. If a page does not complete, status and errors are added.
Processing details are kept in the saved file (result.to_dict(full=True)).

How it is built (each class has one job):
    Settings                 configuration in one place
    PageImage                loads and checks an image, makes its fingerprint (hash)
    LocalModelReader         symbols and numbers from the 6 local ResNet-18 models
    SpaceDescriptionReader   Spanish description from the HuggingFace Space
    PageResult               the fixed output format, turns itself into JSON
    ResultStore              saves results and finds them again by fingerprint
    Pipeline                 runs the steps above in order and handles failures
"""

import os
import json
import time
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

import cv2
import numpy as np

SCHEMA_VERSION = "1.0"
IMAGE_TYPES = (".png", ".jpg", ".jpeg")
HERE = os.path.dirname(os.path.abspath(__file__))


# ===============================================================
# Settings: all configuration in one place
# ===============================================================

@dataclass
class Settings:
    models_dir: str = os.path.join(HERE, "models")
    # results are saved here; set OPEN_SENSING_RESULTS_DIR to change it (for example a Drive folder)
    results_dir: str = field(default_factory=lambda: os.environ.get(
        "OPEN_SENSING_RESULTS_DIR", os.path.join(os.getcwd(), "pipeline_results")))
    space_url: str = "https://jasjain10-weather-diary-extraction.hf.space"
    space_timeout: int = 180
    space_retries: int = 1
    # in a folder run, stop after this many Space failures in a row (quota used up or Space down)
    stop_after_failures: int = 3


# ===============================================================
# PageImage: one diary page, loaded and checked
# ===============================================================

class PageImage:
    def __init__(self, path):
        self.path = str(path)
        self.name = os.path.basename(self.path)
        with open(self.path, "rb") as f:
            self.data = f.read()
        # the fingerprint depends on the image content, not the file name
        self.hash = hashlib.sha256(self.data).hexdigest()
        bgr = cv2.imdecode(np.frombuffer(self.data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("File is not a readable image")
        self.rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ===============================================================
# Readers: each one reads one part of the page
# ===============================================================

class ReaderError(Exception):
    """A reader could not read its part of the page."""


class Reader(ABC):
    name = "reader"

    @abstractmethod
    def read(self, page):
        """Read one PageImage and return a dict with this reader's part of the result."""


class LocalModelReader(Reader):
    """Symbols and numbers from the 6 ResNet-18 models, run locally."""
    name = "local_resnet18"

    def __init__(self, models_dir):
        self.models_dir = models_dir
        self._extractor = None   # models load on first use, then stay loaded

    def read(self, page):
        if self._extractor is None:
            from weather_diary import WeatherDiaryExtractor
            self._extractor = WeatherDiaryExtractor(self.models_dir)
        raw = self._extractor.extract(page.rgb)
        if "error" in raw:
            raise ReaderError(raw["error"])
        return {
            "weather": {f: {"value": raw[f], "confidence": raw[f + "_confidence"]}
                        for f in ["nubes", "olor", "lluvia", "viento"]},
            "measurements": {"humidity_percent": raw["humidity_percent"],
                             "temperature_celsius": raw["temperature_celsius"]},
        }


class SpaceDescriptionReader(Reader):
    """Spanish description from the HuggingFace Space (Qwen2.5-VL-7B on a GPU)."""
    name = "huggingface_space"

    PAUSE_SECONDS = 300   # if the Space is down, skip it for 5 minutes instead of waiting on every page

    def __init__(self, url, timeout, retries):
        from client import WeatherDiaryAPI
        self.api = WeatherDiaryAPI(timeout=timeout)
        self.api.BASE_URL = url
        self.retries = retries
        self._awake = False
        self._skip_until = 0

    def read(self, page):
        if time.time() < self._skip_until:
            raise ReaderError("Space unavailable a moment ago, skipped (try again later)")
        if not self._awake:
            if not self.api.wake_up():
                self._skip_until = time.time() + self.PAUSE_SECONDS
                raise ReaderError("HuggingFace Space did not wake up")
            self._awake = True
        raw = self.api.extract(page.path, retries=self.retries)
        if raw.get("status") != "success":
            self._awake = False   # check the Space again before the next call
            raise ReaderError(f"Space call failed: {raw.get('error', 'unknown error')}")
        parsed = self.api.parse(raw) or {}
        if "descripcion" not in parsed:
            raise ReaderError("Space response had no description")
        return {"description": parsed["descripcion"]}


# ===============================================================
# PageResult: the fixed output format
# ===============================================================

@dataclass
class PageResult:
    page: str
    status: str = "failed"          # complete, partial or failed
    weather: dict = None
    measurements: dict = None
    description: str = None
    errors: list = field(default_factory=list)
    processing: dict = field(default_factory=dict)
    image_hash: str = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self, full=False):
        """The result as a dict.

        By default only what a user needs: page, weather, measurements, description.
        status and errors are added only when the page did not complete.
        full=True gives everything, including processing details (used for saving).
        """
        if full:
            return asdict(self)
        out = {
            "page": self.page,
            "weather": {k: v["value"] for k, v in self.weather.items()} if self.weather else None,
            "measurements": self.measurements,
            "description": self.description,
        }
        if self.status != "complete":
            out["status"] = self.status
            out["errors"] = self.errors
        return out

    def to_json(self, full=False, indent=2):
        return json.dumps(self.to_dict(full), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def __repr__(self):
        # notebooks print the result as clean JSON
        return self.to_json()


# ===============================================================
# ResultStore: saves results, one JSON file per image fingerprint
# ===============================================================

class ResultStore:
    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def _path(self, image_hash):
        return os.path.join(self.folder, image_hash + ".json")

    def get(self, image_hash):
        path = self._path(image_hash)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return PageResult.from_dict(json.load(f))

    def save(self, result):
        # write a temp file first, then swap it in, so a crash never leaves a broken file
        path = self._path(result.image_hash)
        with open(path + ".tmp", "w") as f:
            f.write(result.to_json(full=True))
        os.replace(path + ".tmp", path)


# ===============================================================
# Pipeline: runs everything in order and never crashes on a bad page
# ===============================================================

class Pipeline:
    def __init__(self, local_reader, description_reader, store, settings):
        self.local_reader = local_reader
        self.description_reader = description_reader
        self.store = store
        self.settings = settings

    def process_page(self, path):
        start = time.time()
        result = PageResult(page=os.path.basename(str(path)))

        # 1. load and check the image
        try:
            page = PageImage(path)
        except FileNotFoundError:
            result.errors.append(f"File not found: {path}")
            return self._finish(result, start, cached=False)
        except (ValueError, OSError) as e:
            result.errors.append(f"Could not open image: {e}")
            return self._finish(result, start, cached=False)
        result.image_hash = page.hash

        # 2. already done before? return the saved result (no models, no quota)
        saved = self.store.get(page.hash)
        if saved is not None:
            saved.page = page.name
            saved.processing["cached"] = True
            return saved

        # 3. symbols and numbers (if this fails, the page has failed)
        try:
            result.__dict__.update(self.local_reader.read(page))
        except Exception as e:
            result.errors.append(f"{self.local_reader.name}: {e}")
            return self._finish(result, start, cached=False)

        # 4. Spanish description (if this fails, the page is partial, not failed)
        try:
            result.__dict__.update(self.description_reader.read(page))
            result.status = "complete"
        except Exception as e:
            result.status = "partial"
            result.errors.append(f"{self.description_reader.name}: {e}")

        result = self._finish(result, start, cached=False)
        # only complete results are saved, so partial pages are tried again next time
        if result.status == "complete":
            self.store.save(result)
        return result

    def process_folder(self, folder, limit=None):
        pages = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_TYPES))
        results, new_pages, failures_in_a_row = [], 0, 0

        for i, name in enumerate(pages, 1):
            result = self.process_page(os.path.join(folder, name))
            results.append(result)
            cached = result.processing.get("cached", False)
            print(f"  [{i}/{len(pages)}] {name}: {result.status}{' (saved earlier)' if cached else ''}")

            if not cached:
                new_pages += 1
                failures_in_a_row = failures_in_a_row + 1 if result.status != "complete" else 0
            if failures_in_a_row >= self.settings.stop_after_failures:
                print(f"Stopped: {failures_in_a_row} pages in a row did not complete "
                      f"(Space quota used up or Space down). Run again later to continue.")
                break
            if limit and new_pages >= limit:
                break

        done = sum(r.status == "complete" for r in results)
        print(f"Done: {done} complete, {len(results) - done} not complete, {len(pages) - len(results)} not started")
        return results

    def _finish(self, result, start, cached):
        result.processing = {
            "seconds": round(time.time() - start, 1),
            "processed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "sources": {"weather": self.local_reader.name,
                        "measurements": self.local_reader.name,
                        "description": self.description_reader.name},
            "cached": cached,
        }
        return result


def build_pipeline(settings=None):
    """Build a Pipeline with its parts. Pass Settings to change any configuration."""
    settings = settings or Settings()
    return Pipeline(
        local_reader=LocalModelReader(settings.models_dir),
        description_reader=SpaceDescriptionReader(settings.space_url, settings.space_timeout, settings.space_retries),
        store=ResultStore(settings.results_dir),
        settings=settings,
    )


# ===============================================================
# Public interface: the only two functions most people need
# ===============================================================

_default = None


def _pipeline():
    global _default
    if _default is None:
        _default = build_pipeline()
    return _default


def process_page(path):
    """Read one diary page and return its structured result (PageResult)."""
    return _pipeline().process_page(path)


def process_folder(folder, limit=None):
    """Read every page in a folder. limit = how many new pages to do in this run."""
    return _pipeline().process_folder(folder, limit)


__all__ = ["process_page", "process_folder", "build_pipeline", "Settings", "PageResult"]
