"""FastAPI backend for real-time ASL inference and sentence management."""

from __future__ import annotations

import base64
import importlib
import json
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

try:
    import cv2
except Exception:  # pylint: disable=broad-except
    cv2 = None

try:
    import numpy as np
except Exception:  # pylint: disable=broad-except
    np = None

try:
    import pyttsx3
except Exception:  # pylint: disable=broad-except
    pyttsx3 = None

tf = None

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

NumpyASLModel = None

LOGGER = logging.getLogger("asl_backend")


class PredictRequest(BaseModel):
    image: Optional[str] = Field(default=None, description="Base64 image or data URL.")
    features: Optional[list[float]] = Field(default=None, description="Normalized 63-value hand landmark vector.")


class PredictResponse(BaseModel):
    hand_detected: bool
    top_letter: Optional[str] = None
    predicted_letter: Optional[str] = None
    confidence: float = 0.0


class SentenceActionRequest(BaseModel):
    session_id: str = "default"
    action: Literal["append", "space", "backspace", "clear", "speak"]
    letter: Optional[str] = None


class SentenceResponse(BaseModel):
    session_id: str
    sentence: str
    spoken: bool = False


class SentenceStore:
    def __init__(self) -> None:
        self._state: Dict[str, str] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> str:
        with self._lock:
            return self._state.get(session_id, "")

    def apply_action(self, session_id: str, action: str, letter: Optional[str]) -> str:
        with self._lock:
            sentence = self._state.get(session_id, "")
            if action == "append":
                if not letter:
                    raise ValueError("Action 'append' requires a letter.")
                sentence += letter.upper()[0]
            elif action == "space":
                sentence += " "
            elif action == "backspace":
                sentence = sentence[:-1]
            elif action == "clear":
                sentence = ""
            self._state[session_id] = sentence
            return sentence


class TTSService:
    def __init__(self) -> None:
        self._engine = None
        self._lock = threading.Lock()
        self.enabled = False
        if pyttsx3 is None:
            LOGGER.warning("TTS unavailable: pyttsx3 is not installed.")
            return
        try:
            self._engine = pyttsx3.init()
            self.enabled = True
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.warning("TTS unavailable: %s", exc)

    def speak_async(self, text: str) -> bool:
        if not self.enabled or not text.strip():
            return False
        threading.Thread(target=self._speak, args=(text,), daemon=True).start()
        return True

    def _speak(self, text: str) -> None:
        with self._lock:
            try:
                self._engine.say(text)
                self._engine.runAndWait()
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.error("TTS playback failed: %s", exc)


class ModelService:
    def __init__(self, model_path: Path, labels_path: Path, min_confidence: float) -> None:
        self.model_path = model_path
        self.labels_path = labels_path
        self.min_confidence = min_confidence
        self.model: Optional[Any] = None
        self.labels: list[str] = []
        self._lock = threading.Lock()

    def load(self) -> None:
        global tf, NumpyASLModel

        if os.getenv("ASL_DISABLE_MODEL", "").lower() in {"1", "true", "yes"}:
            LOGGER.warning("Model loading disabled by ASL_DISABLE_MODEL.")
            return

        if not self.model_path.exists():
            LOGGER.warning("Model file not found: %s", self.model_path)
            return
        if not self.labels_path.exists():
            LOGGER.warning("Labels file not found: %s", self.labels_path)
            return

        labels_raw = json.loads(self.labels_path.read_text(encoding="utf-8"))
        if not isinstance(labels_raw, list) or not labels_raw:
            raise ValueError("labels.json must contain a non-empty list.")
        self.labels = [str(item) for item in labels_raw]

        if NumpyASLModel is None:
            try:
                model_module = importlib.import_module("utils.numpy_model")
                NumpyASLModel = getattr(model_module, "NumpyASLModel", None)
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning("NumPy inference backend unavailable: %s", exc)

        if NumpyASLModel is not None:
            self.model = NumpyASLModel.load(self.model_path)
            LOGGER.info("Model loaded with NumPy backend and %d labels.", len(self.labels))
            return

        if tf is None:
            try:
                tf = importlib.import_module("tensorflow")
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning("TensorFlow fallback unavailable. Model service disabled: %s", exc)
                return

        self.model = tf.keras.models.load_model(self.model_path)
        LOGGER.info("Model loaded with TensorFlow backend and %d labels.", len(self.labels))

    def unload(self) -> None:
        return None

    @property
    def ready(self) -> bool:
        return bool(self.model is not None and self.labels)

    def predict_features(self, features: Any) -> PredictResponse:
        if not self.ready:
            raise RuntimeError("Model service is not ready.")

        if np is None:
            raise RuntimeError("NumPy is not installed.")

        feature_array = np.asarray(features, dtype=np.float32)
        if feature_array.ndim != 1 or feature_array.shape[0] != 63:
            raise ValueError("Expected 63 normalized landmark values.")

        with self._lock:
            if hasattr(self.model, "predict"):
                try:
                    probs = self.model.predict(feature_array[np.newaxis, ...], verbose=0)[0]
                except TypeError:
                    probs = self.model.predict(feature_array[np.newaxis, ...])[0]
            else:
                raise RuntimeError("Loaded model does not provide a predict method.")

        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        top_letter = self.labels[top_idx]
        predicted_letter = top_letter if confidence >= self.min_confidence else None

        return PredictResponse(
            hand_detected=True,
            top_letter=top_letter,
            predicted_letter=predicted_letter,
            confidence=confidence,
        )


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

model_path = ROOT_DIR / "models" / "asl_model.h5"
labels_path = ROOT_DIR / "models" / "labels.json"
frontend_path = ROOT_DIR / "frontend" / "index.html"
min_confidence = float(os.getenv("ASL_MIN_CONFIDENCE", "0.60"))

app = FastAPI(
    title="Real-Time ASL Recognition API",
    description="FastAPI backend for American Sign Language alphabet recognition.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_service = ModelService(model_path=model_path, labels_path=labels_path, min_confidence=min_confidence)
sentence_store = SentenceStore()
tts_service = TTSService()


@app.on_event("startup")
def startup_event() -> None:
    model_service.load()
    if not model_service.ready:
        LOGGER.warning(
            "Prediction endpoint is unavailable. Verify model artifacts and inference dependencies at %s and %s.",
            model_path,
            labels_path,
        )


@app.on_event("shutdown")
def shutdown_event() -> None:
    model_service.unload()


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    if not frontend_path.exists():
        raise HTTPException(status_code=404, detail="Frontend file not found.")
    return FileResponse(frontend_path)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_ready": model_service.ready,
        "tts_enabled": tts_service.enabled,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    if not model_service.ready:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Verify the saved model artifacts and runtime dependencies.",
        )

    try:
        if request.features is not None:
            return model_service.predict_features(request.features)

        if request.image:
            raise HTTPException(
                status_code=400,
                detail="Server-side image landmark extraction is unavailable on this machine. Send normalized landmark features instead.",
            )

        raise HTTPException(status_code=400, detail="Request must include either 'features' or 'image'.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed due to server error.") from exc


@app.get("/sentence/{session_id}", response_model=SentenceResponse)
def get_sentence(session_id: str) -> SentenceResponse:
    sentence = sentence_store.get(session_id)
    return SentenceResponse(session_id=session_id, sentence=sentence, spoken=False)


@app.post("/sentence/action", response_model=SentenceResponse)
def sentence_action(request: SentenceActionRequest) -> SentenceResponse:
    if request.action == "speak":
        text = sentence_store.get(request.session_id)
        spoken = tts_service.speak_async(text)
        return SentenceResponse(session_id=request.session_id, sentence=text, spoken=spoken)

    try:
        sentence = sentence_store.apply_action(
            session_id=request.session_id,
            action=request.action,
            letter=request.letter,
        )
        return SentenceResponse(session_id=request.session_id, sentence=sentence, spoken=False)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
