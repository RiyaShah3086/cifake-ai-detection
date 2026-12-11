"""
app/app.py
FastAPI backend for CIFAKE AI-generated vs. Real image detection using ResNet-18.
"""

from __future__ import annotations

import io
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

# Ensure workspace root is importable regardless of working directory
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.models import get_resnet18  # noqa: E402

logger = logging.getLogger("cifake.app")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
MODEL_PATH = BASE_DIR / "saved_models" / "resnet18_cifake.pth"

# Matches torchvision.datasets.ImageFolder alphabetical sorting on data/raw/{train,test}/{FAKE,REAL}
# used in train_resnet18.py and notebooks/03_resnet18_training.
CLASS_NAMES = ("FAKE", "REAL")
CLASS_MAPPING = {0: "FAKE", 1: "REAL"}

# Exact test/inference preprocessing from train_resnet18.py
TRANSFORM_TEST = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Handle raw state_dict or wrapped checkpoint dicts cleanly."""
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            return checkpoint["state_dict"]
        if "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
            return checkpoint["model_state_dict"]
    return checkpoint


def load_model_state(app: FastAPI) -> None:
    """Load ResNet-18 checkpoint once at startup if present; otherwise enter fallback mode."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    app.state.device = device
    app.state.model = None
    app.state.checkpoint_loaded = False
    app.state.load_error = None

    if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size == 0:
        logger.warning(
            "Checkpoint not found at %s. Starting in demo/fallback mode.", MODEL_PATH
        )
        return

    try:
        model = get_resnet18(num_classes=2, pretrained=False)
        try:
            checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(MODEL_PATH, map_location=device)

        state_dict = _extract_state_dict(checkpoint)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        app.state.model = model
        app.state.checkpoint_loaded = True
        logger.info("Loaded ResNet-18 checkpoint from %s on %s", MODEL_PATH, device)
    except Exception as exc:  # pragma: no cover - defensive startup guard
        app.state.model = None
        app.state.checkpoint_loaded = False
        app.state.load_error = str(exc)
        logger.exception("Failed to load checkpoint %s; falling back to demo mode.", MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model_state(app)
    yield


app = FastAPI(
    title="CIFAKE ResNet-18 Detector",
    description="Detect AI-generated (FAKE) vs. real (REAL) images using ResNet-18 trained on CIFAKE.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _preprocess_image(raw_bytes: bytes) -> tuple[torch.Tensor, Image.Image, tuple[int, int], bool]:
    """Decode uploaded bytes to RGB, align to 32x32 CIFAKE input size, and apply test normalization."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            original_size = img.size  # (width, height)
            resized = original_size != (32, 32)
            model_img = (
                img.resize((32, 32), Image.Resampling.BILINEAR) if resized else img.copy()
            )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}") from exc

    tensor = TRANSFORM_TEST(model_img).unsqueeze(0)
    return tensor, model_img, original_size, resized


def _fallback_prediction(model_img: Image.Image) -> tuple[str, float, dict[str, float]]:
    """
    Deterministic demo/fallback scoring when saved_models/resnet18_cifake.pth is missing.
    Explicitly NOT a trained model prediction.
    """
    arr = np.asarray(model_img, dtype=np.float32) / 255.0
    # Simple deterministic image-texture heuristic purely for placeholder UI demonstration
    gx = np.abs(np.diff(arr, axis=1)).mean()
    gy = np.abs(np.diff(arr, axis=0)).mean()
    edge_energy = float((gx + gy) * 0.5)
    # Map edge energy smoothly into [0.35, 0.65] so fallback stays clearly uncertain/demo
    prob_real = float(np.clip(0.42 + (edge_energy - 0.08) * 1.2, 0.35, 0.65))
    prob_fake = float(1.0 - prob_real)

    predicted_label = "REAL" if prob_real >= prob_fake else "FAKE"
    confidence = prob_real if predicted_label == "REAL" else prob_fake
    return predicted_label, confidence, {
        "FAKE": round(prob_fake, 6),
        "REAL": round(prob_real, 6),
    }


def _status_payload() -> dict[str, Any]:
    loaded = bool(getattr(app.state, "checkpoint_loaded", False))
    device = str(getattr(app.state, "device", "cpu"))
    load_error = getattr(app.state, "load_error", None)
    return {
        "status": "ready" if loaded else "fallback",
        "mode": "trained_model" if loaded else "demo_fallback",
        "checkpoint_loaded": loaded,
        "checkpoint_path": "saved_models/resnet18_cifake.pth",
        "device": device,
        "class_mapping": {str(k): v for k, v in CLASS_MAPPING.items()},
        "load_error": load_error,
        "message": (
            "Trained ResNet-18 checkpoint loaded and ready for inference."
            if loaded
            else "Checkpoint saved_models/resnet18_cifake.pth is not loaded yet. Running in demo/fallback mode."
        ),
    }


@app.get("/", include_in_schema=False)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend UI not found.")
    return FileResponse(index_path)


@app.get("/health")
@app.get("/status")
async def get_status():
    return JSONResponse(content=_status_payload())


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 15 MB upload limit.")

    tensor, model_img, original_size, resized = _preprocess_image(raw_bytes)

    loaded = bool(getattr(app.state, "checkpoint_loaded", False))
    model = getattr(app.state, "model", None)
    device = getattr(app.state, "device", torch.device("cpu"))

    if loaded and model is not None:
        with torch.no_grad():
            logits = model(tensor.to(device))
            probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().tolist()
            pred_idx = int(torch.argmax(logits, dim=1).item())

        prob_fake = float(probs[0])
        prob_real = float(probs[1])
        predicted_label = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])
        class_probabilities = {
            "FAKE": round(prob_fake, 6),
            "REAL": round(prob_real, 6),
        }

        return JSONResponse(
            content={
                "status": "ok",
                "mode": "trained_model",
                "is_fallback": False,
                "checkpoint_loaded": True,
                "predicted_label": predicted_label,
                "confidence": round(confidence, 6),
                "class_probabilities": class_probabilities,
                "note": (
                    "Predictions are model estimates from the ResNet-18 CIFAKE classifier "
                    "and should not be treated as definitive forensic proof."
                ),
                "image_info": {
                    "filename": file.filename,
                    "original_width": original_size[0],
                    "original_height": original_size[1],
                    "model_input_size": [32, 32],
                    "resized_for_model": resized,
                },
                "model_info": {
                    "architecture": "ResNet-18 (3x3 conv1, no maxpool)",
                    "device": str(device),
                    "class_mapping": {"0": "FAKE", "1": "REAL"},
                },
            }
        )

    # Demo / fallback mode when checkpoint is absent
    predicted_label, confidence, class_probabilities = _fallback_prediction(model_img)
    return JSONResponse(
        content={
            "status": "demo_fallback",
            "mode": "demo_fallback",
            "is_fallback": True,
            "checkpoint_loaded": False,
            "checkpoint_path": "saved_models/resnet18_cifake.pth",
            "predicted_label": predicted_label,
            "confidence": round(confidence, 6),
            "class_probabilities": class_probabilities,
            "warning": (
                "Demo / fallback response only: saved_models/resnet18_cifake.pth is not loaded yet. "
                "Run train_resnet18.py to generate the trained checkpoint."
            ),
            "note": (
                "Demo/fallback estimate only (not a trained model prediction). "
                "Predictions are estimates and should not be treated as definitive proof."
            ),
            "image_info": {
                "filename": file.filename,
                "original_width": original_size[0],
                "original_height": original_size[1],
                "model_input_size": [32, 32],
                "resized_for_model": resized,
            },
            "model_info": {
                "architecture": "ResNet-18 (3x3 conv1, no maxpool) — checkpoint missing",
                "device": str(device),
                "class_mapping": {"0": "FAKE", "1": "REAL"},
            },
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.app:app", host="127.0.0.1", port=8000, reload=False)
