from pathlib import Path
import threading

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms

from src.models import get_resnet18

try:
    from src.explainability import GradCAM, overlay_heatmap
    HAS_GRADCAM = True
except Exception:
    HAS_GRADCAM = False

BASE = Path(__file__).parent
CLASSES = ["FAKE", "REAL"]  # ImageFolder order: FAKE=0, REAL=1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- Load model ----------
model = get_resnet18(num_classes=2, pretrained=False)
model.load_state_dict(
    torch.load(BASE / "saved_models" / "resnet18_cifake.pth", map_location=device)
)
model.to(device).eval()

# Same preprocessing as training, plus a resize for arbitrary uploads
tf = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

if HAS_GRADCAM:
    gradcam = GradCAM(model, model.layer3[-1])
    cam_lock = threading.Lock()

app = FastAPI()


def read_image(file: UploadFile) -> Image.Image:
    try:
        return Image.open(file.file).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Not a valid image file")


# ---------- API routes (these must come BEFORE the mount below) ----------
@app.get("/api/health")
def health():
    return {"status": "ok", "device": str(device), "gradcam": HAS_GRADCAM}


@app.post("/api/predict")
def predict(file: UploadFile = File(...)):
    img = read_image(file)
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()
    i = max(range(2), key=lambda k: probs[k])
    return {
        "label": CLASSES[i],
        "confidence": probs[i],
        "probabilities": dict(zip(CLASSES, probs)),
    }


@app.post("/api/explain")
def explain(file: UploadFile = File(...)):
    if not HAS_GRADCAM:
        raise HTTPException(status_code=501, detail="src/explainability.py not found")
    img = read_image(file)
    x = tf(img).unsqueeze(0).to(device)
    with cam_lock:
        cam, probs, idx = gradcam(x)
    return {
        "label": CLASSES[idx],
        "confidence": float(probs[idx]),
        "probabilities": dict(zip(CLASSES, map(float, probs))),
        "heatmap": overlay_heatmap(img, cam),
    }


# ---------- Serve your frontend (this must be LAST) ----------
def find_frontend():
    for name in ["frontend", "static", "ui", "web", "public", "client"]:
        if (BASE / name / "index.html").exists():
            return BASE / name
    hits = list(BASE.glob("*/index.html"))
    if hits:
        return hits[0].parent
    if (BASE / "index.html").exists():
        return BASE
    return None


FRONTEND = find_frontend()
if FRONTEND:
    print("Serving frontend from:", FRONTEND)
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
else:
    print("WARNING: no index.html found, API only")
