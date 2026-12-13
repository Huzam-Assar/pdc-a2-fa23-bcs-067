"""FastAPI service for the Food-101 classifier (FA23-BCS-067)."""
import io, json, os
from pathlib import Path

import torch, torch.nn as nn, torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms as T

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
torch.set_num_threads(max(1, os.cpu_count() or 1))

ck = torch.load(MODEL_DIR / "model.pt", map_location="cpu")
CLASSES = ck["classes"]
net = torchvision.models.resnet50(weights=None)
net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
net.eval()
METRICS = json.load(open(MODEL_DIR / "metrics.json"))

TF = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

app = FastAPI(title="Food-101 classifier FA23-BCS-067")


@app.get("/accuracy")
def accuracy():
    keys = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]
    return {k: METRICS[k] for k in keys}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        im = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "could not read image")
    with torch.inference_mode():
        p = torch.softmax(net(TF(im).unsqueeze(0)), 1)[0]
    conf, idx = p.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}


@app.get("/health")
def health():
    return {"status": "ok", "model_version": METRICS.get("model_version")}
