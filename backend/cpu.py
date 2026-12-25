"""CPU-only Deepfake AI backend. No external inference or saved uploads."""
import hashlib
from io import BytesIO
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, File, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL = Path(__file__).resolve().parents[1] / "docs" / "model.onnx"
DIGEST = "5ff8e82ac798012af4fbb9072a2ce5322d98b7b81dd3861c4b04ad8f8d88f79b"
LIMIT = 5 * 1024 * 1024
busy = Lock()
app = FastAPI(title="Deepfake AI • CPU", version="1.0")


def verify():
    with MODEL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise RuntimeError("Invalid model file")


def classify(data):
    if not 0 < len(data) <= LIMIT:
        raise ValueError("Choose an image up to 5 MiB.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in ("JPEG", "PNG", "WEBP") or getattr(image, "is_animated", False):
                raise ValueError("Use a still JPEG, PNG or WebP.")
            if image.width * image.height > 4000000 or min(image.size) < 40:
                raise ValueError("Use an image under 4 MP with both sides at least 40 pixels.")
            image.thumbnail((720, 720))
            rgb = ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("Image could not be decoded.") from exc
    import cv2
    cv2.setNumThreads(1)
    from backend.utils.image_utils import detect_largest_face, crop_face_with_margin
    box = detect_largest_face(rgb)
    if box is None:
        raise ValueError("No face detected. Choose a clear front-facing portrait.")
    face = crop_face_with_margin(rgb, box).resize((224, 224), Image.Resampling.BILINEAR)
    import numpy as np
    import onnxruntime as ort
    verify()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
    pixels = np.asarray(face, dtype=np.float32) / np.float32(127.5) - 1
    x = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
    logits = session.run(None, {session.get_inputs()[0].name: x})[0]
    if logits.shape != (1, 2) or not np.isfinite(logits).all():
        raise RuntimeError("Invalid classifier output")
    probs = np.exp(logits[0] - logits.max())
    fake = float(probs[1] / probs.sum())
    return {"label": "FAKE" if fake > .8 else "REAL" if fake < .2 else "INCONCLUSIVE",
            "fake_score": fake, "real_score": 1 - fake, "crop": "largest face",
            "model": "dima806/deepfake_vs_real_image_detection · INT8",
            "notice": "One uncalibrated model. This result cannot establish authenticity."}


@app.get("/health")
def health():
    verify()
    return {"status": "ok", "provider": "ONNX Runtime CPU", "classes": ["Real", "Fake"]}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    if not busy.acquire(blocking=False):
        raise HTTPException(429, "Detector busy. Retry shortly.")
    try:
        data = file.file.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise HTTPException(413, "Maximum image size is 5 MiB.")
        return classify(data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    finally:
        busy.release()


if __name__ == "__main__":
    import json
    import sys
    try:
        print(json.dumps(classify(sys.stdin.buffer.read(LIMIT + 1))))
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
        sys.exit(2)
