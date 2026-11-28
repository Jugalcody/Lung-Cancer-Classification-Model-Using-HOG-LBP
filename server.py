import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from skimage.feature import hog, local_binary_pattern

IMG, HC_IMG = 224, 128
CLASS_NAMES = ["adenocarcinoma", "large_cell_carcinoma",
               "squamous_cell_carcinoma", "normal"]

model = joblib.load("svm_pipeline.joblib")
app = FastAPI()


def crop_foreground(img):
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        if w * h >= 0.25 * img.shape[0] * img.shape[1]:
            return img[y:y + h, x:x + w]
    return img


def pad_square(img):
    h, w = img.shape
    size = max(h, w)
    result = np.zeros((size, size), dtype=img.dtype)
    y, x = (size - h) // 2, (size - w) // 2
    result[y:y + h, x:x + w] = img
    return result


def preprocess(gray):
    resized = cv2.resize(pad_square(crop_foreground(gray)), (IMG, IMG))
    filtered = cv2.medianBlur(resized, 3)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(filtered)


def f_hog(img):
    return hog(img, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def f_lbp(img):
    out = []
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(img, P, R, method="uniform")
        hist, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2))
        out.extend(hist / max(hist.sum(), 1))
    return np.array(out)


def handcrafted(img):
    img = cv2.resize(img, (HC_IMG, HC_IMG), interpolation=cv2.INTER_AREA)
    return np.nan_to_num(np.concatenate([f_hog(img), f_lbp(img)]))


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Not a valid image")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feats = handcrafted(preprocess(gray)).astype(np.float32).reshape(1, -1)
    proba = model.predict_proba(feats)[0]
    best = int(np.argmax(proba))
    return {
        "label": CLASS_NAMES[best],
        "confidence": float(proba[best]),
        "probabilities": {c: float(p) for c, p in zip(CLASS_NAMES, proba)},
    }
