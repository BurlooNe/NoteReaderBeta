import cv2, numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from .detect import analyze_image

app = FastAPI(title="NotaOku")

@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise HTTPException(400, "Görüntü okunamadı")
    return analyze_image(img)

app.mount("/", StaticFiles(directory="frontend", html=True))
