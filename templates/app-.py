from __future__ import annotations

import os
import io
from typing import Tuple, Dict

from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
import cv2


# =====================================================
# Flask App Setup
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
TEMPLATES_FOLDER = os.path.join(BASE_DIR, "templates")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__, template_folder=TEMPLATES_FOLDER)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =====================================================
# Helper Functions
# =====================================================

def allowed_file(filename: str) -> bool:

    if "." not in filename:
        return False

    ext = filename.rsplit(".", 1)[1].lower()

    return ext in ALLOWED_EXTENSIONS


def _pil_has_exif(pil_img: Image.Image) -> bool:

    try:
        exif = pil_img.getexif()
        return bool(exif)

    except Exception:
        return False


def _load_image_to_cv2(
    file_stream: io.BytesIO
) -> Tuple[np.ndarray, Image.Image]:

    pil_img = Image.open(file_stream).convert("RGB")

    file_stream.seek(0)

    data = np.frombuffer(
        file_stream.read(),
        dtype=np.uint8
    )

    img_cv = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if img_cv is None:
        raise ValueError("Could not decode image")

    return img_cv, pil_img


# =====================================================
# Image Analysis
# =====================================================

def analyze_image(
    img_bgr: np.ndarray,
    pil_img: Image.Image
) -> Dict[str, float]:

    gray = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2GRAY
    )

    # -------------------------------------------------
    # 1. Sharpness
    # -------------------------------------------------

    lap = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    sharpness = float(lap.var())

    # -------------------------------------------------
    # 2. Noise Analysis
    # -------------------------------------------------

    den = cv2.fastNlMeansDenoising(
        gray,
        None,
        10,
        7,
        21
    )

    residual = cv2.absdiff(gray, den)

    noise_energy = float(np.mean(residual))

    # -------------------------------------------------
    # 3. Edge Density
    # -------------------------------------------------

    edges = cv2.Canny(
        gray,
        100,
        200
    )

    edge_density = float(
        np.sum(edges > 0) / edges.size
    )

    # -------------------------------------------------
    # 4. Texture Variance
    # -------------------------------------------------

    h, w = gray.shape

    patch = 32

    vars_ = []

    for y in range(0, h - patch + 1, patch // 2):

        for x in range(0, w - patch + 1, patch // 2):

            roi = gray[y:y + patch, x:x + patch]

            vars_.append(np.var(roi))

    texture_mean = float(np.mean(vars_)) if vars_ else 0

    texture_std = float(np.std(vars_)) if vars_ else 0

    # -------------------------------------------------
    # 5. Frequency Analysis
    # -------------------------------------------------

    fft = np.fft.fft2(gray)

    fft_shift = np.fft.fftshift(fft)

    magnitude = 20 * np.log(
        np.abs(fft_shift) + 1
    )

    freq_mean = float(np.mean(magnitude))

    freq_std = float(np.std(magnitude))

    # -------------------------------------------------
    # 6. Color Diversity
    # -------------------------------------------------

    hsv = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2HSV
    )

    saturation = hsv[:, :, 1]

    color_std = float(np.std(saturation))

    # -------------------------------------------------
    # 7. JPEG Compression Artifact Analysis
    # -------------------------------------------------

    encode_param = [
        int(cv2.IMWRITE_JPEG_QUALITY),
        90
    ]

    _, encimg = cv2.imencode(
        '.jpg',
        img_bgr,
        encode_param
    )

    decimg = cv2.imdecode(
        encimg,
        1
    )

    diff = cv2.absdiff(
        img_bgr,
        decimg
    )

    jpeg_artifacts = float(np.mean(diff))

    # -------------------------------------------------
    # 8. EXIF Metadata
    # -------------------------------------------------

    has_exif = 1.0 if _pil_has_exif(pil_img) else 0.0

    return {

        "sharpness": sharpness,

        "noise_energy": noise_energy,

        "edge_density": edge_density,

        "texture_mean": texture_mean,

        "texture_std": texture_std,

        "freq_mean": freq_mean,

        "freq_std": freq_std,

        "color_std": color_std,

        "jpeg_artifacts": jpeg_artifacts,

        "has_exif": has_exif,
    }


# =====================================================
# Improved Prediction Logic
# =====================================================

def heuristic_predict(features: Dict[str, float]):

    sharpness = features["sharpness"]

    noise = features["noise_energy"]

    edge_density = features["edge_density"]

    texture_mean = features["texture_mean"]

    texture_std = features["texture_std"]

    freq_mean = features["freq_mean"]

    freq_std = features["freq_std"]

    color_std = features["color_std"]

    jpeg_artifacts = features["jpeg_artifacts"]

    has_exif = features["has_exif"]

    ai_score = 0

    # -------------------------------------------------
    # Sharpness
    # -------------------------------------------------

    if sharpness < 80:
        ai_score += 0.10

    elif sharpness > 1200:
        ai_score += 0.08

    # -------------------------------------------------
    # Noise
    # -------------------------------------------------

    if noise < 2:
        ai_score += 0.22

    elif noise < 4:
        ai_score += 0.12

    # -------------------------------------------------
    # Edge Density
    # -------------------------------------------------

    if edge_density < 0.05:
        ai_score += 0.18

    elif edge_density < 0.08:
        ai_score += 0.10

    # -------------------------------------------------
    # Texture Variation
    # -------------------------------------------------

    if texture_std < 25:
        ai_score += 0.20

    elif texture_std < 45:
        ai_score += 0.10

    # -------------------------------------------------
    # Frequency Analysis
    # -------------------------------------------------

    if freq_std < 28:
        ai_score += 0.18

    elif freq_std < 38:
        ai_score += 0.08

    # -------------------------------------------------
    # Color Diversity
    # -------------------------------------------------

    if color_std < 18:
        ai_score += 0.12

    # -------------------------------------------------
    # JPEG Artifact Analysis
    # -------------------------------------------------

    if jpeg_artifacts < 1.5:
        ai_score += 0.10

    # -------------------------------------------------
    # EXIF Metadata
    # -------------------------------------------------

    if has_exif == 0:
        ai_score += 0.03

    # -------------------------------------------------
    # Real Image Boost
    # -------------------------------------------------

    real_score = 0

    if noise > 5:
        real_score += 0.15

    if edge_density > 0.12:
        real_score += 0.15

    if texture_std > 60:
        real_score += 0.15

    if has_exif == 1:
        real_score += 0.10

    ai_score -= real_score

    # -------------------------------------------------
    # Clamp
    # -------------------------------------------------

    ai_score = max(
        0,
        min(ai_score, 1)
    )

    confidence = round(
        ai_score * 100,
        2
    )

    # -------------------------------------------------
    # Final Decision
    # -------------------------------------------------

    if ai_score >= 0.55:
        return "AI Generated", confidence

    return "Real Image", round(100 - confidence, 2)


# =====================================================
# Routes
# =====================================================

@app.route("/")
def index():

    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return jsonify({
            "error": "No image uploaded"
        }), 400

    file = request.files["image"]

    if file.filename == "":

        return jsonify({
            "error": "No selected file"
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "error": "Invalid file type"
        }), 400

    try:

        ext = file.filename.rsplit(
            ".",
            1
        )[1].lower()

        filename = (
            f"upload_{os.urandom(8).hex()}.{ext}"
        )

        save_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file_bytes = file.read()

        with open(save_path, "wb") as f:
            f.write(file_bytes)

        file_stream = io.BytesIO(file_bytes)

        img_bgr, pil_img = _load_image_to_cv2(
            file_stream
        )

        features = analyze_image(
            img_bgr,
            pil_img
        )

        prediction, confidence = heuristic_predict(
            features
        )

        return jsonify({

            "prediction": prediction,

            "confidence": confidence,

            "features": features

        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# =====================================================
# Run App
# =====================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )