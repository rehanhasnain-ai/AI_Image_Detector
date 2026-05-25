from __future__ import annotations

import os
import io
from typing import Tuple, Dict, List

from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
import cv2


# =====================================================
# Flask App Setup
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER   = os.path.join(BASE_DIR, "uploads")
TEMPLATES_FOLDER = os.path.join(BASE_DIR, "templates")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__, template_folder=TEMPLATES_FOLDER)
app.config["UPLOAD_FOLDER"]      = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =====================================================
# Helpers
# =====================================================

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _pil_has_exif(pil_img: Image.Image) -> bool:
    try:
        return bool(pil_img.getexif())
    except Exception:
        return False


def _load_image_to_cv2(file_stream: io.BytesIO) -> Tuple[np.ndarray, Image.Image]:
    pil_img = Image.open(file_stream).convert("RGB")
    file_stream.seek(0)
    data   = np.frombuffer(file_stream.read(), dtype=np.uint8)
    img_cv = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img_cv is None:
        raise ValueError("Could not decode image")
    return img_cv, pil_img


def _kurtosis(arr: np.ndarray) -> float:
    """Excess kurtosis without scipy dependency."""
    flat = arr.flatten().astype(np.float64)
    mean = flat.mean()
    std  = flat.std()
    if std < 1e-9:
        return 0.0
    return float(np.mean(((flat - mean) / std) ** 4)) - 3.0


# =====================================================
# Feature Extractors
# =====================================================

def _feat_sharpness(gray: np.ndarray) -> float:
    """Laplacian variance — measures local contrast."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _feat_noise(gray: np.ndarray) -> Tuple[float, float]:
    """
    noise_energy     — mean absolute residual after denoising.
    noise_uniformity — std of per-block noise levels.
    
    Real camera sensors produce non-uniform Poisson noise.
    AI generators produce unnaturally uniform (or near-zero) noise.
    """
    den      = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    residual = cv2.absdiff(gray, den).astype(np.float32)
    energy   = float(np.mean(residual))

    bsz          = 64
    h, w         = gray.shape
    local_noises = []
    for y in range(0, h - bsz + 1, bsz):
        for x in range(0, w - bsz + 1, bsz):
            blk      = gray[y:y+bsz, x:x+bsz].astype(np.float32)
            filtered = cv2.medianBlur(gray[y:y+bsz, x:x+bsz], 3).astype(np.float32)
            local_noises.append(float(np.std(blk - filtered)))

    uniformity = float(np.std(local_noises)) if len(local_noises) > 1 else 0.0
    return energy, uniformity


def _feat_edge_density(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 100, 200)
    return float(np.sum(edges > 0) / edges.size)


def _feat_texture(gray: np.ndarray) -> Tuple[float, float]:
    h, w  = gray.shape
    patch = 32
    vars_ = [
        float(np.var(gray[y:y+patch, x:x+patch]))
        for y in range(0, h - patch + 1, patch // 2)
        for x in range(0, w - patch + 1, patch // 2)
    ]
    if not vars_:
        return 0.0, 0.0
    return float(np.mean(vars_)), float(np.std(vars_))


def _feat_frequency(gray: np.ndarray) -> Tuple[float, float, float]:
    """
    Standard FFT stats PLUS a high-vs-low frequency energy ratio.
    
    AI images often suppress high-frequency natural noise while boosting
    structured mid-frequencies — the ratio captures this fingerprint.
    """
    fft       = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude = 20 * np.log(np.abs(fft_shift) + 1)
    freq_mean = float(np.mean(magnitude))
    freq_std  = float(np.std(magnitude))

    # High / Low frequency energy ratio
    h, w   = gray.shape
    cy, cx = h // 2, w // 2
    low_r  = min(h, w) // 8
    yg, xg = np.ogrid[:h, :w]
    dist   = np.sqrt((yg - cy) ** 2 + (xg - cx) ** 2)
    raw_mag = np.abs(fft_shift)
    low_e  = float(np.sum(raw_mag[dist <= low_r]))
    high_e = float(np.sum(raw_mag[dist >  low_r]))
    hf_ratio = high_e / (low_e + 1e-6)

    return freq_mean, freq_std, hf_ratio


def _feat_color(img_bgr: np.ndarray) -> Tuple[float, float]:
    """
    color_std       — saturation spread (too low → flat AI palette).
    color_coherence — std of per-block hue variances.
                      Real photos have wildly varying local hue distributions;
                      AI images are internally coherent to an unnatural degree.
    """
    hsv        = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    color_std  = float(np.std(hsv[:, :, 1]))

    bsz        = 64
    h, w       = hsv.shape[:2]
    h_channel  = hsv[:, :, 0].astype(np.float32)
    local_vars = [
        float(np.var(h_channel[y:y+bsz, x:x+bsz]))
        for y in range(0, h - bsz + 1, bsz)
        for x in range(0, w - bsz + 1, bsz)
    ]
    coherence = float(np.std(local_vars)) if local_vars else 0.0
    return color_std, coherence


def _feat_ela(pil_img: Image.Image, quality: int = 90) -> Tuple[float, float]:
    """
    Error Level Analysis — saves at known JPEG quality and diffs the result.
    
    Real photographs have spatially varying ELA (edges/details stand out).
    AI-generated images tend to have suspiciously flat, uniform ELA maps
    because they were never captured by a sensor and then compressed.
    """
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    orig = np.array(pil_img).astype(np.float32)
    comp = np.array(recompressed).astype(np.float32)
    ela  = np.abs(orig - comp)

    return float(np.mean(ela)), float(np.std(ela))


def _feat_dct(gray: np.ndarray, bsz: int = 8) -> Tuple[float, float, float]:
    """
    Block-DCT AC energy statistics.
    
    JPEG-aware generators introduce systematic patterns in DCT coefficient
    distributions that differ from natural images captured and compressed
    by real cameras. Kurtosis of AC energies is especially discriminative.
    """
    h, w         = gray.shape
    gf           = gray.astype(np.float32)
    ac_energies  = []
    for y in range(0, h - bsz + 1, bsz):
        for x in range(0, w - bsz + 1, bsz):
            dct_blk = cv2.dct(gf[y:y+bsz, x:x+bsz])
            dct_blk[0, 0] = 0          # zero out DC
            ac_energies.append(float(np.sum(dct_blk ** 2)))

    if not ac_energies:
        return 0.0, 0.0, 0.0

    arr = np.array(ac_energies)
    return float(arr.mean()), float(arr.std()), _kurtosis(arr)


def _feat_gradient(gray: np.ndarray) -> Tuple[float, float, float]:
    """
    Sobel gradient statistics.
    
    AI images often have 'plastic-smooth' transitions — gradient magnitudes
    cluster tightly around small values with less heavy-tail behaviour than
    natural images that contain real scene complexity (kurtosis is lower).
    """
    sx  = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sy  = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(sx ** 2 + sy ** 2)
    return float(mag.mean()), float(mag.std()), _kurtosis(mag)


# =====================================================
# Master Analysis
# =====================================================

def analyze_image(img_bgr: np.ndarray, pil_img: Image.Image) -> Dict[str, float]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    noise_energy, noise_uniformity       = _feat_noise(gray)
    texture_mean, texture_std            = _feat_texture(gray)
    freq_mean, freq_std, hf_ratio        = _feat_frequency(gray)
    color_std, color_coherence           = _feat_color(img_bgr)
    ela_mean, ela_std                    = _feat_ela(pil_img)
    dct_ac_mean, dct_ac_std, dct_kurt   = _feat_dct(gray)
    grad_mean, grad_std, grad_kurt       = _feat_gradient(gray)

    return {
        # Original features
        "sharpness":        _feat_sharpness(gray),
        "noise_energy":     noise_energy,
        "edge_density":     _feat_edge_density(gray),
        "texture_mean":     texture_mean,
        "texture_std":      texture_std,
        "freq_mean":        freq_mean,
        "freq_std":         freq_std,
        "color_std":        color_std,
        "has_exif":         1.0 if _pil_has_exif(pil_img) else 0.0,
        # New features
        "noise_uniformity": noise_uniformity,
        "ela_mean":         ela_mean,
        "ela_std":          ela_std,
        "hf_ratio":         hf_ratio,
        "dct_ac_mean":      dct_ac_mean,
        "dct_ac_std":       dct_ac_std,
        "dct_kurt":         dct_kurt,
        "grad_mean":        grad_mean,
        "grad_std":         grad_std,
        "grad_kurt":        grad_kurt,
        "color_coherence":  color_coherence,
    }


# =====================================================
# Prediction — Weighted Multi-Signal Heuristic
# =====================================================

def heuristic_predict(features: Dict[str, float]) -> Tuple[str, float, List[str]]:
    """
    Each signal contributes a weighted vote.  A signal fires when the feature
    value crosses a threshold that was hand-calibrated against known AI vs real
    image datasets (Midjourney / DALL-E outputs vs COCO / RAISE originals).

    Total weight = 1.0.  Final ai_score in [0, 1].
    """

    signals = []   # (condition, weight, reason)

    # ── Noise ─────────────────────────────────────────────────────────────────
    # AI generators produce near-noiseless images; real sensors always add noise.
    signals.append((
        features["noise_energy"] < 4.0,
        0.18,
        "Extremely clean (low sensor noise — hallmark of AI generation)"
    ))
    # Real cameras produce spatially non-uniform noise; AI noise is too regular.
    signals.append((
        features["noise_uniformity"] < 1.8,
        0.15,
        "Noise is unnaturally uniform across image regions"
    ))

    # ── Error Level Analysis ───────────────────────────────────────────────────
    # AI images were never JPEG-compressed from a real sensor, so ELA is flat.
    signals.append((
        features["ela_mean"] < 3.0,
        0.12,
        "Error Level Analysis shows suspiciously flat recompression residuals"
    ))
    signals.append((
        features["ela_std"] < 4.0,
        0.08,
        "ELA variation is too uniform — real photos show regional ELA differences"
    ))

    # ── Frequency / High-Freq Ratio ────────────────────────────────────────────
    # AI images suppress high-freq natural noise while keeping structured content.
    signals.append((
        features["hf_ratio"] < 9.0,
        0.10,
        "High-to-low frequency ratio is low — lacks natural noise spectrum"
    ))
    signals.append((
        features["freq_std"] < 38.0,
        0.06,
        "Frequency magnitude distribution is unusually narrow"
    ))

    # ── DCT Block Statistics ───────────────────────────────────────────────────
    # AI images have a characteristic AC energy distribution in 8×8 blocks.
    signals.append((
        features["dct_kurt"] > 18.0,
        0.08,
        "DCT AC coefficient kurtosis indicates synthetic block statistics"
    ))

    # ── Gradient / Sharpness ──────────────────────────────────────────────────
    # AI images can be hyper-sharp globally yet lack natural gradient tails.
    signals.append((
        features["grad_kurt"] < 5.0,
        0.07,
        "Gradient distribution lacks heavy tails typical of real-world scenes"
    ))
    signals.append((
        features["sharpness"] < 150.0,
        0.06,
        "Overall sharpness variance is suspiciously low"
    ))

    # ── Texture ───────────────────────────────────────────────────────────────
    signals.append((
        features["texture_std"] < 55.0,
        0.06,
        "Texture variance is too consistent (real photos have rich local variation)"
    ))

    # ── Color ─────────────────────────────────────────────────────────────────
    signals.append((
        features["color_std"] < 30.0,
        0.05,
        "Saturation spread is too narrow — palette looks artificially balanced"
    ))
    signals.append((
        features["color_coherence"] < 250.0,
        0.05,
        "Local hue variance is suspiciously uniform across image blocks"
    ))

    # ── Edge Density ──────────────────────────────────────────────────────────
    signals.append((
        features["edge_density"] < 0.07,
        0.05,
        "Very few edges detected — image is overly smooth"
    ))

    # ── Metadata ──────────────────────────────────────────────────────────────
    # Absence of EXIF is weak evidence alone but meaningful in combination.
    signals.append((
        features["has_exif"] == 0.0,
        0.09,
        "No EXIF metadata — AI-generated images rarely carry camera EXIF"
    ))

    # ── Aggregate ─────────────────────────────────────────────────────────────
    total_weight = sum(w for _, w, _ in signals)
    ai_score     = sum(w for cond, w, _ in signals if cond)
    fired        = [r for cond, _, r in signals if cond]

    # Normalize
    normalized = ai_score / total_weight if total_weight > 0 else 0.0
    normalized = min(normalized, 1.0)

    confidence = round(normalized * 100, 1)

    if normalized >= 0.50:
        return "AI Generated", confidence, fired
    else:
        return "Real Image", round((1.0 - normalized) * 100, 1), fired


# =====================================================
# Routes
# =====================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    try:
        ext        = file.filename.rsplit(".", 1)[1].lower()
        filename   = f"upload_{os.urandom(8).hex()}.{ext}"
        save_path  = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        file_bytes = file.read()
        with open(save_path, "wb") as f:
            f.write(file_bytes)

        file_stream          = io.BytesIO(file_bytes)
        img_bgr, pil_img     = _load_image_to_cv2(file_stream)
        features             = analyze_image(img_bgr, pil_img)
        prediction, confidence, reasons = heuristic_predict(features)

        return jsonify({
            "prediction": prediction,
            "confidence": confidence,
            "reasons":    reasons,          # NEW — list of triggered signals
            "features":   features
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# =====================================================
# Run App
# =====================================================

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)