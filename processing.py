

import os
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp
from scipy.signal import butter, filtfilt, welch, find_peaks
import matplotlib.pyplot as plt


@dataclass
class ProcessedArtifacts:
    summary: Dict[str, Any]
    plot_paths: List[str]
    report_html_path: str


# -----------------------------
# ROI landmark indices (MediaPipe FaceMesh)
# These are chosen to be stable and common in rPPG implementations.
# You can adjust slightly if ROI boxes look off for your students.
# -----------------------------
ROI_FOREHEAD = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365]
ROI_LEFT_CHEEK = [50, 101, 118, 119, 120, 47, 126, 142, 203, 206]
ROI_RIGHT_CHEEK = [280, 330, 347, 348, 349, 277, 355, 371, 423, 426]


def _polygon_from_landmarks(
    lm,
    idxs: List[int],
    w: int,
    h: int
) -> np.ndarray:
    pts = []
    for i in idxs:
        x = int(np.clip(lm[i].x, 0, 1) * w)
        y = int(np.clip(lm[i].y, 0, 1) * h)
        pts.append([x, y])
    return np.array(pts, dtype=np.int32)


def _mean_rgb_in_polygon(frame_bgr: np.ndarray, poly: np.ndarray) -> Tuple[float, float, float]:
    """Return mean RGB inside a polygon mask."""
    mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    # BGR -> RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pixels = frame_rgb[mask == 255]
    if pixels.size == 0:
        return (np.nan, np.nan, np.nan)
    mean = pixels.mean(axis=0)  # [R,G,B]
    return float(mean[0]), float(mean[1]), float(mean[2])


def _bandpass(signal: np.ndarray, fs: float, low_hz: float = 0.7, high_hz: float = 4.0) -> np.ndarray:
    """Bandpass for heart-rate band (~42–240 bpm)."""
    if np.all(np.isnan(signal)) or len(signal) < int(fs * 5):
        return signal
    nyq = 0.5 * fs
    low = max(low_hz / nyq, 1e-4)
    high = min(high_hz / nyq, 0.999)
    b, a = butter(3, [low, high], btype="band")
    sig = np.nan_to_num(signal, nan=np.nanmedian(signal))
    return filtfilt(b, a, sig)


def _welch_hr(filtered: np.ndarray, fs: float) -> Tuple[Optional[float], float, np.ndarray, np.ndarray]:
    """
    Returns: (hr_bpm, peak_ratio, freqs, psd)
    peak_ratio ~ simple quality: peak power / total band power
    """
    if len(filtered) < int(fs * 10):
        return None, 0.0, np.array([]), np.array([])

    freqs, psd = welch(filtered, fs=fs, nperseg=min(1024, len(filtered)))
    # HR band (0.7–4 Hz)
    band = (freqs >= 0.7) & (freqs <= 4.0)
    if not np.any(band):
        return None, 0.0, freqs, psd

    f_band = freqs[band]
    p_band = psd[band]
    peak_i = int(np.argmax(p_band))
    peak_f = float(f_band[peak_i])
    peak_p = float(p_band[peak_i])
    total_p = float(np.sum(p_band) + 1e-12)
    peak_ratio = peak_p / total_p
    hr_bpm = peak_f * 60.0
    return hr_bpm, peak_ratio, freqs, psd


def _rr_intervals_from_peaks(filtered: np.ndarray, fs: float, hr_bpm: float) -> np.ndarray:
    """
    Compute RR from peaks in filtered signal.
    We set a minimum distance based on estimated HR to reduce false peaks.
    """
    if hr_bpm <= 0 or len(filtered) < int(fs * 10):
        return np.array([])

    # Expected period in samples
    period_s = 60.0 / hr_bpm
    min_dist = max(int(0.5 * period_s * fs), 1)  # allow some variability
    peaks, _ = find_peaks(filtered, distance=min_dist)
    if len(peaks) < 5:
        return np.array([])
    rr = np.diff(peaks) / fs  # seconds
    # Basic outlier rejection
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    return rr


def _sdnn_ms(rr_s: np.ndarray) -> Optional[float]:
    if len(rr_s) < 10:
        return None
    return float(np.std(rr_s, ddof=1) * 1000.0)


def _normalize_trace(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if np.all(np.isnan(x)):
        return x
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) + 1e-9
    return (x - med) / mad


def _motion_score(centers: np.ndarray) -> float:
    """
    centers: Nx2 face center pixels per frame
    Motion score: median frame-to-frame displacement
    """
    if centers.shape[0] < 5:
        return 999.0
    d = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    return float(np.median(d))


def _lighting_score(brightness: np.ndarray) -> float:
    """
    brightness: N mean luminance values
    Lighting instability: std of first difference (flicker)
    """
    if len(brightness) < 5:
        return 999.0
    diff = np.diff(brightness)
    return float(np.std(diff))


def _label_motion(m: float) -> str:
    # thresholds are demo-friendly; tune per camera
    if m < 1.5:
        return "Low"
    if m < 4.0:
        return "Medium"
    return "High"


def _label_lighting(l: float) -> str:
    if l < 2.0:
        return "Good"
    if l < 6.0:
        return "Medium"
    return "Poor"


def _clamp(x: float, a: float, b: float) -> float:
    return float(max(a, min(b, x)))


def process_rppg_video(video_path: str, out_dir: str) -> ProcessedArtifacts:
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        # Hard fail with useful message for competition debugging
        raise RuntimeError(
            f"Cannot open video: {video_path}. "
            f"Your OpenCV build may not support WEBM. Try recording MP4 or convert WEBM->MP4."
        )

    # FPS (fallback to 30)
    fs = cap.get(cv2.CAP_PROP_FPS)
    if fs is None or fs <= 1 or fs > 120:
        fs = 30.0
    else:
        fs = float(fs)

    mp_face = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # Traces per ROI (we'll mainly use GREEN channel, common in rPPG)
    g_fore, g_lc, g_rc = [], [], []
    # Quality inputs
    face_centers = []
    brightness = []
    valid_frames = 0
    total_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        total_frames += 1

        h, w = frame.shape[:2]
        # brightness (luminance approx)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness.append(float(np.mean(gray)))

        # FaceMesh expects RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_face.process(rgb)

        if not res.multi_face_landmarks:
            g_fore.append(np.nan)
            g_lc.append(np.nan)
            g_rc.append(np.nan)
            continue

        lm = res.multi_face_landmarks[0].landmark

        # face center from a stable point (nose tip: 1)
        cx = int(np.clip(lm[1].x, 0, 1) * w)
        cy = int(np.clip(lm[1].y, 0, 1) * h)
        face_centers.append([cx, cy])

        # Polygons
        poly_f = _polygon_from_landmarks(lm, ROI_FOREHEAD, w, h)
        poly_l = _polygon_from_landmarks(lm, ROI_LEFT_CHEEK, w, h)
        poly_r = _polygon_from_landmarks(lm, ROI_RIGHT_CHEEK, w, h)

        # Mean RGB in each ROI
        rf, gf, bf = _mean_rgb_in_polygon(frame, poly_f)
        rl, gl, bl = _mean_rgb_in_polygon(frame, poly_l)
        rr, gr, br = _mean_rgb_in_polygon(frame, poly_r)

        g_fore.append(gf)
        g_lc.append(gl)
        g_rc.append(gr)

        valid_frames += 1

    cap.release()
    mp_face.close()

    g_fore = np.array(g_fore, dtype=np.float64)
    g_lc = np.array(g_lc, dtype=np.float64)
    g_rc = np.array(g_rc, dtype=np.float64)
    brightness = np.array(brightness, dtype=np.float64)
    face_centers = np.array(face_centers, dtype=np.float64) if len(face_centers) else np.zeros((0, 2))

    duration_s = total_frames / fs if fs > 0 else 0.0

    # Basic quality labels
    m_score = _motion_score(face_centers) if len(face_centers) else 999.0
    l_score = _lighting_score(brightness)
    motion_level = _label_motion(m_score)
    lighting_level = _label_lighting(l_score)

    # Normalize traces (robust)
    n_fore = _normalize_trace(g_fore)
    n_lc = _normalize_trace(g_lc)
    n_rc = _normalize_trace(g_rc)

    # Filter per ROI
    f_fore = _bandpass(n_fore, fs)
    f_lc = _bandpass(n_lc, fs)
    f_rc = _bandpass(n_rc, fs)

    # HR + PSD peak quality per ROI
    hr_f, q_f, freqs, psd_f = _welch_hr(f_fore, fs)
    hr_l, q_l, _, psd_l = _welch_hr(f_lc, fs)
    hr_r, q_r, _, psd_r = _welch_hr(f_rc, fs)

    # ROI fusion weights from PSD peak ratio (quality proxy)
    q_vec = np.array([q_f, q_l, q_r], dtype=np.float64)
    if np.sum(q_vec) <= 1e-9:
        weights = np.array([1/3, 1/3, 1/3], dtype=np.float64)
    else:
        weights = q_vec / np.sum(q_vec)

    fused = weights[0] * f_fore + weights[1] * f_lc + weights[2] * f_rc

    # Final HR from fused
    hr_bpm, peak_ratio, freqs2, psd2 = _welch_hr(fused, fs)

    # RR + HRV (gated)
    rr = np.array([])
    hrv_sdnn = None
    hrv_valid = False

    # Confidence + signal quality scoring (simple, explainable)
    # - peak_ratio: 0..~1 (higher better)
    # - motion: lower better
    # - lighting instability: lower better
    # Convert to 0..100
    peak_component = _clamp(peak_ratio * 250.0, 0.0, 100.0)  # scale: typical peak_ratio is small
    motion_component = _clamp(100.0 - (m_score * 12.0), 0.0, 100.0)
    light_component = _clamp(100.0 - (l_score * 8.0), 0.0, 100.0)

    confidence = int(round(0.5 * peak_component + 0.3 * motion_component + 0.2 * light_component))
    signal_quality_score = round((confidence / 100.0) * 10.0, 1)

    # Gate HR validity
    hr_valid = hr_bpm is not None and 40.0 <= hr_bpm <= 180.0 and confidence >= 55 and duration_s >= 20.0

    if hr_valid:
        rr = _rr_intervals_from_peaks(fused, fs, float(hr_bpm))
        # Gate HRV: need longer duration + better confidence + enough RR
        if duration_s >= 60.0 and confidence >= 70 and len(rr) >= 10:
            hrv_sdnn = _sdnn_ms(rr)
            hrv_valid = hrv_sdnn is not None

    # -----------------------------
    # Plots
    # -----------------------------
    # 1) Waveform (first 30s)
    t = np.arange(len(fused)) / fs if fs > 0 else np.arange(len(fused))
    wave_path = os.path.join(out_dir, "waveform.png")
    plt.figure()
    if len(fused) > 0:
        end = int(min(len(fused), fs * 30))
        plt.plot(t[:end], fused[:end])
    plt.xlabel("Time (s)")
    plt.ylabel("rPPG (a.u.)")
    plt.title("Filtered rPPG Waveform (Fused ROI)")
    plt.tight_layout()
    plt.savefig(wave_path, dpi=170)
    plt.close()

    # 2) PSD spectrum
    psd_path = os.path.join(out_dir, "psd.png")
    plt.figure()
    if freqs2.size and psd2.size:
        plt.plot(freqs2, psd2)
        plt.xlim(0, 4)
        if hr_bpm:
            plt.axvline(hr_bpm / 60.0, linestyle="--")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power")
    plt.title("PSD Spectrum (Welch) — Peak indicates HR")
    plt.tight_layout()
    plt.savefig(psd_path, dpi=170)
    plt.close()

    # 3) RR intervals
    rr_path = os.path.join(out_dir, "rr_intervals.png")
    plt.figure()
    if rr.size:
        plt.plot(rr)
    plt.xlabel("Beat index")
    plt.ylabel("RR (s)")
    plt.title("RR Intervals (from peak detection)")
    plt.tight_layout()
    plt.savefig(rr_path, dpi=170)
    plt.close()

    # -----------------------------
    # Summary (safe + defendable)
    # -----------------------------
    summary: Dict[str, Any] = {
        "duration_seconds": round(duration_s, 1),
        "fps": round(fs, 2),
        "frames_total": int(total_frames),
        "frames_with_face": int(valid_frames),

        "heart_rate_bpm": round(float(hr_bpm), 1) if hr_bpm else None,
        "heart_rate_valid": bool(hr_valid),

        "rr_count": int(len(rr)) if rr.size else 0,
        "hrv_sdnn_ms": round(float(hrv_sdnn), 1) if hrv_sdnn else None,
        "hrv_valid": bool(hrv_valid),

        "signal_quality_score": float(signal_quality_score),   # 0..10
        "confidence_percent": int(confidence),                 # 0..100
        "motion_level": motion_level,
        "lighting_level": lighting_level,

        "roi_weights": {
            "forehead": float(weights[0]),
            "left_cheek": float(weights[1]),
            "right_cheek": float(weights[2]),
        },
        "notes": (
            "Heart Rate is an rPPG estimate. HRV and Relaxation indicators are experimental and shown only "
            "when signal quality and duration meet thresholds. Wellness/research use only."
        ),
    }

    # -----------------------------
    # Report HTML (local references to plots)
    # -----------------------------
    report_path = os.path.join(out_dir, "report.html")

    hr_text = f'{summary["heart_rate_bpm"]} BPM' if summary["heart_rate_valid"] else "Not reliable (low confidence)"
    hrv_text = f'{summary["hrv_sdnn_ms"]} ms (SDNN)' if summary["hrv_valid"] else "Not reliable / Not computed"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>rPPG Session Report</title>
<style>
  body{{font-family:Arial, sans-serif; padding:24px; max-width:980px; margin:auto}}
  .card{{border:1px solid #ddd; border-radius:14px; padding:16px; margin:12px 0}}
  .grid{{display:grid; grid-template-columns: 1fr 1fr; gap:10px}}
  .k{{color:#666; font-size:12px}}
  .v{{font-size:18px; font-weight:700}}
  img{{max-width:100%; border:1px solid #eee; border-radius:12px}}
  small{{color:#666}}
  .pill{{display:inline-block; padding:4px 10px; border:1px solid #aaa; border-radius:999px; font-size:12px; margin-right:6px}}
</style>
</head>
<body>
<h2>AI-Powered Vision Health Analytics (rPPG)</h2>

<div class="card">
  <div class="pill">Duration: <b>{summary["duration_seconds"]}s</b></div>
  <div class="pill">Confidence: <b>{summary["confidence_percent"]}%</b></div>
  <div class="pill">Signal Quality: <b>{summary["signal_quality_score"]}/10</b></div>
  <div class="pill">Motion: <b>{summary["motion_level"]}</b></div>
  <div class="pill">Lighting: <b>{summary["lighting_level"]}</b></div>
</div>

<div class="card">
  <h3>Core Metrics</h3>
  <div class="grid">
    <div><div class="k">Heart Rate (estimate)</div><div class="v">{hr_text}</div></div>
    <div><div class="k">HRV (SDNN) — experimental</div><div class="v">{hrv_text}</div></div>
  </div>
  <small>
    These metrics are generated via non-contact rPPG from a standard webcam and are intended for wellness/research demonstration only.
    Not a medical diagnosis.
  </small>
</div>

<div class="card">
  <h3>Signal Evidence</h3>
  <p class="k">Waveform (filtered, fused ROI)</p>
  <img src="waveform.png" alt="Waveform">
  <p class="k">PSD Spectrum (Welch) — peak indicates HR band</p>
  <img src="psd.png" alt="PSD">
  <p class="k">RR intervals (beat-to-beat) — used for HRV when valid</p>
  <img src="rr_intervals.png" alt="RR intervals">
</div>

<div class="card">
  <h3>System Notes</h3>
  <ul>
    <li>ROI fusion weights: forehead={summary["roi_weights"]["forehead"]:.2f}, left={summary["roi_weights"]["left_cheek"]:.2f}, right={summary["roi_weights"]["right_cheek"]:.2f}</li>
    <li>Frames with detected face: {summary["frames_with_face"]} / {summary["frames_total"]}</li>
    <li>If confidence is low, retake under brighter, stable lighting and minimize head movement.</li>
  </ul>
</div>

<div class="card">
  <h3>Disclaimer</h3>
  <small>
    This output is for informational/wellness and research demonstration only. Do not use it for medical decisions.
    Consult qualified professionals for health concerns.
  </small>
</div>

</body>
</html>""")

    return ProcessedArtifacts(
        summary=summary,
        plot_paths=[wave_path, psd_path, rr_path],
        report_html_path=report_path,
    )