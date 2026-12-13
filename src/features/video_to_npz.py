"""Tek videodan MediaPipe göz ve ağız ölçümleri. Örnek: python video_to_npz.py klip.mp4"""
from pathlib import Path
import argparse
import hashlib
import math
import os
import tempfile
import time
from urllib.request import urlopen

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

URL = ("https://storage.googleapis.com/mediapipe-models/"
       "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
SHA = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def model_bytes(path):
    """Modeli ilk kullanımda indir. Video bilgisayardan çıkmaz."""
    if path is not None:
        return Path(path).read_bytes()
    path = Path(__file__).resolve().with_name("face_landmarker.task")
    if path.is_file():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Model dosyasının özeti uyuşmuyor. Özel model için --model kullan.")
    if not path.exists():
        path.write_bytes(data)
    return data


# Sıra: yatay uçlar, ardından iki üst-alt nokta çifti.
EYE_A = (33, 133, 160, 144, 158, 153)
EYE_B = (362, 263, 385, 380, 387, 373)

def ratio(points, horizontal, vertical):
    width = np.linalg.norm(points[horizontal[0]] - points[horizontal[1]])
    if width <= 1e-8:
        return math.nan
    heights = [np.linalg.norm(points[top] - points[bottom]) for top, bottom in vertical]
    return float(np.mean(heights) / width)

def measure(points):
    right = ratio(points, EYE_A[:2], [EYE_A[2:4], EYE_A[4:6]])
    left = ratio(points, EYE_B[:2], [EYE_B[2:4], EYE_B[4:6]])
    mouth = ratio(points, (78, 308), [(13, 14)])
    return left, right, (left + right) / 2, mouth

def video_to_npz(video, output=None, *, video_id=None, model=None, all_frames=False):
    """22A için varsayılan 100 kare. all_frames=True ile her kareyi işle."""
    video = Path(video)
    output = Path(output) if output else video.with_suffix(".npz")
    if not video.is_file():
        raise FileNotFoundError(video)
    if output.suffix.lower() != ".npz":
        raise ValueError("Çıktı dosyası .npz uzantılı olmalı.")
    if output.exists():
        raise FileExistsError(f"Çıktı zaten var. -o ile başka bir yol seç. {output}")
    with video.open("rb") as f:
        source_sha = hashlib.file_digest(f, "sha256").hexdigest()
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model_bytes(model)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1)
    start = time.perf_counter()
    cap = cv2.VideoCapture(str(video))
    rows = []
    try:
        if not cap.isOpened():
            raise ValueError(f"Video açılamadı. {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0 < fps <= 1000:
            raise ValueError("Geçerli sabit FPS bilgisi gerekli.")
        # Kare sayısını çözerek belirle. Bazı kapsayıcılarda başlıktaki sayı hatalıdır.
        wanted = None
        if not all_frames:
            n = 0
            while cap.grab():
                n += 1
            if n < 100:
                raise ValueError(f"{n} kare var. Kısa videoda --all-frames kullan.")
            wanted = set((np.arange(100, dtype=np.int64) * n // 100).tolist())
            cap.release()
            cap = cv2.VideoCapture(str(video))
        i = 0
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = cap.read()
                if not success:
                    break
                idx = i
                i += 1
                if wanted is not None and idx not in wanted:
                    continue
                seconds = idx / fps
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(img, round(seconds * 1000))
                values = (math.nan,) * 4
                found = bool(result.face_landmarks)
                if found:
                    height, width = frame.shape[:2]
                    xy = np.array([(p.x * width, p.y * height) for p in result.face_landmarks[0]])
                    values = measure(xy)
                rows.append((idx, seconds, found, *values))
    finally:
        cap.release()
    if not rows or (not all_frames and len(rows) != 100):
        raise RuntimeError(f"Video eksik okundu. İşlenen kare sayısı {len(rows)}.")
    frame, seconds, found, left, right, ear, mar = np.asarray(rows).T
    valid = (found == 1) & np.isfinite(ear) & np.isfinite(mar)
    if not valid.any():
        raise ValueError("Hiçbir karede geçerli yüz ölçümü alınamadı. NPZ yazılmadı.")
    fields = dict(
        video_id=str(video_id or video.name), frame=frame.astype(np.int32),
        time_s=seconds, landmark_ok=found.astype(np.uint8),
        ear_left=left.astype(np.float32), ear_right=right.astype(np.float32),
        ear_mean=ear.astype(np.float32), mar=mar.astype(np.float32),
        source_sha=source_sha, version="pilot_video_npz_v1", fps=fps,
        mediapipe_version=str(mp.__version__),
        extraction_seconds=time.perf_counter()-start)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        np.savez_compressed(temp, **fields)
        with np.load(temp, allow_pickle=False) as check:
            for name in ("ear_mean", "mar", "landmark_ok", "frame", "time_s"):
                if check[name].shape != (len(rows),):
                    raise RuntimeError("NPZ boyutu doğrulanamadı.")
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{output} | {len(rows)} kare | {int(valid.sum())} geçerli ölçüm")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MediaPipe ile video → EAR ve MAR → NPZ")
    parser.add_argument("video", help="Girdi video yolu")
    parser.add_argument("-o", "--output", help="Çıktı yolu, ör. sonuc.npz")
    parser.add_argument("--model", help="Yerel face_landmarker.task dosyasının yolu")
    parser.add_argument("--video-id", help="Projede kullanılan göreli video kimliği")
    parser.add_argument("--all-frames", action="store_true", help="100 kareye örneklemeden tüm kareleri işle")
    try:
        video_to_npz(**vars(parser.parse_args()))
    except (OSError, RuntimeError, ValueError) as e:
        parser.exit(1, f"Hata: {e}\n")
