from __future__ import annotations

import os, re, io, json, time, hashlib, zipfile, random, math, subprocess, sys, tempfile, warnings
from pathlib import Path
import numpy as np
import torch
from torch import nn
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(min(4, os.cpu_count() or 1))
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


import cv2, mediapipe as mp, imageio_ffmpeg
from mediapipe.tasks.python import BaseOptions,vision
FaceDetector=vision.FaceDetector

def get_video_metadata(video_path: str | Path) -> dict:
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    cap = cv2.VideoCapture(str(video_path))
    
    try:
        if not cap.isOpened():
            raise RuntimeError("Failed to open video file: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS value: {fps}, {video_path}")
        
        if (
            not math.isfinite(frame_count)
            or frame_count < 1
            or not frame_count.is_integer()
        ):
            raise ValueError(
                f"Unsupported frame count ({frame_count}): {video_path}"
            )

        frame_count = int(frame_count)
        duration_seconds = frame_count / fps

        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError(
                f"Unsupported video duration ({duration_seconds}): {video_path}"
            )

        return {
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": duration_seconds,
        }
    finally:
        cap.release()

def calculate_frame_indices(
    original_fps: float,
    total_frames: int,
    target_fps: float = 10.0,
    window_seconds: float = 10.0,
) -> list[int]:

    if any(
        not math.isfinite(value) or value <= 0
        for value in (original_fps, target_fps, window_seconds)
    ):
        raise ValueError("FPS and window duration must be positive and finite.")

    if total_frames <= 0:
        raise ValueError("Total frame count must be positive.")

    if target_fps > original_fps:
        raise ValueError("Target FPS cannot exceed original FPS.")

    expected_count = target_fps * window_seconds
    sample_count = round(expected_count)

    if sample_count < 1 or not math.isclose(
        expected_count, sample_count, rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError("Invalid target frame count.")

    time_points = [
        i / target_fps
        for i in range(sample_count)
    ]

    indices = [
        math.floor(time * original_fps + 0.5)
        for time in time_points
    ]

    if indices[-1] >= total_frames:
        raise ValueError("Frame indices exceed video boundaries.")

    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate frame indices detected.")

    return indices

def sample_frames(
    video_path: str | Path,
    target_fps: float = 10.0,
    window_seconds: float = 10.0,
) -> np.ndarray:
    
    metadata = get_video_metadata(video_path)
    indices = calculate_frame_indices(
        original_fps=metadata["fps"],
        total_frames=metadata["frame_count"],
        target_fps=target_fps,
        window_seconds=window_seconds,
    )
    
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    next_target = 0
    
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        for frame_index in range(indices[-1] + 1):
            success, frame = cap.read()

            if not success:
                raise RuntimeError(
                    f"Kare okunamadı: {frame_index}. "
                    f"Toplanan hedef kare: {len(frames)}/{len(indices)}. "
                    f"Video: {video_path}"
                )

            if frame_index == indices[next_target]:
                frames.append(frame)
                next_target += 1
    finally:
        cap.release()

    return np.stack(frames)

def create_face_detector(
    model_path: str | Path,
    min_detection_confidence: float = 0.5,
) -> FaceDetector:
    options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=min_detection_confidence,
    )

    return FaceDetector.create_from_options(options)

def detect_faces(
    frame: np.ndarray,
    detector: FaceDetector,
) -> list[tuple[int, int, int, int]]:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    result = detector.detect(image)

    return [
        (
            detection.bounding_box.origin_x,
            detection.bounding_box.origin_y,
            detection.bounding_box.width,
            detection.bounding_box.height,
        )
        for detection in result.detections
    ]
    
def select_face(
    boxes: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int] | None:
    return max(boxes, key=lambda box: box[2] * box[3], default=None)

def expand_bounding_box(
    box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    margin: float = 0.2,
) -> tuple[int, int, int, int]:
    x, y, width, height = box

    margin_x = round(width * margin)
    margin_y = round(height * margin)

    x1 = max(0, min(image_width, x - margin_x))
    y1 = max(0, min(image_height, y - margin_y))
    x2 = max(0, min(image_width, x + width + margin_x))
    y2 = max(0, min(image_height, y + height + margin_y))

    return x1, y1, x2 - x1, y2 - y1


def crop_face(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    margin: float = 0.2,
) -> np.ndarray:
    image_height, image_width = frame.shape[:2]
    x, y, width, height = expand_bounding_box(
        box, image_width, image_height, margin
    )

    if width <= 0 or height <= 0:
        raise ValueError("Bounding box görüntü içinde geçerli bir alan oluşturmuyor.")

    return frame[y:y + height, x:x + width].copy()


def resize_face(
    face: np.ndarray,
    size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    height, width = face.shape[:2]
    interpolation = (
        cv2.INTER_AREA
        if size[0] <= width and size[1] <= height
        else cv2.INTER_LINEAR
    )

    return cv2.resize(face, size, interpolation=interpolation)

def fill_missing_faces(faces: list) -> dict:
    valid_indices = [
        index for index, face in enumerate(faces) if face is not None
    ]
    missing_indices = [
        index for index, face in enumerate(faces) if face is None
    ]

    current_run = 0
    max_missing_run = 0

    for face in faces:
        current_run = current_run + 1 if face is None else 0
        max_missing_run = max(max_missing_run, current_run)

    reasons = []
    if len(missing_indices) > 10:
        reasons.append("Toplam eksik kare sayısı 10'u aşıyor.")
    if max_missing_run > 6:
        reasons.append("Ardışık eksik kare sayısı 6'yı aşıyor.")
    if not valid_indices:
        reasons.append("Geçerli yüz görüntüsü bulunamadı.")

    filled_faces = faces.copy()

    if valid_indices:
        for index in missing_indices:
            nearest = min(
                valid_indices,
                key=lambda valid: (abs(valid - index), valid),
            )
            filled_faces[index] = faces[nearest].copy()

    return {
        "faces": filled_faces,
        "missing_indices": missing_indices,
        "missing_count": len(missing_indices),
        "max_consecutive_missing": max_missing_run,
        "is_problematic": bool(reasons),
        "reasons": reasons,
    }

def preprocess_video(
    video_path: str | Path,
    detector: FaceDetector,
) -> dict:
    frames = sample_frames(
        video_path,
        target_fps=10.0,
        window_seconds=10.0,
    )

    faces = []

    for frame in frames:
        box = select_face(detect_faces(frame, detector))

        if box is None:
            faces.append(None)
            continue

        face = crop_face(frame, box, margin=0.2)
        face = resize_face(face, size=(224, 224))
        faces.append(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))

    return fill_missing_faces(faces)

def save_processed_video(
    faces: list[np.ndarray],
    output_path: str | Path,
) -> None:
    frames = np.stack(faces)

    if frames.dtype != np.uint8 or frames.shape != (100, 224, 224, 3):
        raise ValueError(
            "Girdi, 224 × 224 × 3 boyutunda 100 RGB uint8 kare içermeli."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner", "-loglevel", "error",
        "-n",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", "224x224",
        "-r", "10",
        "-i", "pipe:0",
        "-an",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "15",
        "-pix_fmt", "yuv420p",
        "-threads", "1",
        "-f", "mp4",
        str(output_path),
    ]

    result = subprocess.run(
        command,
        input=frames.tobytes(),
        capture_output=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Video kaydedilemedi:\n"
            + result.stderr.decode(errors="replace")
        )

_VIDEO_SHAPE = (100,224,224,3)
def decode(path):
    from types import SimpleNamespace
    sample = SimpleNamespace(path=path,label=None)
    capture = cv2.VideoCapture(str(sample.path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open processed video: {sample.path}")

    frames: list[np.ndarray] = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if len(frames) >= _VIDEO_SHAPE[0]:
                raise ValueError(
                    f"Expected exactly {_VIDEO_SHAPE[0]} frames, "
                    f"got more in {sample.path}"
                )
            if frame is None or frame.shape != _VIDEO_SHAPE[1:]:
                raise ValueError(
                    f"Expected frame shape {_VIDEO_SHAPE[1:]}, "
                    f"got {None if frame is None else frame.shape} "
                    f"in {sample.path}"
                )
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()

    if len(frames) != _VIDEO_SHAPE[0]:
        raise ValueError(
            f"Expected {_VIDEO_SHAPE[0]} frames, got {len(frames)} "
            f"in {sample.path}"
        )

    clip = torch.from_numpy(np.stack(frames))
    clip = clip.permute(0, 3, 1, 2).to(dtype=torch.float32).div_(255.0)
    return clip

FRAMES = np.arange(100)
TIMES = FRAMES / 10
EYE_A = (33, 133, 160, 144, 158, 153)
EYE_B = (362, 263, 385, 380, 387, 373)
MOUTH = (78, 308, 13, 14)
RECIPE = {
    "schema": 1, "decoder": "DriverVideoDataset RGB float32 -> round(rgb*255) uint8",
    "mode": "VIDEO/one face/new tracker per clip", "fps": 10,
    "formula": "pixel XY; mean vertical Euclidean / horizontal Euclidean; mean eye ratios; width > 1e-8",
    "eye_a": list(EYE_A), "eye_b": list(EYE_B), "mouth": list(MOUTH),
}


def file_sha(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def cache_spec(model_path):
    import mediapipe as mp

    return {"recipe": RECIPE, "model_sha256": file_sha(model_path), "mediapipe": mp.__version__}

def ratio(points, horizontal, vertical):
    width = np.linalg.norm(points[horizontal[0]] - points[horizontal[1]])
    if width <= 1e-8:
        return math.nan
    heights = [np.linalg.norm(points[top] - points[bottom]) for top, bottom in vertical]
    return float(np.mean(heights) / width)


def analyze_clip(clip, model_path, xy=None):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if tuple(clip.shape) != (100, 3, 224, 224):
        raise ValueError(f"Beklenmeyen klip boyutu: {clip.shape}")
    rgb = clip.permute(0, 2, 3, 1).mul(255).round().to(torch.uint8).contiguous().numpy()
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
    )
    values = np.full((100, 2), np.nan, dtype=np.float64)
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for frame, seconds in enumerate(TIMES):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb[frame])
            result = landmarker.detect_for_video(image, round(seconds * 1000))
            if result.face_landmarks:
                points = np.array([(p.x * rgb.shape[2], p.y * rgb.shape[1])
                                   for p in result.face_landmarks[0]])
                if xy is not None:
                    xy[frame] = points
                right = ratio(points, EYE_A[:2], [EYE_A[2:4], EYE_A[4:6]])
                left = ratio(points, EYE_B[:2], [EYE_B[2:4], EYE_B[4:6]])
                mar = ratio(points, MOUTH[:2], [MOUTH[2:]])
                ear = (left + right) / 2
                if np.isfinite([ear, mar]).all():
                    values[frame] = ear, mar
    return values

def extract_features(ear,mar,ok):
    e,m,mask=[np.asarray(a,dtype=np.float32).reshape(-1) for a in (ear,mar,ok)]
    if any(len(a)!=100 for a in (e,m,mask)):
        raise ValueError('Her özellik tam 100 kare içermeli')
    valid=(mask==1)&np.isfinite(e)&np.isfinite(m)
    if not valid.any():
        raise ValueError('Geçerli ölçüm içermeyen klip saptandı')
    ratio=np.ones(100,dtype=np.float32)
    ref=np.percentile(e[valid],90) if valid.sum()>=10 else 0.
    if ref>1e-6:
        ratio[valid]=e[valid]/ref
    x=np.column_stack((e,m,valid,ratio)).astype('float32')
    x[~valid]=0.
    return x

def prepare_raw(path,output):
    info=get_video_metadata(path)
    if not 10<=info['duration_seconds']<=10.04 or not 25<=info['fps']<=60.01:
        warnings.warn('Süre veya hız eğitim aralığı dışında. İlk 10 saniye örneklenir.')
    cap=cv2.VideoCapture(str(path))
    wh=tuple(int(cap.get(i)) for i in (3,4))
    cap.release()
    if wh!=(720,1280):
        warnings.warn('Eğitim klipleri 720 × 1280 piksel boyutundaydı.')
    print(info,wh)
    with create_face_detector(det) as detector:
        result=preprocess_video(path,detector)
    if result['is_problematic']:
        raise ValueError(result['reasons'])
    save_processed_video(result['faces'],output)
    return result['missing_indices']

def measure(path):
    clip=decode(path)
    xy={}
    values=analyze_clip(clip,task,xy)
    x=extract_features(*values.T,np.isfinite(values).all(1))
    return x,xy,clip.permute(0,2,3,1).mul(255).round().byte().numpy()


CONT=[0,1,3]
def fit_stats(train):
    a=train[train[:,:,2]==1][:,CONT].astype('float64')
    return {'mean':a.mean(0).tolist(),'std':np.maximum(a.std(0),1e-6).tolist()}

def transform(x,stats):
    a=x.copy()
    a[:,:,CONT]=(a[:,:,CONT]-np.array(stats['mean']))/np.array(stats['std'])
    a[a[:,:,2]==0]=0.
    if not np.isfinite(a).all():
        raise ValueError('Ölçekleme sırasında sonlu olmayan değer')
    return a

class Branch(nn.Module):
    def __init__(self,attn,cfg):
        super().__init__()
        h=cfg['hidden']
        self.seq=nn.LSTM(4,h,num_layers=2,batch_first=True,dropout=cfg['dropout'])
        self.attn=nn.Sequential(nn.Linear(h,32),nn.Tanh(),nn.Linear(32,1,bias=False)) if attn else None
        self.out=nn.Sequential(nn.Dropout(cfg['dropout']),nn.Linear(h,1))
    def forward(self,x):
        h,_=self.seq(x)
        if self.attn is None:
            pooled=h[:,-1,:]
        else:
            s=self.attn(h).squeeze(-1).masked_fill(x[:,:,2]<0.5,-torch.inf)
            pooled=(s.softmax(1).unsqueeze(-1)*h).sum(1)
        return self.out(pooled).squeeze(-1)

class Pair(nn.Module):
    def __init__(self,last,attn):
        super().__init__()
        self.last,self.attn=last,attn
    def forward(self,x):
        a,b=self.last(x),self.attn(x)
        return torch.maximum(a,b),a,b


def unpack(b):
    net=Pair(Branch(False,b['cfg']),Branch(True,b['cfg']))
    net.load_state_dict(b['state'],strict=True)
    return net.to(DEVICE).eval()


@torch.inference_mode()
def fold_scores(net,item,x):
    parts=[]
    for batch in torch.from_numpy(transform(x,item['stats'])).split(32):
        _,a,b=net(batch.to(DEVICE))
        p,q=a.sigmoid(),b.sigmoid()
        parts.append(torch.stack([p,q,torch.maximum(p,q)],1).cpu().numpy())
    return np.concatenate(parts).astype(float)

def ensemble(nets,bundles,x):
    values=np.stack([fold_scores(net,item,x) for net,item in zip(nets,bundles)],axis=1)
    assert values.shape==(len(x),4,3) and np.isfinite(values).all()
    return values,values[:,:,2].mean(axis=1)


def open_package(folder):
    global task,det
    folder=Path(folder)
    pack=torch.load(folder/'final_driver_drowsiness_model.pt',map_location='cpu',weights_only=True)
    cfg=pack['config']
    task,det=folder/'face_landmarker.task',folder/'blaze_face_short_range.tflite'
    if cache_spec(task)!=cfg['extraction'] or file_sha(det)!=cfg['detector_sha256']:
        raise ValueError('Özellik sürümü veya MediaPipe modeli farklı')
    return [unpack(b) for b in pack['folds']],pack['folds'],cfg

def predict_video(video_path,folder=None):
    nets,bundles,cfg=open_package(folder or Path(__file__).parent)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'video.mp4'
        prepare_raw(video_path,path)
        x,_,_=measure(path)
    parts,p=ensemble(nets,bundles,x[None])
    threshold=cfg['threshold']
    return dict(folds=parts[0].tolist(),score=float(p[0]),threshold=threshold,
                label=cfg['classes'][int(p[0]>=threshold)])

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='22A ile klip sınıflandırma')
    parser.add_argument('video')
    print(json.dumps(predict_video(parser.parse_args().video),ensure_ascii=False,indent=2))

