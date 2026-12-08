from pathlib import Path

import cv2
from mediapipe.tasks.python.vision.face_detector import FaceDetector

from frame_sampling import sample_frames
from face_detection import detect_faces, select_face
from face_cropping import crop_face, resize_face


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
    missing_indices = []

    for index, frame in enumerate(frames):
        box = select_face(detect_faces(frame, detector))

        if box is None:
            faces.append(None)
            missing_indices.append(index)
            continue

        face = crop_face(frame, box, margin=0.2)
        face = resize_face(face, size=(224, 224))
        faces.append(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))

    return {
        "faces": faces,
        "missing_indices": missing_indices,
        "missing_count": len(missing_indices),
    }
    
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

