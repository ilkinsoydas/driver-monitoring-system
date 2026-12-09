from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from mediapipe.tasks.python import BaseOptions, vision
from mediapipe.tasks.python.vision.face_detector import FaceDetector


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
    
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    model_path = "outputs/eda/face_comparison/blaze_face_short_range.tflite"
    video_path = "data/raw/sust-ddd/not drowsiness/n_790mp4.mp4"

    cap = cv2.VideoCapture(video_path)
    try:
        success, frame = cap.read()
        if not success:
            raise RuntimeError(f"İlk kare okunamadı: {video_path}")
    finally:
        cap.release()

    with create_face_detector(model_path) as detector:
        boxes = detect_faces(frame, detector)

    print("Tespit edilen yüz sayısı:", len(boxes))

    preview = frame.copy()

    for index, (x, y, width, height) in enumerate(boxes, start=1):
        print(f"Yüz {index}: x={x}, y={y}, width={width}, height={height}")
        assert width > 0 and height > 0

        cv2.rectangle(
            preview,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            2,
        )

    plt.figure(figsize=(5, 7))
    plt.imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()
    
    # Tek yüz
    assert select_face([(100, 200, 80, 90)]) == (100, 200, 80, 90)

    # Birden fazla yüz
    assert select_face([
        (100, 200, 80, 90),
        (300, 250, 150, 160)
    ]) == (300, 250, 150, 160)

    # Yüz bulunamaması
    assert select_face([]) is None

    print("Face selection tests passed.")
    