import numpy as np
import cv2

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







if __name__ == "__main__":
    import cv2
    import matplotlib.pyplot as plt

    from face_detection import create_face_detector, detect_faces, select_face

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
        box = select_face(detect_faces(frame, detector))

    if box is None:
        raise RuntimeError("Test karesinde yüz bulunamadı.")

    expanded_box = expand_bounding_box(
        box, frame.shape[1], frame.shape[0], margin=0.2
    )
    face = crop_face(frame, box, margin=0.2)
    resized_face = resize_face(face)

    assert resized_face.shape == (224, 224, 3)
    assert resized_face.dtype == face.dtype

    print("Resize sonrası boyut:", resized_face.shape)

    x, y, width, height = expanded_box
    assert 0 <= x < x + width <= frame.shape[1]
    assert 0 <= y < y + height <= frame.shape[0]
    assert face.shape[:2] == (height, width)
    assert face.dtype == frame.dtype

    print("Orijinal kutu:", box)
    print("Genişletilmiş kutu:", expanded_box)
    print("Kırpılan görüntünün boyutu:", face.shape)

    preview = frame.copy()
    cv2.rectangle(
        preview, (x, y), (x + width, y + height), (0, 255, 0), 2
    )

    fig, axes = plt.subplots(1, 2, figsize=(9, 6))
    axes[0].imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Genişletilmiş kutu")
    axes[1].imshow(cv2.cvtColor(resized_face, cv2.COLOR_BGR2RGB))
    axes[1].set_title("224 × 224 yüz")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

