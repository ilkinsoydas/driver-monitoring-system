from pathlib import Path
import math
import cv2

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
        
if __name__ == "__main__":
    metadata = get_video_metadata(
        "data/raw/sust-ddd/not drowsiness/n_790mp4.mp4"
    )

    print(metadata)

    assert metadata["fps"] > 0
    assert metadata["frame_count"] == 300
    assert abs(metadata["duration_seconds"] - 10.01) < 0.05

    print("All tests passed.")