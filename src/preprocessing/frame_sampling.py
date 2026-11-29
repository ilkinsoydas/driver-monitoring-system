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
        
if __name__ == "__main__":
    metadata = get_video_metadata(
        "data/raw/sust-ddd/not drowsiness/n_790mp4.mp4"
    )

    print(metadata)

    assert metadata["fps"] > 0
    assert metadata["frame_count"] == 300
    assert abs(metadata["duration_seconds"] - 10.01) < 0.05

    print("All tests passed.")
    
    
test_cases = [
    (25.0, 250, 248),
    (29.97, 300, 297),
    (30.0, 300, 297),
    (60.0, 600, 594),
]

for fps, total_frames, expected_last in test_cases:
    indices = calculate_frame_indices(fps, total_frames)

    assert len(indices) == 100
    assert indices[0] == 0
    assert indices[-1] == expected_last
    assert all(a < b for a, b in zip(indices, indices[1:]))
    assert all(0 <= index < total_frames for index in indices)

    
    assert all(
        abs(index / fps - i / 10) <= 0.5 / fps + 1e-9
        for i, index in enumerate(indices)
    )

    print(f"{fps} FPS → {len(indices)} indeks | İlk 6: {indices[:6]} | Son: {indices[-1]}")


invalid_cases = [
    {"original_fps": 0, "total_frames": 300},
    {"original_fps": 30, "total_frames": 0},
    {"original_fps": 30, "total_frames": 300, "target_fps": 60},
    {"original_fps": 30, "total_frames": 300, "window_seconds": -1},
    {"original_fps": 30, "total_frames": 300, "window_seconds": 0.15},
    {"original_fps": 30, "total_frames": 200},
]

for parameters in invalid_cases:
    try:
        calculate_frame_indices(**parameters)
    except ValueError as error:
        print("Beklenen hata:", error)
    else:
        raise AssertionError(f"Hata bekleniyordu: {parameters}")    