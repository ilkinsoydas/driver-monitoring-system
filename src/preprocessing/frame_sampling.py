from pathlib import Path
import math
import cv2
import numpy as np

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

        
