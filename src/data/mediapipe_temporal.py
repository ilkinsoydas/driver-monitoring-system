"""Causal MediaPipe sequences and training-fold EAR calibration."""

import numpy as np

FPS = 10
WINDOW = 5
PERCLOS_WINDOW = 2 * FPS
OPEN_REFERENCE_RATIO = 0.8
TEMPORAL_FEATURES = ("rolling-ear-mean", "perclos", "closure-duration")


def closure_threshold(training: list[tuple[str, int, np.ndarray]]) -> float:
    """Use 80% of the median driver-level normal-training EAR median."""
    by_driver: dict[str, list[np.ndarray]] = {}
    for driver, label, valid_ear in training:
        if label == 0 and valid_ear.size:
            by_driver.setdefault(driver, []).append(valid_ear)
    if not by_driver:
        raise ValueError("No valid normal training EAR observations")
    return float(OPEN_REFERENCE_RATIO * np.median([
        np.median(np.concatenate(clips)) for clips in by_driver.values()
    ]))


def temporal_channels(ear: np.ndarray, valid: np.ndarray, threshold: float) -> np.ndarray:
    """Compute causal channels; unavailable measurements remain NaN until scaling."""
    indices = np.arange(len(ear))
    closed = valid & (ear < threshold)
    last_break = np.maximum.accumulate(np.where(closed, -1, indices))
    duration = np.where(valid, (indices - last_break) / FPS, np.nan)

    starts = np.maximum(0, indices + 1 - PERCLOS_WINDOW)
    valid_count = np.r_[0, np.cumsum(valid)]
    closed_count = np.r_[0, np.cumsum(closed)]
    denominator = valid_count[1:] - valid_count[starts]
    perclos = np.divide(closed_count[1:] - closed_count[starts], denominator,
                        out=np.full(len(ear), np.nan), where=valid & (denominator > 0))

    rolling_mean = np.full(len(ear), np.nan)
    if len(ear) >= WINDOW:
        windows = np.lib.stride_tricks.sliding_window_view(ear, WINDOW)
        complete = np.lib.stride_tricks.sliding_window_view(valid, WINDOW).all(axis=1)
        rolling_mean[WINDOW - 1:][complete] = windows[complete].mean(axis=1)
    return np.column_stack((rolling_mean, perclos, duration))
