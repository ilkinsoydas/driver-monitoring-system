import numpy as np


FEATURE_NAMES = (
    "ear",
    "mar",
    "valid",
    "ear_velocity",
    "mar_velocity",
    "ear_rolling_mean",
    "mar_rolling_mean",
    "eye_closure_ratio",
    "eye_closure_duration",
)


def extract_temporal_features(
    values: np.ndarray,
    valid: np.ndarray,
    ear_threshold: float,
    fps: int = 10,
) -> np.ndarray:

    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)

    if values.shape != (100, 2) or valid.shape != (100,):
        raise ValueError("Geçersiz özellik boyutu.")

    if not np.isfinite(values[valid]).all():
        raise ValueError("Geçersiz ölçüm değerleri.")

    if not np.isfinite(ear_threshold) or ear_threshold <= 0:
        raise ValueError("Geçersiz EAR eşiği.")

    ear = values[:, 0]
    mar = values[:, 1]

    features = np.full((100, 9), np.nan, dtype=np.float64)

    features[valid, 0] = ear[valid]
    features[valid, 1] = mar[valid]
    features[:, 2] = valid.astype(float)

    closed = valid & (ear < ear_threshold)
    closure_duration = 0.0

    for t in range(100):

        if not valid[t]:
            closure_duration = 0.0
            continue

        
        if t > 0 and valid[t - 1]:
            features[t, 3] = (ear[t] - ear[t - 1]) * fps
            features[t, 4] = (mar[t] - mar[t - 1]) * fps

        
        start = max(0, t - fps + 1)
        mask = valid[start:t + 1]

        features[t, 5] = ear[start:t + 1][mask].mean()
        features[t, 6] = mar[start:t + 1][mask].mean()

        
        start = max(0, t - 3 * fps + 1)
        mask = valid[start:t + 1]

        features[t, 7] = (
            closed[start:t + 1].sum() / mask.sum()
        )

        
        if closed[t]:
            closure_duration += 1.0 / fps
        else:
            closure_duration = 0.0

        features[t, 8] = closure_duration

    return features

class TemporalFeatureScaler:

    def __init__(self):
        self.lower = None
        self.upper = None
        self.ear_threshold = None
        self.mean = None
        self.std = None

    def fit(self, reader, train_samples):

        train_samples = list(train_samples)

        if not train_samples:
            raise ValueError("Eğitim kümesi boş.")

        raw_samples = [
            (*reader.raw(video_id), label)
            for video_id, label in train_samples
        ]

       
        valid_values = np.concatenate([
            values[valid]
            for values, valid, _ in raw_samples
        ])

        self.lower = np.percentile(valid_values, 0.5, axis=0)
        self.upper = np.percentile(valid_values, 99.5, axis=0)

        
        normal_ear = np.concatenate([
            values[valid, 0]
            for values, valid, label in raw_samples
            if label == 0
        ])

        if normal_ear.size == 0:
            raise ValueError("Geçerli normal EAR ölçümü yok.")

        self.ear_threshold = float(
            np.percentile(normal_ear, 10)
        )


        all_features = np.concatenate([
            self._extract(values, valid)
            for values, valid, _ in raw_samples
        ])


        self.mean = np.nanmean(all_features, axis=0)
        self.std = np.nanstd(all_features, axis=0)

        self.std = np.where(self.std > 1e-8, self.std, 1.0)

        self.mean[2] = 0.0
        self.std[2] = 1.0

        if not (
            np.isfinite(self.mean).all()
            and np.isfinite(self.std).all()
        ):
            raise ValueError("Geçersiz standardizasyon parametreleri.")

        return self

    def _extract(self, values, valid):

        clipped = np.clip(values, self.lower, self.upper)

        return extract_temporal_features(
            clipped,
            valid,
            ear_threshold=self.ear_threshold,
        )

    def transform(self, values, valid):

        if self.mean is None:
            raise RuntimeError("Scaler henüz fit edilmedi.")

        features = self._extract(values, valid)

        features = (features - self.mean) / self.std

        # Hesaplanamayan özellikleri standardizasyon sonrası doldur
        features[np.isnan(features)] = 0.0

        if not np.isfinite(features).all():
            raise ValueError("Sonlu olmayan özellik bulundu.")

        return features.astype(np.float32)