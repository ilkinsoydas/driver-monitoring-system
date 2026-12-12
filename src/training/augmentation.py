"""Online spatial and photometric augmentation for batches of RGB video clips."""

from math import cos, radians, sin

import torch
from torch import Tensor
from torch.nn import functional as F


class VideoAugmentation:
    """Apply independently sampled transforms to each [time, 3, H, W] clip."""

    def __init__(self, seed: int) -> None:
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def __call__(self, clips: Tensor) -> Tensor:
        """Return [batch, time, 3, H, W] clips in the original frame order."""
        decisions = torch.rand((len(clips), 4), generator=self.generator).lt(0.5).tolist()
        parameters = torch.rand((len(clips), 3), generator=self.generator).tolist()
        augmented = []
        for clip, (flip, rotate, brighten, contrast), (angle, brightness, factor) in zip(
            clips, decisions, parameters
        ):
            if flip:
                clip = clip.flip(-1)
            if rotate:
                clip = self._rotate(clip, -10.0 + 20.0 * angle)
            if brighten:
                clip = (clip * (0.8 + 0.4 * brightness)).clamp(0.0, 1.0)
            if contrast:
                # Use one luminance reference across the entire clip.
                red, green, blue = clip.mean(dim=(0, 2, 3)).unbind()
                center = 0.299 * red + 0.587 * green + 0.114 * blue
                clip = torch.lerp(center, clip, 0.8 + 0.4 * factor).clamp(0.0, 1.0)
            augmented.append(clip)
        return torch.stack(augmented)

    @staticmethod
    def _rotate(clip: Tensor, degrees: float) -> Tensor:
        height, width = clip.shape[-2:]
        angle = radians(degrees)
        cosine, sine = cos(angle), sin(angle)
        theta = clip.new_tensor([[
            [cosine, -sine * height / width, 0.0],
            [sine * width / height, cosine, 0.0],
        ]])
        grid = F.affine_grid(theta, (1, 3, height, width), align_corners=False)
        return F.grid_sample(
            clip, grid.expand(len(clip), -1, -1, -1),
            mode="bilinear", padding_mode="zeros", align_corners=False,
        )
