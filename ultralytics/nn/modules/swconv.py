# ultralytics/nn/modules/swconv.py

from __future__ import annotations

import torch
import torch.nn as nn

from .conv import Conv, DWConv


def _shift_2d(x: torch.Tensor, shift_y: int, shift_x: int) -> torch.Tensor:
    """
    Zero-padding spatial shift.

    Unlike torch.roll, this function does not wrap pixels around image borders.
    """
    if shift_y == 0 and shift_x == 0:
        return x

    b, c, h, w = x.shape
    out = x.new_zeros(b, c, h, w)

    src_y1 = max(0, -shift_y)
    src_y2 = min(h, h - shift_y)
    dst_y1 = max(0, shift_y)
    dst_y2 = min(h, h + shift_y)

    src_x1 = max(0, -shift_x)
    src_x2 = min(w, w - shift_x)
    dst_x1 = max(0, shift_x)
    dst_x2 = min(w, w + shift_x)

    if src_y2 > src_y1 and src_x2 > src_x1:
        out[:, :, dst_y1:dst_y2, dst_x1:dst_x2] = x[:, :, src_y1:src_y2, src_x1:src_x2]

    return out


class SWConvLite(nn.Module):
    """
    YOLO-friendly ShiftwiseConv-inspired module.

    It splits channels into multiple groups, applies different spatial shifts,
    then fuses shifted features with lightweight convolution.

    This is an adapted module for YOLO, not a direct copy of the official
    CUDA AddShift implementation.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        shifts: tuple[tuple[int, int], ...] | None = None,
        use_dw: bool = True,
    ):
        super().__init__()

        if shifts is None:
            shifts = (
                (0, 0),
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (2, 0),
                (-2, 0),
                (0, 2),
                (0, -2),
            )

        self.shifts = shifts
        self.num_paths = len(shifts)

        # First project to the target channel width.
        self.cv1 = Conv(c1, c2, 1, 1)

        # Lightweight spatial modeling after shift fusion.
        if use_dw:
            self.spatial = DWConv(c2, c2, 3, 1)
        else:
            self.spatial = Conv(c2, c2, 3, 1)

        # Channel mixing.
        self.cv2 = Conv(c2, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)

        # torch.chunk may return fewer than num_paths chunks when the channel
        # count is not divisible by num_paths (e.g. 64 channels and 9 paths).
        # tensor_split preserves every configured shift using uneven groups.
        chunks = torch.tensor_split(x, self.num_paths, dim=1)
        shifted = []

        for chunk, (dy, dx) in zip(chunks, self.shifts):
            shifted.append(_shift_2d(chunk, dy, dx))

        # Uneven groups are concatenated back to the original channel count.
        x = torch.cat(shifted, dim=1)

        x = self.spatial(x)
        x = self.cv2(x)

        return x


class SWBottleneck(nn.Module):
    """
    Bottleneck using SWConvLite for spatial long-range interaction.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        e: float = 0.5,
    ):
        super().__init__()

        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.sw = SWConvLite(c_, c_)
        self.cv2 = Conv(c_, c2, 1, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.sw(self.cv1(x)))
        return x + y if self.add else y


class C3k2_SW(nn.Module):
    """
    C2f/C3k2-style block with SWConvLite bottlenecks.

    Signature is intentionally close to YOLO C3k2/C2f modules:
    C3k2_SW(c1, c2, n=1, shortcut=False, e=0.5)
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        e: float = 0.5,
    ):
        super().__init__()

        self.c = int(c2 * e)

        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1, 1)

        self.m = nn.ModuleList(
            SWBottleneck(
                self.c,
                self.c,
                shortcut=shortcut,
                e=1.0,
            )
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, dim=1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, dim=1))
