# RCAN comparison model adapted from https://github.com/yulunzhang/RCAN.

import math
from typing import Any

import torch
import torch.nn as nn


def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size,
        padding=kernel_size // 2,
        bias=bias
    )


class MeanShift(nn.Conv2d):


    def __init__(
        self,
        rgb_range,
        rgb_mean=(0.4488, 0.4371, 0.4040),
        rgb_std=(1.0, 1.0, 1.0),
        sign=-1
    ):
        super().__init__(3, 3, kernel_size=1)

        std = torch.tensor(
            rgb_std,
            dtype=self.weight.dtype
        )

        with torch.no_grad():
            self.weight.copy_(
                torch.eye(
                    3,
                    dtype=self.weight.dtype
                ).view(3, 3, 1, 1)
                / std.view(3, 1, 1, 1)
            )

            self.bias.copy_(
                sign
                * float(rgb_range)
                * torch.tensor(
                    rgb_mean,
                    dtype=self.bias.dtype
                )
                / std
            )

        self.requires_grad_(False)


class Upsampler(nn.Sequential):


    def __init__(
        self,
        conv,
        scale,
        n_feat,
        bn=False,
        act=False,
        bias=True
    ):

        scale = int(scale)

        if scale < 1:
            raise ValueError(
                "scale_factor must be >= 1"
            )

        modules = []

        if (scale & (scale - 1)) == 0:

            for _ in range(int(math.log2(scale))):

                modules.append(
                    conv(
                        n_feat,
                        4 * n_feat,
                        3,
                        bias
                    )
                )

                modules.append(
                    nn.PixelShuffle(2)
                )

                if bn:
                    modules.append(
                        nn.BatchNorm2d(n_feat)
                    )

                if act:
                    modules.append(act())

        elif scale == 3:

            modules.append(
                conv(
                    n_feat,
                    9 * n_feat,
                    3,
                    bias
                )
            )

            modules.append(
                nn.PixelShuffle(3)
            )

            if bn:
                modules.append(
                    nn.BatchNorm2d(n_feat)
                )

            if act:
                modules.append(act())

        else:
            raise NotImplementedError(
                "Original RCAN Upsampler supports "
                "scale=1,2,3,4,8 and powers of 2."
            )

        super().__init__(*modules)


class CALayer(nn.Module):


    def __init__(
        self,
        channel,
        reduction=16
    ):

        super().__init__()

        if channel // reduction < 1:
            raise ValueError(
                "channel // reduction must be >= 1"
            )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.conv_du = nn.Sequential(

            nn.Conv2d(
                channel,
                channel // reduction,
                1,
                bias=True
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                channel // reduction,
                channel,
                1,
                bias=True
            ),

            nn.Sigmoid()
        )

    def forward(self, x):

        y = self.avg_pool(x)

        y = self.conv_du(y)

        return x * y


class RCAB(nn.Module):


    def __init__(
        self,
        conv,
        n_feat,
        kernel_size,
        reduction,
        bias=True,
        bn=False,
        act=None,
        res_scale=1
    ):

        super().__init__()

        if act is None:
            act = nn.ReLU(True)

        modules_body = []

        for i in range(2):

            modules_body.append(
                conv(
                    n_feat,
                    n_feat,
                    kernel_size,
                    bias=bias
                )
            )

            if bn:
                modules_body.append(
                    nn.BatchNorm2d(n_feat)
                )

            if i == 0:
                modules_body.append(act)

        modules_body.append(
            CALayer(
                n_feat,
                reduction
            )
        )

        self.body = nn.Sequential(
            *modules_body
        )

        self.res_scale = res_scale

    def forward(self, x):

        res = self.body(x)

        res += x

        return res


class ResidualGroup(nn.Module):


    def __init__(
        self,
        conv,
        n_feat,
        kernel_size,
        reduction,
        n_resblocks
    ):

        super().__init__()

        modules_body = [

            RCAB(
                conv,
                n_feat,
                kernel_size,
                reduction,
                bias=True,
                bn=False,
                act=nn.ReLU(True),
                res_scale=1
            )

            for _ in range(n_resblocks)
        ]

        modules_body.append(
            conv(
                n_feat,
                n_feat,
                kernel_size
            )
        )

        self.body = nn.Sequential(
            *modules_body
        )

    def forward(self, x):

        res = self.body(x)

        res += x

        return res


# Residual channel-attention network with configurable upsampling.
class RCAN(nn.Module):


    def __init__(
        self,
        scale_factor=4,
        n_colors=3,
        n_feats=64,
        n_rgs=10,
        n_rcabs=20,
        reduction=16,
        use_mean_shift=None,
        rgb_range=1.0,
        conv=default_conv
    ):

        super().__init__()

        if (
            n_colors < 1
            or n_feats < 1
            or n_rgs < 1
            or n_rcabs < 1
        ):
            raise ValueError(
                "n_colors, n_feats, n_rgs "
                "and n_rcabs must be >= 1"
            )


        self.n_colors = int(n_colors)

        self.scale_factor = int(scale_factor)


        if use_mean_shift is None:
            use_mean_shift = (n_colors == 3)

        if use_mean_shift and n_colors != 3:
            raise ValueError(
                "Original RGB MeanShift "
                "requires 3 channels."
            )

        if use_mean_shift:

            self.sub_mean = MeanShift(
                rgb_range,
                sign=-1
            )

            self.add_mean = MeanShift(
                rgb_range,
                sign=1
            )

        else:

            self.sub_mean = nn.Identity()

            self.add_mean = nn.Identity()

        kernel_size = 3


        self.head = nn.Sequential(

            conv(
                n_colors,
                n_feats,
                kernel_size
            )
        )


        modules_body = [

            ResidualGroup(
                conv,
                n_feats,
                kernel_size,
                reduction,
                n_rcabs
            )

            for _ in range(n_rgs)
        ]

        modules_body.append(
            conv(
                n_feats,
                n_feats,
                kernel_size
            )
        )

        self.body = nn.Sequential(
            *modules_body
        )


        modules_tail = [

            Upsampler(
                conv,
                self.scale_factor,
                n_feats
            ),

            conv(
                n_feats,
                n_colors,
                kernel_size
            )
        ]

        self.tail = nn.Sequential(
            *modules_tail
        )

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(
                "Expected input [B,C,H,W], "
                f"received {tuple(x.shape)}"
            )

        if x.shape[1] != self.n_colors:
            raise ValueError(
                f"Expected C={self.n_colors}, "
                f"received C={x.shape[1]}"
            )

        x = self.sub_mean(x)

        x = self.head(x)

        res = self.body(x)

        res += x

        x = self.tail(res)

        x = self.add_mean(x)

        return x


def make_model(args: Any, parent=False):


    scale = getattr(
        args,
        "scale_factor",
        None
    )

    if scale is None:
        scale = getattr(
            args,
            "scale",
            4
        )

    if isinstance(scale, (list, tuple)):
        scale = scale[0]

    return RCAN(

        scale_factor=int(scale),

        n_colors=int(
            getattr(args, "n_colors", 3)
        ),

        n_feats=int(
            getattr(args, "n_feats", 64)
        ),

        n_rgs=int(
            getattr(
                args,
                "n_rgs",
                getattr(args, "n_resgroups", 10)
            )
        ),

        n_rcabs=int(
            getattr(
                args,
                "n_rcabs",
                getattr(args, "n_resblocks", 20)
            )
        ),

        reduction=int(
            getattr(args, "reduction", 16)
        ),

        upscale_mode=getattr(
            args,
            "upscale_mode",
            "xy"
        ),

        use_mean_shift=getattr(
            args,
            "use_mean_shift",
            None
        ),

        rgb_range=float(
            getattr(args, "rgb_range", 1.0)
        )
    )
