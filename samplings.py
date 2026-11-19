# Sampling patterns and initialization of unmeasured pixels.

import torch
import numpy as np
import torch.nn.functional as F

# Keep resonant-scanning measurements along the selected rows.
def res_2PM_sampling(img, down_ratio, start_row=0):
    input = torch.randn_like(img) * 0.1

    input[:, :, start_row::down_ratio, :] = img[:, :, start_row::down_ratio, :]

    h = img.shape[2]
    mask = torch.ones((h,), dtype=torch.bool, device=img.device)
    mask[start_row::down_ratio] = False
    mask = mask.view(1, 1, -1, 1).expand_as(img)

    return input, mask

# Apply sparse sampling along both spatial dimensions.
def res_2PM_sampling_2D(img, down_ratio, start_row=0):
    input = torch.randn_like(img) * 0.1

    input[:, :, start_row::down_ratio, start_row::down_ratio] = img[:, :, start_row::down_ratio, start_row::down_ratio]

    h = img.shape[2]
    w = img.shape[3]
    mask = torch.ones((h, w), dtype=torch.bool, device=img.device)
    mask[start_row::down_ratio, start_row::down_ratio] = False
    mask = mask.view(1, 1, h, w).expand_as(img)

    return input, mask

# Simulate conventional lower-density sampling.
def conventional_2PM_sampling(img, down_ratio, start_row=0):

    input = img[:, :, start_row::down_ratio, start_row::down_ratio]

    return input

# Generate the three-photon sampling variant.
def res_3PM_sampling(img, down_ratio, start_row=0):
    h = img.shape[2]
    w = img.shape[3]

    mask = torch.zeros((h, w), dtype=torch.bool, device=img.device)
    for y in range(h):
        row = (y % down_ratio)
        if y % 2 == 0:
            indices = np.arange(row, w, down_ratio)
        else:
            indices = np.arange(-1-row, -w-1, -down_ratio)
        mask[y, indices] = True

    mask = mask.view(1, 1, h, w).expand_as(img)

    input = torch.randn_like(img) * 0.1
    input = img * mask

    return input, mask


# Interpolate the input under the requested sampling mode.
def interpolation_sampling(img, down_ratio, mode='nearest', start_row=0):
    t = img.shape[1]
    h = img.shape[2]
    w = img.shape[3]

    kwargs = {
        'size': (h*down_ratio, w),
        'mode': mode
    }

    if mode in ['linear', 'bilinear', 'bicubic', 'trilinear']:
        kwargs['align_corners'] = False

    input = F.interpolate(img, **kwargs)

    return input

# Construct the sampling pattern used for the NORA comparison.
def NORA_sampling(img, down_ratio, start_row=0):

    if np.ndim(img)!= 4:
        raise ValueError('img must be a 4D tensor')

    input = torch.randn_like(img) * 0.1
    ys = np.linspace(-3, 3, down_ratio)
    gauss_curve = np.exp(-ys**2 / 2)
    gauss_curve /= gauss_curve.sum()

    B, T, H, W = img.shape
    half = down_ratio // 2
    n_segments = H // down_ratio

    mask = torch.ones((B, T, H, W), dtype=torch.bool, device=img.device)

    H_cut = n_segments * down_ratio
    img_cut = img[:, :, :H_cut, :]

    segments = img_cut.reshape(B, T, n_segments, down_ratio, W)

    weighted_sum = np.tensordot(segments, gauss_curve, axes=([3], [0]))

    centers = np.arange(half, H_cut, down_ratio)

    b_idx = np.arange(B)[:, None, None]
    t_idx = np.arange(T)[None, :, None]
    seg_idx = np.arange(n_segments)[None, None, :]

    input[b_idx, t_idx, centers, :] = torch.tensor(weighted_sum, dtype=torch.float32)
    mask[b_idx, t_idx, centers, :] = False

    return input, mask

# Return staggered sparse measurements and the sampling mask.
def s_sampling(img, down_ratio, _row=0):


    B, C, H, W = img.shape

    assert H % down_ratio == 0, "H must be divisible by down_ratio"

    input_img = torch.randn_like(img) * 0.1

    mask = torch.ones((B, C, H, W), dtype=torch.bool, device=img.device)

    block_height = down_ratio
    num_blocks = H // block_height
    block_width = W // down_ratio

    for block_idx in range(num_blocks):
        start_row = block_idx * block_height
        end_row = (block_idx + 1) * block_height

        if block_idx % 2 == 0:
            for row_offset in range(block_height):
                row = start_row + row_offset
                col_start = row_offset * block_width
                col_end = col_start + block_width

                input_img[:, :, row, col_start:col_end] = img[:, :, row, col_start:col_end]
                mask[:, :, row, col_start:col_end] = False
        else:
            for row_offset in range(block_height):
                row = start_row + row_offset
                col_start = W - (row_offset + 1) * block_width
                col_end = col_start + block_width

                input_img[:, :, row, col_start:col_end] = img[:, :, row, col_start:col_end]
                mask[:, :, row, col_start:col_end] = False

    return input_img, mask

# Fill missing rows with noise while preserving acquired pixels.
def filled_with_noise(img, down_ratio=8):
        B, C, H, W = img.shape
        H_extended = H * down_ratio


        extended = torch.randn(B, C, H_extended, W,
                            device=img.device,
                            dtype=img.dtype)*0.1

        indices = torch.arange(0, H_extended, down_ratio,
                            device=img.device)

        extended[:, :, indices, :] = img

        return extended

# Fill unmeasured locations for two-axis sparse inputs.
def filled_with_noise_2D(img, down_ratio=8):
    B, C, H, W = img.shape
    H_extended = H * down_ratio
    W_extended = W * down_ratio

    extended = torch.randn(B, C, H_extended, W_extended,
                        device=img.device,
                        dtype=img.dtype) * 0.1

    h_indices = torch.arange(0, H_extended, down_ratio, device=img.device)
    w_indices = torch.arange(0, W_extended, down_ratio, device=img.device)

    h_grid, w_grid = torch.meshgrid(h_indices, w_indices, indexing='ij')

    extended[:, :, h_grid, w_grid] = img

    return extended
