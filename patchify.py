# Spatial and temporal patch extraction and reassembly.

import torch


# Split image volumes into possibly overlapping patches.
def split_image(image, t_patch, h_patch, w_patch, t_overlap, h_overlap, w_overlap):
    t, h, w = image.shape

    t_stride = int(t_patch * (1 - t_overlap))
    h_stride = int(h_patch * (1 - h_overlap))
    w_stride = int(w_patch * (1 - w_overlap))

    t_stride = max(1, t_stride)
    h_stride = max(1, h_stride)
    w_stride = max(1, w_stride)

    t_pad = (t_stride - (t - t_patch) % t_stride) % t_stride if (t - t_patch) % t_stride != 0 else 0
    h_pad = (h_stride - (h - h_patch) % h_stride) % h_stride if (h - h_patch) % h_stride != 0 else 0
    w_pad = (w_stride - (w - w_patch) % w_stride) % w_stride if (w - w_patch) % w_stride != 0 else 0

    indices = []
    padded_t, padded_h, padded_w = t + t_pad, h + h_pad, w + w_pad

    t_starts = list(range(0, padded_t - t_patch + 1, t_stride))
    h_starts = list(range(0, padded_h - h_patch + 1, h_stride))
    w_starts = list(range(0, padded_w - w_patch + 1, w_stride))

    if len(t_starts) > 0 and t_starts[-1] + t_patch < padded_t:
        t_starts.append(padded_t - t_patch)
    if len(h_starts) > 0 and h_starts[-1] + h_patch < padded_h:
        h_starts.append(padded_h - h_patch)
    if len(w_starts) > 0 and w_starts[-1] + w_patch < padded_w:
        w_starts.append(padded_w - w_patch)

    for t_idx in t_starts:
        for h_idx in h_starts:
            for w_idx in w_starts:
                indices.append((0, t_idx, h_idx, w_idx))

    return indices, (t_pad, h_pad, w_pad)

# Translate patch indexing to target spatial resolution.
def split_target(indices, up_ratio):
    target_indices = []
    for i, (t_idx, h_idx, w_idx) in enumerate(indices):
        target_indices.append(
            (t_idx, h_idx * up_ratio, w_idx * up_ratio)
        )
    return target_indices


# Reassemble validation patches into full-resolution volumes.
def reconstruct_image(patches, indices, original_shapes, t_patch, h_patch, w_patch, paddings):
    reconstructed_images = []
    for image_idx, original_shape in enumerate(original_shapes):
        t, h, w = original_shape
        t_pad, h_pad, w_pad = paddings[image_idx]

        reconstructed_image = torch.zeros(
            ((t+t_pad), (h+h_pad), (w+w_pad)),
            dtype=patches.dtype,
            device=patches.device
        )

        patch_count = torch.zeros_like(reconstructed_image)

        for i, (idx, t_idx, h_idx, w_idx) in enumerate(indices):
            if idx == image_idx:
                reconstructed_image[
                    t_idx:t_idx + t_patch,
                    h_idx:h_idx + h_patch,
                    w_idx:w_idx + w_patch,
                ] += patches[i]


                patch_count[
                    t_idx:t_idx + t_patch,
                    h_idx:h_idx + h_patch,
                    w_idx:w_idx + w_patch,
                ] += 1

        patch_count = torch.where(patch_count == 0,
                          torch.tensor(1, dtype=patch_count.dtype, device=patch_count.device),
                          patch_count)

        reconstructed_image /= patch_count

        reconstructed_image = reconstructed_image[:t, :h, :w]

        reconstructed_images.append(reconstructed_image)

    return reconstructed_images

# Reassemble inference patches at the requested scale.
def reconstruct_image_for_run(patches, indices, original_shapes, t_patch, h_patch, w_patch, paddings, up_ratio):
    reconstructed_images = []
    for image_idx, original_shape in enumerate(original_shapes):
        t, h, w = original_shape
        h = h * up_ratio
        t_pad, h_pad, w_pad = paddings[image_idx]

        reconstructed_image = torch.zeros(
            ((t+t_pad), (h+w_pad), (w+w_pad)),
            dtype=patches.dtype,
            device=patches.device
        )
        print('reconstructed_image.shape', reconstructed_image.shape)

        patch_count = torch.zeros_like(reconstructed_image)

        for i, (idx, t_idx, h_idx, w_idx) in enumerate(indices):
            if idx == image_idx:
                print(f'patches{i} ', patches[i].shape)
                print('h:', h_idx* up_ratio, ':', (h_idx + h_patch) * up_ratio)
                print('w:', w_idx, ':', (w_idx + w_patch) )
                print(idx, t_idx, h_idx, w_idx)
                reconstructed_image[
                    t_idx:t_idx + t_patch,
                    h_idx* up_ratio:(h_idx + h_patch) * up_ratio,
                    w_idx:w_idx + w_patch,
                ] += patches[i]


                patch_count[
                    t_idx:t_idx + t_patch,
                    h_idx* up_ratio:(h_idx + h_patch) * up_ratio,
                    w_idx:w_idx + w_patch,
                ] += 1

        patch_count = torch.where(patch_count == 0,
                          torch.tensor(1, dtype=patch_count.dtype, device=patch_count.device),
                          patch_count)

        reconstructed_image /= patch_count

        reconstructed_image = reconstructed_image[:t, :h, :w]

        reconstructed_images.append(reconstructed_image)

    return reconstructed_images
