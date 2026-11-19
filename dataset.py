# Paired HDF5 datasets and validation-patch handling.

import torch
import h5py
import random
import os
import random
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, sampler, random_split
import utils
import patchify
from typing import Optional, Callable
import numpy as np
import shutil


# Read aligned input/target patches from training HDF5 files.
class PairedVolumetricH5Dataset(Dataset):

    def __init__(self,
                input_data_dir: str,
                target_data_dir: str,
                transform: Optional[Callable] = None,
                cache_size: int = 32,
                is_train: bool = True,
                temporal_stride: int = 1,
                x_patch_size: int = 512,
                y_patch_size: int = 512,
                down_ratio: int = 1,
                dimension: int = 1):
        self.input_data_dir = input_data_dir
        self.target_data_dir = target_data_dir
        self.transform = transform
        self.cache = {}
        self.cache_size = cache_size
        self.is_train = is_train
        self.temporal_stride = temporal_stride
        self.dimension = dimension
        self.down_ratio = down_ratio

        if dimension not in [1, 2]:
            raise ValueError("dimension must be 1 (1D downsampling) or 2 (2D downsampling)")

        if is_train:
            if dimension == 1:
                self.input_h5_path = os.path.join(input_data_dir, f'Train-{int(y_patch_size/down_ratio)}*{int(x_patch_size)}.h5')
            else:
                self.input_h5_path = os.path.join(input_data_dir, f'Train-{int(y_patch_size/down_ratio)}*{int(x_patch_size/down_ratio)}.h5')

            self.target_h5_path = os.path.join(target_data_dir, f'Train-{int(y_patch_size)}*{int(x_patch_size)}.h5')
        else:
            if dimension == 1:
                self.input_h5_path = os.path.join(input_data_dir, f'Val-1D.h5')
            else:
                self.input_h5_path = os.path.join(input_data_dir, f'Val-2D.h5')
            self.target_h5_path = os.path.join(target_data_dir, f'Val.h5')

        print(f'Loading INPUT dataset from {self.input_h5_path}...')
        print(f'Loading TARGET dataset from {self.target_h5_path}...')
        print(f'Downsampling dimension: {dimension}D (1: height only, 2: height and width)')

        with h5py.File(self.input_h5_path, 'r') as input_h5f, \
             h5py.File(self.target_h5_path, 'r') as target_h5f:

            input_groups = sorted(input_h5f.keys())
            target_groups = sorted(target_h5f.keys())
            assert input_groups == target_groups, "Input and target H5 groups mismatch!"
            self.groups = input_groups

            self.index_map = []
            for group_idx, group_name in enumerate(self.groups):
                input_grp = input_h5f[group_name]
                target_grp = target_h5f[group_name]

                num_input_patches = input_grp['patches'].shape[0]
                num_target_patches = target_grp['patches'].shape[0]
                assert num_input_patches == num_target_patches, \
                    f"Patch count mismatch in group {group_name}!"

                self.index_map.extend([(group_idx, i) for i in range(num_input_patches)])

            self.input_min = input_h5f.attrs.get('global_min', 0)
            self.input_max = input_h5f.attrs.get('global_max', 65535)
            self.target_min = target_h5f.attrs.get('global_min', 0)
            self.target_max = target_h5f.attrs.get('global_max', 65535)

    def __len__(self) -> int:
        return len(self.index_map)

    def _load_patch_pair(self, group_idx: int, patch_idx: int) -> tuple:
        cache_key = (group_idx, patch_idx)

        if cache_key in self.cache:
            return self.cache[cache_key]

        with h5py.File(self.input_h5_path, 'r') as input_h5f, \
             h5py.File(self.target_h5_path, 'r') as target_h5f:

            group_name = self.groups[group_idx]

            input_grp = input_h5f[group_name]
            input_patch = input_grp['patches'][patch_idx]

            target_grp = target_h5f[group_name]
            target_patch = target_grp['patches'][patch_idx]

            if self.temporal_stride > 1:
                input_patch = input_patch[::self.temporal_stride]
                target_patch = target_patch[::self.temporal_stride]

            input_tensor = torch.from_numpy(input_patch).float().unsqueeze(0)
            target_tensor = torch.from_numpy(target_patch).float().unsqueeze(0)


            if len(self.cache) < self.cache_size:
                self.cache[cache_key] = (input_tensor, target_tensor)

            return input_tensor, target_tensor

    def __getitem__(self, idx: int) -> tuple:
        group_idx, patch_idx = self.index_map[idx]

        input_data, target_data = self._load_patch_pair(group_idx, patch_idx)

        if self.transform and self.is_train:
            combined = torch.cat([input_data, target_data], dim=0)
            transformed = self.transform(combined)

            input_data = transformed[0].unsqueeze(0)
            target_data = transformed[1].unsqueeze(0)

        return input_data, target_data


# Assemble validation samples with consistent input/target indexing.
class PairedValidationSets(Dataset):
    def __init__(
            self,
            input_dir,
            target_dir,
            downsample_index=2,
            t_patch=10,
            h_patch=512,
            w_patch=512,
            t_overlap=0.5,
            h_overlap=0.3,
            w_overlap=0.3,
            mode='Val',
            data_num=-1,
            dimension=1
    ):
        super(PairedValidationSets, self).__init__()
        self.input_dir = input_dir
        self.target_dir = target_dir
        self.downsample_index = downsample_index
        self.upsample_ratio = downsample_index
        self.mode = mode
        self.data_num = data_num
        self.dimension = dimension

        if dimension not in [1, 2]:
            raise ValueError("dimension must be 1 (1D downsampling) or 2 (2D downsampling)")

        target_parent_dir = os.path.dirname(target_dir)
        self.all_input_dir = os.path.join(target_parent_dir, f'{self.mode}.txt')

        self.t_patch_target, self.h_patch_target, self.w_patch_target = t_patch, h_patch, w_patch

        self.t_patch_input = t_patch

        if dimension == 1:
            self.h_patch_input = h_patch // downsample_index
            self.w_patch_input = w_patch
        else:
            self.h_patch_input = h_patch // downsample_index
            self.w_patch_input = w_patch // downsample_index

        print(f'Dimension mode: {dimension}D downsampling')
        print(f'Target patch size: ({self.t_patch_target}, {self.h_patch_target}, {self.w_patch_target})')
        print(f'Input patch size: ({self.t_patch_input}, {self.h_patch_input}, {self.w_patch_input})')

        self.t_overlap, self.h_overlap, self.w_overlap = t_overlap, h_overlap, w_overlap

        self.all_input = []
        with open(self.all_input_dir, "r") as f:
            for line in f:
                self.all_input.append(line.strip())

        self.inputFileNames = [
            f
            for f in self.all_input
            if f.endswith(".tif")
        ]

        self.all_files = self._load_file_list()
        self.inputAll = utils.load3DImages2Tensor(self.input_dir, self.all_files)
        self.targetAll = utils.load3DImages2Tensor(self.target_dir, self.all_files)

        self._validate_data_consistency()

        self.input_original_shapes = [image.shape for image in self.inputAll]
        self.target_original_shapes = [image.shape for image in self.targetAll]

        self.input_stds, self.input_means = [], []
        self.target_stds, self.target_means = [], []
        self._normalize_data()

        self.indices, self.input_paddings, self.target_paddings = self.split_dataset()

        print(f"Total patches generated: {len(self.indices)}")
        if len(self.indices) > 0:
            print(f"Example indices[0]: {self.indices[0]}")

    def _load_file_list(self):
        file_list_path = os.path.join(os.path.dirname(self.target_dir), f'{self.mode}.txt')
        with open(file_list_path, "r") as f:
            files = [line.strip() for line in f]
        files = [f for f in files if f.endswith('.tif')]
        if self.data_num > 0:
            files = files[:self.data_num]
        return files

    def _validate_data_consistency(self):
        if len(self.inputAll) != len(self.targetAll):
            raise ValueError(f"输入和目标数据数量不一致: {len(self.inputAll)} vs {len(self.targetAll)}")

        print("验证数据一致性：")
        for i, (input_data, target_data) in enumerate(zip(self.inputAll, self.targetAll)):
            print(f'Image {i}: input shape {input_data.shape}, target shape {target_data.shape}')

    def _normalize_data(self):
        for i in range(len(self.inputAll)):
            input_std = self.inputAll[i].std()
            input_mean = self.inputAll[i].mean()
            self.input_stds.append(input_std)
            self.input_means.append(input_mean)
            self.inputAll[i] = (self.inputAll[i] - input_mean) / (input_std + 1e-8)

            target_std = self.targetAll[i].std()
            target_mean = self.targetAll[i].mean()
            self.target_stds.append(target_std)
            self.target_means.append(target_mean)
            self.targetAll[i] = (self.targetAll[i] - target_mean) / (target_std + 1e-8)

    def split_image(self, image, t_patch, h_patch, w_patch, t_overlap, h_overlap, w_overlap):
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

        padded_t = t + t_pad
        padded_h = h + h_pad
        padded_w = w + w_pad

        t_starts = range(0, padded_t - t_patch + 1, t_stride)
        h_starts = range(0, padded_h - h_patch + 1, h_stride)
        w_starts = range(0, padded_w - w_patch + 1, w_stride)

        t_starts = list(t_starts)
        h_starts = list(h_starts)
        w_starts = list(w_starts)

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

    def split_dataset(self):
        indices = []
        input_paddings = []
        target_paddings = []

        for image_idx, target_image in enumerate(self.targetAll):

            input_image = self.inputAll[image_idx]

            target_indices, target_padding = self.split_image(
                target_image,
                self.t_patch_target, self.h_patch_target, self.w_patch_target,
                self.t_overlap, self.h_overlap, self.w_overlap
            )

            t_pad_input = target_padding[0]

            if self.dimension == 1:
                h_pad_input = target_padding[1] // self.downsample_index
                w_pad_input = target_padding[2]
            else:
                h_pad_input = target_padding[1] // self.downsample_index
                w_pad_input = target_padding[2] // self.downsample_index

            input_padding = (t_pad_input, h_pad_input, w_pad_input)

            for idx in target_indices:
                indices.append((image_idx, idx[1], idx[2], idx[3]))

            input_paddings.append(input_padding)
            target_paddings.append(target_padding)


        return indices, input_paddings, target_paddings

    def reconstruct_input_dataset(self, input_patches, indices):
        reconstructed = [torch.zeros(shape, dtype=input_patches[0].dtype, device=input_patches[0].device)
                         for shape in self.input_original_shapes]
        count_maps = [torch.zeros(shape, dtype=input_patches[0].dtype, device=input_patches[0].device)
                      for shape in self.input_original_shapes]

        for patch, (img_idx, t, h, w) in zip(input_patches, indices):
            if patch.dim() == 4:
                patch = patch.squeeze(0)

            orig_T, orig_H, orig_W = self.input_original_shapes[img_idx]
            pad_t, pad_h, pad_w = self.input_paddings[img_idx]

            t_start = t
            h_start = h // self.downsample_index

            if self.dimension == 1:
                w_start = w
            else:
                w_start = w // self.downsample_index

            t_end = min(t_start + self.t_patch_input, orig_T + pad_t)
            h_end = min(h_start + self.h_patch_input, orig_H + pad_h)
            w_end = min(w_start + self.w_patch_input, orig_W + pad_w)

            patch_t_size = t_end - t_start
            patch_h_size = h_end - h_start
            patch_w_size = w_end - w_start

            orig_t_start = min(t_start, orig_T)
            orig_t_end = min(t_start + patch_t_size, orig_T)

            orig_h_start = min(h_start, orig_H)
            orig_h_end = min(h_start + patch_h_size, orig_H)

            orig_w_start = min(w_start, orig_W)
            orig_w_end = min(w_start + patch_w_size, orig_W)

            patch_valid = patch[:patch_t_size, :patch_h_size, :patch_w_size]

            reconstructed[img_idx][orig_t_start:orig_t_end,
                                   orig_h_start:orig_h_end,
                                   orig_w_start:orig_w_end] += patch_valid
            count_maps[img_idx][orig_t_start:orig_t_end,
                                orig_h_start:orig_h_end,
                                orig_w_start:orig_w_end] += 1

        for i in range(len(reconstructed)):
            count_mask = count_maps[i] > 0
            reconstructed[i][count_mask] /= count_maps[i][count_mask]

        for i in range(len(reconstructed)):
            reconstructed[i] = (reconstructed[i] * self.input_stds[i]) + self.input_means[i]

        return reconstructed

    def reconstruct_target_dataset(self, target_patches, indices):
        reconstructed = [torch.zeros(shape, dtype=target_patches[0].dtype, device=target_patches[0].device)
                         for shape in self.target_original_shapes]
        count_maps = [torch.zeros(shape, dtype=target_patches[0].dtype, device=target_patches[0].device)
                      for shape in self.target_original_shapes]

        for patch, (img_idx, t, h, w) in zip(target_patches, indices):
            if patch.dim() == 4:
                patch = patch.squeeze(0)

            orig_T, orig_H, orig_W = self.target_original_shapes[img_idx]
            pad_t, pad_h, pad_w = self.target_paddings[img_idx]

            t_start = t
            h_start = h
            w_start = w

            t_end = min(t_start + self.t_patch_target, orig_T + pad_t)
            h_end = min(h_start + self.h_patch_target, orig_H + pad_h)
            w_end = min(w_start + self.w_patch_target, orig_W + pad_w)

            patch_t_size = t_end - t_start
            patch_h_size = h_end - h_start
            patch_w_size = w_end - w_start

            orig_t_start = min(t_start, orig_T)
            orig_t_end = min(t_start + patch_t_size, orig_T)

            orig_h_start = min(h_start, orig_H)
            orig_h_end = min(h_start + patch_h_size, orig_H)

            orig_w_start = min(w_start, orig_W)
            orig_w_end = min(w_start + patch_w_size, orig_W)

            patch_valid = patch[:patch_t_size, :patch_h_size, :patch_w_size]

            reconstructed[img_idx][orig_t_start:orig_t_end,
                                   orig_h_start:orig_h_end,
                                   orig_w_start:orig_w_end] += patch_valid
            count_maps[img_idx][orig_t_start:orig_t_end,
                                orig_h_start:orig_h_end,
                                orig_w_start:orig_w_end] += 1

        for i in range(len(reconstructed)):
            count_mask = count_maps[i] > 0
            reconstructed[i][count_mask] /= count_maps[i][count_mask]

        for i in range(len(reconstructed)):
            reconstructed[i] = (reconstructed[i] * self.target_stds[i]) + self.target_means[i]

        return reconstructed

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if index >= len(self.indices):
            raise IndexError(f"Index {index} out of range for dataset with {len(self.indices)} patches")

        image_idx, t_idx, h_idx, w_idx = self.indices[index]

        input_data = self.inputAll[image_idx]
        target_data = self.targetAll[image_idx]

        input_pad_t, input_pad_h, input_pad_w = self.input_paddings[image_idx]
        target_pad_t, target_pad_h, target_pad_w = self.target_paddings[image_idx]

        padded_input = torch.nn.functional.pad(
            input_data, (0, input_pad_w, 0, input_pad_h, 0, input_pad_t), mode='constant', value=0
        )
        padded_target = torch.nn.functional.pad(
            target_data, (0, target_pad_w, 0, target_pad_h, 0, target_pad_t), mode='constant', value=0
        )

        input_t_idx = t_idx
        input_h_idx = h_idx // self.downsample_index

        if self.dimension == 1:
            input_w_idx = w_idx
        else:
            input_w_idx = w_idx // self.downsample_index

        input_patch = padded_input[
            input_t_idx:input_t_idx + self.t_patch_input,
            input_h_idx:input_h_idx + self.h_patch_input,
            input_w_idx:input_w_idx + self.w_patch_input,
        ]

        target_patch = padded_target[
            t_idx:t_idx + self.t_patch_target,
            h_idx:h_idx + self.h_patch_target,
            w_idx:w_idx + self.w_patch_target,
        ]

        return (
            torch.unsqueeze(input_patch, dim=0),
            torch.unsqueeze(target_patch, dim=0),
            image_idx, t_idx, h_idx, w_idx
        )
