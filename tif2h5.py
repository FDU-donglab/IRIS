# Convert TIFF image sequences into HDF5 patch datasets.

import os
import numpy as np
import tifffile
import h5py
from glob import glob
from torch.utils.data import random_split

# Retrieve or create train/validation file assignments.
def target_sets_classify(data_dir, train_ratio=0.8):
    save = save_subsets(data_dir)

    if save == True:
        dataset = [f for f in os.listdir(os.path.join(data_dir)) if f.endswith('.tif') or f.endswith('.tiff')]
        dataset_size = len(dataset)

        indices = list(range(dataset_size))
        np.random.shuffle(indices)
        train_size = int(dataset_size * train_ratio)
        val_size = dataset_size - train_size
        train_subset, val_subset = random_split(dataset, [train_size, val_size])

        train_subsets = []
        val_subsets = []
        for image_name in train_subset:
            train_subsets.append(image_name)

        for image_name in val_subset:
            val_subsets.append(image_name)

        train_list = os.path.join(os.path.dirname(data_dir), "Train.txt")
        val_list = os.path.join(os.path.dirname(data_dir), "Val.txt")

        with open(train_list, "w") as f:
            for doc_name in train_subsets:
                f.write(doc_name + "\n")
        print(f"训练集目录已保存到 {train_list}")

        with open(val_list, "w") as f:
            for doc_name in val_subsets:
                f.write(doc_name + "\n")
        print(f"验证集目录已保存到 {val_list}")

    else:
        train_subsets = []
        val_subsets = []

        train_list = os.path.split(data_dir)[0] + "/Train.txt"
        val_list = os.path.split(data_dir)[0] + "/Val.txt"

        with open(train_list, "r") as f:
            for line in f:
                train_subsets.append(line.strip())

        with open(val_list, "r") as f:
            for line in f:
                val_subsets.append(line.strip())

    print('train subsets:', train_subsets)
    print('val subsets:', val_subsets)

    return train_subsets, val_subsets

# Check whether train/validation lists are already available.
def save_subsets(data_dir):
    train_dir = os.path.join((os.path.split(data_dir)[0]) + '/Train.txt')
    val_dir = os.path.join((os.path.split(data_dir)[0]) + '/Val.txt')

    if os.path.exists(train_dir) and os.path.exists(val_dir):
        print('训练集和验证集已存在')
        results = False
    elif not os.path.exists(train_dir) and not os.path.exists(val_dir):
        results = True
        print('训练集与验证集列表已创建完成！')
    else:
        print(f'{os.path.dirname(data_dir)}下已存在Train或Val文件夹，请删除或重命名多余的文件夹！')
        exit("程序退出。")

    return results

# Extract temporal-spatial patches using a fixed stride.
def extract_3d_patches(data, patch_size, stride):


    st, sx, sy = patch_size
    stride_t, stride_x, stride_y = stride

    if data.ndim == 2:
        data = np.expand_dims(data, axis=0)

    T, X, Y = data.shape

    T_pad = (stride_t - (T - st) % stride_t) % stride_t if T > st else st - T
    X_pad = (stride_x - (X - sx) % stride_x) % stride_x if X > sx else sx - X
    Y_pad = (stride_y - (Y - sy) % stride_y) % stride_y if Y > sy else sy - Y

    mean = np.mean(data)
    std = np.std(data)

    data = (data.astype(np.float32) - mean) / std

    data_padded = np.pad(data,
                        pad_width=((0, T_pad), (0, X_pad), (0, Y_pad)),
                        mode='constant',
                        constant_values=0)

    T_total, X_total, Y_total = data_padded.shape

    patches = []
    coords = []

    for k in range(0, max(1, T_total - st + 1), stride_t):
        for i in range(0, max(1, X_total - sx + 1), stride_x):
            for j in range(0, max(1, Y_total - sy + 1), stride_y):
                patch = data_padded[k:k+st, i:i+sx, j:j+sy]
                if np.all(patch == 0):
                    continue
                patches.append(patch)
                coords.append((k, i, j))

    if len(patches) == 0:
        patches.append(data_padded)
        coords.append((0, 0, 0))

    return np.array(patches), np.array(coords), (T_pad, X_pad, Y_pad)

# Generate paired HDF5 datasets for model training.
def run(data_dir, patch_size=(2, 256, 256), overlap=(0.5, 0.25, 0.25), down_ratio=1, train_frames=50, train_ratio=0.8, dimension=1):
    train_subsets, val_subsets = target_sets_classify(data_dir, train_ratio)

    print('Original patch_size:', patch_size)

    if dimension == 1:
        patch_size = (patch_size[0], patch_size[1]//down_ratio, patch_size[2])
    elif dimension == 2:
        patch_size = (patch_size[0], patch_size[1]//down_ratio, patch_size[2]//down_ratio)
    else:
        print('dimension error')

    print('Adjusted patch_size:', patch_size)

    tif_folder = data_dir
    train_list_path = os.path.dirname(data_dir) + '/Train.txt'
    train_h5_path = os.path.join(data_dir, f'Train-{patch_size[-2]}*{patch_size[-1]}.h5')

    print('tif_folder:', tif_folder)
    print('train_list_path:', train_list_path)
    print('train_h5_path:', train_h5_path)

    if os.path.exists(train_h5_path):
        print(f"{train_h5_path}文件已存在！")
    else:
        print(f"正在创建{train_h5_path}文件……")

        train_list = []

        with open(train_list_path, "r") as f:
            for line in f:
                train_list.append(line.strip())

        train_FileNames = [
            f
            for f in train_list
            if f.endswith(".tif") or f.endswith(".tiff")
        ]
        print('Number of training files:', len(train_FileNames))

        stride_t = max(1, int(patch_size[0] * (1 - overlap[0])))
        stride_x = max(1, int(patch_size[1] * (1 - overlap[1])))
        stride_y = max(1, int(patch_size[2] * (1 - overlap[2])))
        stride = (stride_t, stride_x, stride_y)
        print('patch_size:', patch_size)
        print('stride:', stride)

        with h5py.File(train_h5_path, 'w') as h5f:
            for tif_file in train_FileNames:
                file_path = os.path.join(tif_folder, tif_file)
                print(f"Processing: {tif_file}")

                data = tifffile.imread(file_path)
                print(f'{tif_file} original shape:', data.shape)

                if data.ndim == 2:
                    data = np.expand_dims(data, axis=0)

                if data.shape[0] > train_frames:
                    data = data[:train_frames:20]
                else:
                    data = data[::20]


                T, X, Y = data.shape
                st, sx, sy = patch_size

                if X < sx or Y < sy:
                    print(f"Warning: Image size ({X}x{Y}) is smaller than patch size ({sx}x{sy}) for {tif_file}")
                    continue

                patches, coords, paddings = extract_3d_patches(data, patch_size, stride)
                print(f'  Extracted {len(patches)} patches of shape {patches.shape}')

                group_name = os.path.splitext(tif_file)[0]
                grp = h5f.create_group(group_name)
                grp.create_dataset('patches', data=patches)
                grp.create_dataset('coords', data=coords)
                grp.create_dataset('paddings', data=paddings)
                grp.attrs['original_shape'] = data.shape
                grp.attrs['patch_size'] = patch_size
                grp.attrs['overlap'] = overlap
                grp.attrs['stride'] = stride

        print("文件创建完成！")

if __name__ == "__main__":
    data_dir = "path/to/your/tif/files"
    run(data_dir, patch_size=(1, 128, 128), overlap=(0, 0.25, 0.25), down_ratio=1, train_ratio=0.8, dimension=1)


# Compute valid patch starts and necessary padding.
def get_patches_info(dim_size, patch_size, overlap):
    if patch_size > dim_size:
        patch_size = dim_size
        stride = patch_size
    else:
        stride = patch_size - overlap

    if stride <= 0:
        stride = 1

    num_patches = max(1, (dim_size - overlap) // stride)
    if (dim_size - overlap) % stride != 0:
        num_patches += 1

    padded_size = max(dim_size, (num_patches - 1) * stride + patch_size)
    padding = max(0, padded_size - dim_size)
    starts = [i * stride for i in range(num_patches)]

    if starts and (starts[-1] + patch_size) > dim_size:
        starts[-1] = max(0, dim_size - patch_size)

    return starts, padding

# Normalize a patch while avoiding division by zero.
def safe_normalize(patch, eps=1e-8):
    mean = np.mean(patch)
    std = np.std(patch)

    if std < eps:
        std = 1.0

    normalized = (patch - mean) / std
    return normalized, mean, std

# Store inference patches and their reconstruction metadata.
def process_tif_to_h5(tif_path, h5_folder, x_patch, y_patch, t_patch, xy_overlap, t_overlap, down_ratio=8, mode='test'):
    try:
        data = tifffile.imread(tif_path)
        print(f"Data shape: {data.shape}")

        if data.ndim == 2:
            data = np.expand_dims(data, axis=0)
        elif data.ndim == 3:
            pass
        else:
            raise ValueError(f"不支持的数据维度: {data.ndim}")

        T, Y, X = data.shape
        print(f"Processing: {tif_path}, Shape: ({T}, {Y}, {X})")

        t_patch_adj = min(t_patch, T)
        x_patch_adj = min(x_patch, X)
        y_patch_adj = min(y_patch, Y)

        print(f"Adjusted patch size: t={t_patch_adj}, x={x_patch_adj}, y={y_patch_adj}")

        try:
            t_starts, pad_t = get_patches_info(T, t_patch_adj, int(t_overlap*t_patch))
            x_starts, pad_x = get_patches_info(X, x_patch_adj, int(xy_overlap*x_patch))
            y_starts, pad_y = get_patches_info(Y, y_patch_adj, int(xy_overlap*y_patch))

            print(f"Patches: t={len(t_starts)}, x={len(x_starts)}, y={len(y_starts)}")
            print(f"Padding: t={pad_t}, x={pad_x}, y={pad_y}")

        except ValueError as e:
            print(f"Error calculating patches for {tif_path}: {str(e)}")
            return

        padded_data = np.pad(data,
                            pad_width=[(0, pad_t), (0, pad_y), (0, pad_x)],
                            mode='constant',
                            constant_values=0)

        patches = []
        positions = []
        stats = []
        valid_patches = 0

        for t_start in t_starts:
            t_end = t_start + t_patch_adj
            for y_start in y_starts:
                y_end = y_start + y_patch_adj
                for x_start in x_starts:
                    x_end = x_start + x_patch_adj

                    patch = padded_data[t_start:t_end, y_start:y_end, x_start:x_end]

                    if patch.size == 0:
                        continue

                    if np.all(patch == 0):
                        continue

                    try:
                        normalized_patch, mean_val, std_val = safe_normalize(patch)

                        if not np.isfinite(normalized_patch).all():
                            print(f"Warning: Non-finite values in normalized patch at position ({t_start}, {y_start}, {x_start})")
                            continue

                    except Exception as e:
                        print(f"Error normalizing patch at position ({t_start}, {y_start}, {x_start}): {str(e)}")
                        continue

                    patches.append(normalized_patch.astype(np.float32))
                    positions.append([t_start, t_end, y_start, y_end, x_start, x_end])
                    stats.append([mean_val, std_val])
                    valid_patches += 1

        print(f"Valid patches: {valid_patches}")

        if valid_patches == 0:
            print(f"No valid patches found for {tif_path}")
            return

        patch_shapes = [p.shape for p in patches]
        unique_shapes = set(patch_shapes)

        if len(unique_shapes) > 1:
            print(f"Warning: Multiple patch shapes detected: {unique_shapes}")
            from collections import Counter
            shape_counts = Counter(patch_shapes)
            common_shape = shape_counts.most_common(1)[0][0]
            print(f"Most common shape: {common_shape}")

            filtered_patches = []
            filtered_positions = []
            filtered_stats = []

            for i, shape in enumerate(patch_shapes):
                if shape == common_shape:
                    filtered_patches.append(patches[i])
                    filtered_positions.append(positions[i])
                    filtered_stats.append(stats[i])

            patches = filtered_patches
            positions = filtered_positions
            stats = filtered_stats
            print(f"After filtering: {len(patches)} patches with shape {common_shape}")

        try:
            patches_array = np.array(patches, dtype=np.float32)
            positions_array = np.array(positions)
            stats_array = np.array(stats)
        except Exception as e:
            print(f"Error converting to numpy arrays: {str(e)}")
            for i, patch in enumerate(patches):
                print(f"Patch {i} shape: {patch.shape}")
            return

        filename = os.path.basename(tif_path).replace('.tif', '.h5')
        h5_path = os.path.join(h5_folder, filename)

        with h5py.File(h5_path, 'w') as hf:
            hf.create_dataset('patches', data=patches_array, compression='gzip')

            hf.create_dataset('positions', data=positions_array)

            hf.create_dataset('stats', data=stats_array)

            hf.attrs['normalized'] = True
            hf.attrs['original_dtype'] = str(data.dtype)
            hf.attrs['original_shape'] = data.shape
            hf.attrs['padded_shape'] = padded_data.shape
            hf.attrs['x_patch'] = x_patch_adj
            hf.attrs['y_patch'] = y_patch_adj
            hf.attrs['t_patch'] = t_patch_adj
            hf.attrs['xy_overlap'] = xy_overlap
            hf.attrs['t_overlap'] = t_overlap
            hf.attrs['valid_patches'] = valid_patches

        print(f"Successfully created {h5_path} with {valid_patches} patches")

    except Exception as e:
        print(f"Failed to process {tif_path}: {str(e)}")
        import traceback
        traceback.print_exc()

# Convert a folder of TIFF files into HDF5 inference inputs.
def main(input_folder, xy_patch, t_patch, xy_overlap, t_overlap, down_ratio=4, dimension=1, mode='test'):
    h5_folder = os.path.join(input_folder, 'H5')
    os.makedirs(h5_folder, exist_ok=True)

    print(xy_patch, down_ratio)

    y_patch = xy_patch // down_ratio
    x_patch = xy_patch
    if dimension == 2:
        x_patch = xy_patch // down_ratio

    print(f"Final patch sizes - x: {x_patch}, y: {y_patch}, t: {t_patch}")

    xy_overlap_size = int(xy_overlap * xy_patch)
    if xy_overlap_size >= xy_patch:
        print("Warning: xy_overlap should be smaller than xy_patch")
        xy_overlap_size = max(0, xy_patch - 1)

    t_overlap_size = int(t_overlap * t_patch)
    if t_overlap_size >= t_patch:
        print("Warning: t_overlap should be smaller than t_patch")
        t_overlap_size = max(0, t_patch - 1)

    tif_files = glob(os.path.join(input_folder, '*.tif'))
    print(f"Found {len(tif_files)} TIFF files")

    for tif_path in tif_files:
        print(f"\nProcessing: {tif_path}")
        try:
            process_tif_to_h5(tif_path, h5_folder, x_patch, y_patch, t_patch, xy_overlap, t_overlap, down_ratio=down_ratio, mode=mode)
        except Exception as e:
            print(f"Failed to process {tif_path}: {str(e)}")
            import traceback
            traceback.print_exc()
