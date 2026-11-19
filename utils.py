# Configuration, dataset splitting, and tensor helpers.

import torch
from torch import nn
import os
from skimage import io
import json
from argparse import ArgumentParser
import random
from pathlib import Path

def index_input(input_dir, targetlist, downsample_index):
    inputs = os.listdir(input_dir)
    out = []
    for input in inputs:
        for target in targetlist:
            if int(input[-5]) == downsample_index and input[0:10] == target[0:10]:
                out.append(input)
    return out

def pairing_input_target(target, target_dir, downsample_index=2, mode='Train'):
    input_dir = os.path.join((os.path.split(target_dir)[0] + f'/DownSample_2D_FAST'))
    inputs = index_input(input_dir, downsample_index)
    for input in inputs:
        if input[0:10] == target[0:10]:
            out = input
    return out

def load3DImages2Tensor(data_dir, data_list):
    imageAll = []

    for imageName in data_list:
        print('load image name---->', imageName)
        image_path = data_dir + '/' + imageName
        image = io.imread(image_path)
        imageTensor = torch.from_numpy(image / 1.0).float()
        if imageTensor.dim() == 2:
            imageTensor = imageTensor.unsqueeze(0)
        print('imageTensor shape---->', imageTensor.shape)
        if imageTensor.shape[0] >= 200:
            imageAll.append(imageTensor[:200:20, ::, ::])
        else :
            imageAll.append(imageTensor[::20, ::, ::])

    return imageAll

def Image2Tensor(image):
    imageTensor = torch.from_numpy(image / 1.0).float()
    return imageTensor

# Expand feature channels along the slow-scanning axis.
class PixelShuffle_y(nn.Module):

    def __init__(self, upscale_factor):
        super(PixelShuffle_y, self).__init__()
        self.upscale_factor = upscale_factor

    def forward(self, input_tensor):


        batch_size, channels, H, W = input_tensor.shape

        r = self.upscale_factor
        C = channels // r

        if channels % r != 0:
            raise ValueError(f"输入通道数 {channels} 不是 {r} 的倍数。")

        reshaped_tensor = input_tensor.view(batch_size, C, r, H, W)

        permuted_tensor = reshaped_tensor.permute(0, 1, 3, 2, 4)

        output_tensor = permuted_tensor.reshape(batch_size, C, H * r, W)

        return output_tensor

# Serialize the training configuration.
def args2json(args,path):
    with open(path, mode = "w") as f:
        json.dump(args.__dict__, f, indent = 4)

# Parse JSON settings into an argument namespace.
def json2args(path):
    parser = ArgumentParser(description = 'DeepFlow PyTorch')
    args = parser.parse_args()
    args_dict = vars(args)
    with open(path, 'rt') as f:
        args_dict.update(json.load(f))

    return args

def load_config(args,path):
    pass


# Split source TIFF file names reproducibly at the recording level.
def split_train_val(data_dir, train_ratio=0.8, seed=211):


    data_dir = Path(data_dir)
    target_dir = data_dir / "target"

    if not target_dir.is_dir():
        raise FileNotFoundError(f"Target directory not found: {target_dir}")

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")

    tif_files = sorted([
        f.name for f in target_dir.iterdir()
        if f.is_file() and f.suffix.lower() in (".tif", ".tiff")
    ])

    if len(tif_files) < 2:
        raise ValueError("At least 2 TIFF files are required.")

    rng = random.Random(seed)
    rng.shuffle(tif_files)

    n_total = len(tif_files)
    n_train = max(1, min(n_total - 1, round(n_total * train_ratio)))

    train_files = tif_files[:n_train]
    val_files = tif_files[n_train:]

    train_txt = data_dir / "Train.txt"
    val_txt = data_dir / "Val.txt"

    with open(train_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(train_files) + "\n")

    with open(val_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(val_files) + "\n")

    print(f"Total TIFF files : {n_total}")
    print(f"Training files   : {len(train_files)}")
    print(f"Validation files : {len(val_files)}")
    print(f"Train list saved : {train_txt}")
    print(f"Val list saved   : {val_txt}")

    return train_files, val_files
