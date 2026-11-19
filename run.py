# Patch-based inference and weighted reconstruction of image volumes.

import datetime
import os.path
import yaml
import time
import os
import torch
from torch.utils.data import  DataLoader
import torch.nn as nn
import dataset
import numpy as np
from pathlib import Path
import random
import tifffile
import sys
import h5py
from glob import glob
import samplings
from tqdm import tqdm
from models.SwinIR import SwinIR
from models.ESRGAN import ESRGAN
from models.IRIS import IRIS
from models.UNet import UNet
from models.RCAN import RCAN


# Blend overlapping output patches back into a volume.
class H5Reconstructor:
    def __init__(self, model, device='cuda:0', down_ratio=2, model_type='IRIS',
                 batch_size=1, blend_width=20, fill='gaussian'):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.model.cuda()
        self.model.eval()
        self.down_ratio = down_ratio
        self.model_type = model_type
        self.blend_width = blend_width
        self.fill = fill

    def create_weight_mask_2d(self, height, width, blend_width=None):
        if blend_width is None:
            blend_width = self.blend_width

        blend_h = min(blend_width, height // 2)
        blend_w = min(blend_width, width // 2)

        weight_mask = np.ones((height, width), dtype=np.float32)

        if blend_h == 0 or blend_w == 0:
            return weight_mask

        blend_window_h = np.linspace(0, 1, blend_h)
        blend_window_w = np.linspace(0, 1, blend_w)

        for i in range(blend_h):
            weight_mask[i, :] *= blend_window_h[i]

        for i in range(blend_h):
            weight_mask[height - blend_h + i, :] *= blend_window_h[blend_h - i - 1]

        for j in range(blend_w):
            weight_mask[:, j] *= blend_window_w[j]

        for j in range(blend_w):
            weight_mask[:, width - blend_w + j] *= blend_window_w[blend_w - j - 1]

        return weight_mask

    def create_weight_mask_3d(self, t_size, y_size, x_size, blend_width=None):
        if blend_width is None:
            blend_width = self.blend_width

        spatial_weight = self.create_weight_mask_2d(y_size, x_size, blend_width)

        weight_mask_3d = np.ones((t_size, y_size, x_size), dtype=np.float32)
        for t in range(t_size):
            weight_mask_3d[t, :, :] = spatial_weight

        return weight_mask_3d

    def create_weight_mask_2d_cosine(self, height, width, blend_width=None):
        if blend_width is None:
            blend_width = self.blend_width

        blend_h = min(blend_width, height // 2)
        blend_w = min(blend_width, width // 2)

        weight_mask = np.ones((height, width), dtype=np.float32)

        if blend_h == 0 or blend_w == 0:
            return weight_mask

        blend_window_h = 0.5 * (1 - np.cos(np.linspace(0, np.pi, blend_h)))
        blend_window_w = 0.5 * (1 - np.cos(np.linspace(0, np.pi, blend_w)))

        for i in range(blend_h):
            weight_mask[i, :] *= blend_window_h[i]
            weight_mask[height - blend_h + i, :] *= blend_window_h[blend_h - i - 1]

        for j in range(blend_w):
            weight_mask[:, j] *= blend_window_w[j]
            weight_mask[:, width - blend_w + j] *= blend_window_w[blend_w - j - 1]

        return weight_mask

    def create_weight_mask_3d_cosine(self, t_size, y_size, x_size, blend_width=None):
        if blend_width is None:
            blend_width = self.blend_width

        spatial_weight = self.create_weight_mask_2d_cosine(y_size, x_size, blend_width)

        weight_mask_3d = np.ones((t_size, y_size, x_size), dtype=np.float32)
        for t in range(t_size):
            weight_mask_3d[t, :, :] = spatial_weight

        return weight_mask_3d

    def process_h5(self, h5_path, output_folder, use_cosine_blend=False):
        with h5py.File(h5_path, 'r') as hf:
            required = ['patches', 'positions', 'stats']
            for ds in required:
                if ds not in hf:
                    raise ValueError(f"Missing required data: {ds}")

            patches = hf['patches'][:]
            positions = hf['positions'][:]
            stats = hf['stats'][:]
            original_shape = hf.attrs['original_shape']
            padded_shape = hf.attrs['padded_shape']
            normalized = hf.attrs.get('normalized', False)

        if self.model_type == 'IRIS' or self.model_type == 'UNet':
            recon_buffer = np.zeros((original_shape[0], original_shape[1]*self.down_ratio, original_shape[2]), dtype=np.float32)
            weight_map = np.zeros((original_shape[0], original_shape[1]*self.down_ratio, original_shape[2]), dtype=np.float32)
        elif self.model_type == 'IRIS-2D':
            recon_buffer = np.zeros((original_shape[0], original_shape[1]*self.down_ratio, original_shape[2]*self.down_ratio), dtype=np.float32)
            weight_map = np.zeros((original_shape[0], original_shape[1]*self.down_ratio, original_shape[2]*self.down_ratio), dtype=np.float32)
        else:
            recon_buffer = np.zeros((original_shape[0], original_shape[1]*self.down_ratio, original_shape[2]*self.down_ratio), dtype=np.float32)
            weight_map = np.zeros((original_shape[0], original_shape[1]*self.down_ratio, original_shape[2]*self.down_ratio), dtype=np.float32)

        num_patches = len(patches)
        all_outputs = []

        with torch.no_grad():
            for i in tqdm(range(0, num_patches, self.batch_size),
                         desc=f"Processing {os.path.basename(h5_path)[:-3]}.tif"):
                batch = patches[i:i+self.batch_size]

                batch_tensor = torch.from_numpy(batch).float().cuda()
                num_row = int(self.down_ratio/2)

                if self.model_type == 'IRIS' or self.model_type == 'UNet':
                    if self.fill == 'gaussian':
                        input = samplings.filled_with_noise(batch_tensor, down_ratio=self.down_ratio)
                    else:
                        input = samplings.interpolation_sampling(batch_tensor, down_ratio=self.down_ratio, mode=self.fill)
                elif self.model_type == 'IRIS-2D':
                    input = self.filled_with_noise_2D(batch_tensor, down_ratio=self.down_ratio)
                else:
                    input = batch_tensor


                output = self.model(input)

                all_outputs.append(output.cpu().numpy())

        # Collect batched predictions before spatial reassembly.
        all_outputs = np.concatenate(all_outputs, axis=0)

        for idx in tqdm(range(num_patches), desc="Reconstructing with blending"):
            output_patch = all_outputs[idx]
            t_start, t_end, y_start, y_end, x_start, x_end = positions[idx]

            mean, std = stats[idx]

            if self.model_type == 'IRIS' or self.model_type == 'UNet':
                y_start_new = y_start * self.down_ratio
                y_end_new = y_end * self.down_ratio

                x_start_new = x_start
                x_end_new = x_end
            elif self.model_type == 'IRIS-2D':
                y_start_new = y_start * self.down_ratio
                y_end_new = y_end * self.down_ratio

                x_start_new = x_start * self.down_ratio
                x_end_new = x_end * self.down_ratio
            else:
                y_start_new = y_start * self.down_ratio
                y_end_new = y_end * self.down_ratio

                x_start_new = x_start * self.down_ratio
                x_end_new = x_end * self.down_ratio

            if t_end <= t_start or y_end_new <= y_start_new or x_end_new <= x_start_new:
                print(f"Warning: Skipping patch {idx} due to invalid coordinates")
                print(f"t: {t_start}-{t_end}, y: {y_start_new}-{y_end_new}, x: {x_start_new}-{x_end_new}")
                continue

            target_t = t_end - t_start
            target_y = y_end_new - y_start_new
            target_x = x_end_new - x_start_new

            if normalized:
                output_patch = output_patch * std + mean

            if output_patch.ndim == 2:
                output_patch = output_patch[np.newaxis, :, :]

            if output_patch.shape != (target_t, target_y, target_x):
                try:
                    adjusted_patch = np.zeros((target_t, target_y, target_x), dtype=output_patch.dtype)
                    copy_t = min(output_patch.shape[0], target_t)
                    copy_y = min(output_patch.shape[1], target_y)
                    copy_x = min(output_patch.shape[2], target_x)
                    adjusted_patch[:copy_t, :copy_y, :copy_x] = output_patch[:copy_t, :copy_y, :copy_x]
                    output_patch = adjusted_patch
                except Exception as e:
                    print(f"Error adjusting patch shape: {e}")
                    print(f"Output patch shape: {output_patch.shape}, target shape: {(target_t, target_y, target_x)}")
                    continue

            if use_cosine_blend:
                weight_mask = self.create_weight_mask_3d_cosine(target_t, target_y, target_x)
            else:
                weight_mask = self.create_weight_mask_3d(target_t, target_y, target_x)

            try:
                weighted_patch = output_patch * weight_mask

                recon_buffer[t_start:t_end, y_start_new:y_end_new, x_start_new:x_end_new] += weighted_patch
                weight_map[t_start:t_end, y_start_new:y_end_new, x_start_new:x_end_new] += weight_mask
            except ValueError as e:
                print(f"Error updating buffer for patch {idx}: {e}")
                print(f"Buffer slice - t: {t_start}:{t_end}, y: {y_start_new}:{y_end_new}, x: {x_start_new}:{x_end_new}")
                print(f"Output patch shape: {output_patch.shape}")
                print(f"Target region shape: {(t_end-t_start, y_end_new-y_start_new, x_end_new-x_start_new)}")
                continue

        print('Processing weight map...')
        weight_map[weight_map == 0] = 1e-6
        final_recon = recon_buffer / weight_map

        print('Cropping to original shape...')
        if self.model_type == 'IRIS' or self.model_type == 'UNet':
            final_recon = final_recon[:original_shape[0],
                                :original_shape[1]*self.down_ratio,
                                :original_shape[2]]
        elif self.model_type == 'IRIS-2D':
            final_recon = final_recon[:original_shape[0],
                                :original_shape[1]*self.down_ratio,
                                :original_shape[2]*self.down_ratio]

        print(f"Final reconstruction shape: {final_recon.shape}")

        final_recon = np.clip(final_recon, 0, 65535)
        final_recon = final_recon.astype(np.uint16)
        print(f"Final reconstruction data type: {final_recon.dtype}")

        print('Saving result...')
        os.makedirs(output_folder, exist_ok=True)
        output_path = os.path.join(output_folder,
                                os.path.basename(h5_path).replace('.h5', '.tif'))
        tifffile.imwrite(output_path, final_recon, compression='zlib', bigtiff=True)

        return output_path


    def filled_with_noise_2D(self, img, down_ratio=8):
        B, C, H, W = img.shape
        H_extended = H * down_ratio
        W_extended = W * down_ratio

        extended = torch.randn(B, C, H_extended, W_extended,
                            device=img.device,
                            dtype=img.dtype)*0.1

        indices_h = torch.arange(0, H_extended, down_ratio, device=img.device)
        indices_w = torch.arange(0, W_extended, down_ratio, device=img.device)

        grid_h, grid_w = torch.meshgrid(indices_h, indices_w, indexing='ij')

        extended[:, :, grid_h, grid_w] = img

        return extended


# Initialize checkpoints and execute batch reconstruction.
class running_class():
    def __init__(self, params_dict):
        self.batch_size = 1
        self.epochs = 1
        self.num_workers = 0
        self.pin_memory = False
        self.lr = 0.0001
        self.GPU = '0'
        self.ngpu = 1
        self.data_dir = ''
        self.output_dir = str(Path(__file__).resolve().parent.joinpath('results'))
        self.pth_dir = str(Path(__file__).resolve().parent.joinpath('pth'))
        self.down_ratio = 1
        self.model_type = 'IRIS'
        self.x_patch_size = 64
        self.y_patch_size = 64
        self.t_patch_size = 10
        self.x_overlap = 0.3
        self.y_overlap = 0.3
        self.t_overlap = 0.5
        self.y_row = 512
        self.fill = 'gaussian'
        self.set_params(params_dict)
        os.environ["CUDA_VISIBLE_DEVICES"] = self.GPU
        self.set_seed(211)

    def main(self, args):
        self.y_row = int(512/self.down_ratio)*self.down_ratio
        pth_count = 0

        if '.pth' in self.model_list:
            pth_count = pth_count + 1
            pth_name = self.model_list
            output_path_name = self.output_path + '/' + pth_name.replace('.pth', '')
            if not os.path.exists(output_path_name):
                os.mkdir(output_path_name)

            model_name = self.pth_dir + '/' + pth_name
            print(model_name)
            checkpoint = torch.load(model_name, map_location=torch.device('cuda:0'))
            print("Checkpoint keys:", checkpoint.keys())
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            self.model.eval()

            self.model.cuda()
            print('Testing the last model by default:')


            print('****************Start Testing***************')
            with torch.no_grad():
                reconstructor = H5Reconstructor(self.model, device='cuda:' + self.GPU, down_ratio=self.down_ratio, model_type=self.model_type, batch_size=self.batch_size, fill=self.fill)

                h5_files = glob(os.path.join(self.data_dir + '/H5', '*.h5'))
                for h5_path in h5_files:
                    try:
                        result_path = reconstructor.process_h5(h5_path, self.output_path)
                        print(f"Successfully processed: {result_path}")
                    except Exception as e:
                        print(f"Failed to process {h5_path}: {str(e)}")

            print(' ')

        print('Testing finished. All results saved to disk.')

    def prepare_file(self):
        if self.data_dir[-1] != '/':
            self.data_name = self.data_dir.split("/")[-1]
        else:
            self.data_name = self.data_dir.split("/")[-2]

        if not os.path.exists(self.output_dir):
            os.mkdir(self.output_dir)
        current_time = datetime.datetime.now().strftime('%Y%m%d%H%M')
        self.output_path = self.output_dir + '/' + 'DataFolderIs_' + self.data_name + '_' + current_time
        if not os.path.exists(self.output_path):
            os.mkdir(self.output_path)

    def read_modellist(self):

        model_path = self.pth_dir
        model_file_list = list(os.walk(model_path, topdown=False))[-1][-1]
        model_list = [item for item in model_file_list if '.pth' in item]
        model_list.sort()
        try:
            self.model_list = model_list[-1]
        except Exception as e:
            print('\033[1;31mThere is no .pth file in the models directory! \033[0m')
            sys.exit()
        self.model_list_length = 1

    def read_imglist(self):
        im_folder = self.data_dir
        self.img_list = list(os.walk(im_folder, topdown=False))[-1][-1]
        self.img_list.sort()
        print('\033[1;31mStacks for processing -----> \033[0m')

    def save_yaml_test(self):


        yaml_name = self.output_path + '//para.yaml'
        para = {
            'data_dir': 0,
            'batch_size': 0,
            'GPU': 0,
            'num_workers': 0,
            'lr': 0,
            'pth_dir': 0,
            'ouput_dir':0,
            'pin_memory': 0,
            'output_dir': 0,
            'pth_dir': 0,
            'down_ratio': 0,
            'model_type': 0,
        }

        para['data_dir'] = self.data_dir
        para['batch_size'] = self.batch_size
        para['GPU'] = self.GPU
        para['num_workers'] = self.num_workers
        para['lr'] = self.lr
        para['pin_memory'] = self.pin_memory
        para['output_dir'] = self.output_dir
        para['pth_dir'] = self.pth_dir
        para['down_ratio'] = self.down_ratio
        para['model_type'] = self.model_type

        with open(yaml_name, 'w') as f:
            yaml.dump(para, f)

    def initialize_network(self):
        if self.model_type == 'IRIS':
            self.model = IRIS()
        elif self.model_type == 'SwinIR':
            self.model = SwinIR(upscale=self.down_ratio, in_chans=self.t_patch_size, img_size=self.x_patch_size)
        elif self.model_type == 'ESRGAN':
            self.model = ESRGAN(in_channels=self.t_patch_size, upscale=self.down_ratio)
        elif self.model_type == 'IRIS-2D':
            self.model = IRIS(num_channels=self.t_patch_size, down_ratio=self.down_ratio, xy_size=self.x_patch_size, num_blocks=4, patch_size=32)
        elif self.model_type == 'UNet':
            self.model = UNet(channel=self.t_patch_size)
        elif self.model_type == 'RCAN':
            self.model = RCAN(scale_factor=self.down_ratio, n_colors=self.t_patch_size,)
        else:
            raise ValueError('Invalid model type: {}'.format(self.model_type))
        self.model = self.model.cuda()

    def distribute_GPU(self):


        print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))

        if torch.cuda.is_available():
            self.model = self.model.cuda()
            self.model = nn.DataParallel(self.model, device_ids=range(self.ngpu))
            print('\033[1;31mUsing {} GPU(s) for training -----> \033[0m'.format(torch.cuda.device_count()))

    def set_params(self, params_dict):
        for key, value in params_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def set_seed(self, seed=0):
        print(f'Using seed: {seed}')
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

    def run(self,args):
        self.prepare_file()
        self.read_modellist()
        self.read_imglist()
        self.save_yaml_test()
        self.initialize_network()
        self.main(args)
