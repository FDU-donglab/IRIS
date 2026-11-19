# Training and validation routines for IRIS and comparison networks.

import datetime
import os.path
import yaml
import time
import os
import math
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import dataset
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
import random
import warnings
import tifffile
from scipy.ndimage import zoom
from torchinfo import summary
from models.SwinIR import SwinIR
from models.ESRGAN import ESRGAN
from models.IRIS import IRIS
from models.UNet import UNet
from models.RCAN import RCAN
import samplings
from torch.cuda.amp import GradScaler, autocast
from utils import args2json
from loss_fn import CharbonnierLoss, CompositeLoss


# Own the training loop, validation logic, and checkpoint handling.
class training_class():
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
        self.y_row = 256
        self.dimension = 1
        self.is_val = True
        self.fill = 'gaussian'
        self.set_params(params_dict)
        os.environ["CUDA_VISIBLE_DEVICES"] = self.GPU
        self.set_seed(211)


    def train(self, args):
        prev_time = time.time()
        time_start = time.time()
        loss_MSE = torch.nn.MSELoss().cuda()
        scaler = GradScaler()
        pth_path = ''

        self.y_row = int(self.y_patch_size/self.down_ratio)*self.down_ratio

        print('****************Loading Trainsets***************')
        train_data = dataset.PairedVolumetricH5Dataset(input_data_dir=self.data_dir+'/input', target_data_dir=self.data_dir+'/target',
                                                       is_train=True, x_patch_size=self.x_patch_size, y_patch_size=self.y_patch_size,
                                                       down_ratio=self.down_ratio, dimension=self.dimension)
        trainloader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers,
                                 pin_memory=self.pin_memory, drop_last=True)

        if self.is_val:
            print('****************Loading Valsets***************')
            val_data = dataset.PairedValidationSets(input_dir=self.data_dir+'/input', target_dir=self.data_dir+'/target',
                                                    downsample_index=self.down_ratio, mode='Val', t_patch=self.t_patch_size,
                                                    w_patch=self.x_patch_size, h_patch=self.y_patch_size,t_overlap=self.t_overlap,
                                                    w_overlap=self.x_overlap, h_overlap=self.y_overlap, dimension=self.dimension)
            valloader = DataLoader(val_data, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers,
                                pin_memory=self.pin_memory, drop_last=False)

        with pd.ExcelWriter(self.output_dir + '/Loss.xlsx', mode='w') as writer:
            loss_data = pd.DataFrame(columns=['Epoch', 'Train_Loss', 'Val_Loss'])
            loss_data.to_excel(writer, index=False)

        print('****************Start Training***************')
        AVE_Loss_train_list = []
        epoch_list = []
        epoch_list_val = []
        AVE_Loss_val_list = []

        for epoch in range(1, self.epochs+1):
            self.model.train()

            AVE_Loss_train = 0.0
            time_start_epoch = time.time()

            print(f'Epoch: {epoch}/{self.epochs}')
            print('****************Train****************')
            for iter, data in enumerate(trainloader):
                input, target = data
                input, target =input.squeeze(1), target.squeeze(1)

                num_row = int(self.down_ratio/2)

                if self.model_type == 'IRIS' or self.model_type =='UNet':
                    if self.fill == 'gaussian':
                        input = samplings.filled_with_noise(input, down_ratio=self.down_ratio)
                    else:
                        input = samplings.interpolation_sampling(input, down_ratio=self.down_ratio, mode=self.fill)
                    input, target = input.cuda(), target.cuda()

                elif self.model_type == 'IRIS-2D':
                    input = samplings.filled_with_noise_2D(input, self.down_ratio)
                    input, target = input.cuda(), target.cuda()
                    if input.shape[2] != target.shape[2] or input.shape[3] != target.shape[3]:
                        input = torch.nn.functional.pad(input, (0, target.shape[2]-input.shape[2], 0, target.shape[3]-input.shape[3]), value=0)

                else:
                    input, target = input.cuda(), target.cuda()


                self.optimizer.zero_grad()
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    output = self.model(input)
                    if output.shape[3] != target.shape[3] or output.shape[2] != target.shape[2]:
                        if output.shape[3] > target.shape[3] and output.shape[2] > target.shape[2]:
                            output = output[:,  :, 0:target.shape[2], 0:target.shape[3]]
                        else:
                            target = target[:,  :, 0:output.shape[2], 0:output.shape[3]]

                    if epoch < 0.25*self.epochs :
                        # Exclude acquired scan rows during the initial masked-loss phase.
                        mask = torch.arange(output.shape[-2], device=output.device) % self.down_ratio != self.down_ratio // 2
                        Loss_train = MSE(output[..., mask, :], target[..., mask, :])
                    else:
                        Loss_train = MSE(output, target)

                scaler.scale(Loss_train).backward()
                scaler.step(self.optimizer)
                scaler.update()
                AVE_Loss_train += Loss_train.item() / len(trainloader)

                batches_done = epoch * len(trainloader) + iter
                batches_left = self.epochs * len(trainloader) - batches_done
                time_left = datetime.timedelta(seconds=int(batches_left * (time.time() - prev_time)))
                prev_time = time.time()


                if iter % 1 == 0:
                    time_end = time.time()
                    print(
                        '\r[Epoch %d/%d] [Batch %d/%d] [MSE_Loss: %.8f] [ETA: %s] [Time cost: %.2d s]    '
                        % (
                            epoch,
                            self.epochs,
                            iter + 1,
                            len(trainloader),
                            Loss_train.item(),
                            time_left,
                            time_end - time_start,
                        ),
                        end=' '
                    )
                if (epoch) % 50== 0 and (iter + 1) == len(trainloader):
                    print('\n', end=' ')
                    pth_path = self.save_model(epoch, iter)
                    args.pth_path = pth_path

                if epoch % 50 == 0 and epoch != 0:
                    output1 = output.cpu().detach().numpy()
                    output_save_path = self.output_dir + '/output/' + f'Epoch{epoch}_iter{iter}' + 'output.tif'
                    os.makedirs(os.path.dirname(output_save_path), exist_ok=True)
                    tifffile.imwrite(output_save_path, output1)


            self.lr_scheduler.step()
            time_end_epoch = time.time()

            print('\n[Epoch %d/%d] [AVE_Loss: %.10f]   '
                        % (
                            epoch,
                            self.epochs,
                            AVE_Loss_train,
                        ),
                    )

            AVE_Loss_train_list.append(AVE_Loss_train)
            plt.figure()
            epoch_list.append(epoch+1)
            plt.plot(epoch_list, AVE_Loss_train_list)
            plt.xlabel('Number of Epoch')
            plt.ylabel('Loss')
            plt.title('Loss Curve')
            plt.savefig(self.output_dir + '/TrainLoss.png')

            del input, target, output,

            print(f'Epoch{epoch}-Memory allocated:{torch.cuda.memory_allocated() / 1e6:.2f} MB')

            if self.is_val:
                if epoch % 5 == 0:
                    print('****************Val****************')
                    with torch.no_grad():
                        self.model.eval()
                        output_patches = []
                        output_indices = []

                        AVE_Loss_val = 0.0

                        for iter, data in enumerate(valloader):
                            input, target, image_indices, t_indices, h_indices, w_indices = data
                            input, target = input.squeeze(1), target.squeeze(1)

                            if self.model_type == 'IRIS' or self.model_type == 'UNet':
                                if self.fill == 'gaussian':
                                    input = samplings.filled_with_noise(input, down_ratio=self.down_ratio)
                                else:
                                    input = samplings.interpolation_sampling(input, down_ratio=self.down_ratio, mode=self.fill)
                                input, target = input.cuda(), target.cuda()

                            elif self.model_type == 'IRIS-2D':
                                input = samplings.filled_with_noise_2D(input, self.down_ratio)
                                input, target = input.cuda(), target.cuda()
                                if input.shape[2] != target.shape[2] or input.shape[3] != target.shape[3]:
                                    input = torch.nn.functional.pad(input, (0, target.shape[2]-input.shape[2], 0, target.shape[3]-input.shape[3]), value=0)

                            else:
                                input, target = input.cuda(), target.cuda()

                            output = self.model(input)

                            if output.shape[3] != target.shape[3] or output.shape[2] != target.shape[2]:
                                if output.shape[3] > target.shape[3] and output.shape[2] > target.shape[2]:
                                    output = output[:,  :, 0:target.shape[2], 0:target.shape[3]]
                                else:
                                    target = target[:,  :, 0:output.shape[2], 0:output.shape[3]]
                            if epoch < 0.6*self.epochs :
                        # Exclude acquired scan rows during the initial masked-loss phase.
                                mask = torch.arange(output.shape[-2], device=output.device) % self.down_ratio != self.down_ratio // 2
                                Loss_train = MSE(output[..., mask, :], target[..., mask, :])
                            else:
                                Loss_val = MSE(output, target)

                            AVE_Loss_val += Loss_val.item() / len(valloader)

                            if output.shape[-2] != self.y_patch_size:
                                num_rows_to_add = self.y_patch_size - output.shape[-2]
                                zero_rows = np.zeros((output.shape[0], output.shape[1], num_rows_to_add, output.shape[3]))
                                zero_rows = torch.from_numpy(zero_rows).to(torch.float32).cuda()
                                output = torch.cat((output, zero_rows), dim=-2)

                            if output.shape[-1] != self.x_patch_size:
                                num_cols_to_add = self.x_patch_size - output.shape[-1]
                                zero_cols = np.zeros((output.shape[0], output.shape[1], output.shape[2], num_cols_to_add))
                                zero_cols = torch.from_numpy(zero_cols).to(torch.float32).cuda()
                                output = torch.cat((output, zero_cols), dim=-1)

                            output_patches.extend(output)
                            output_indices.extend(
                                (image_indices, t_indices, h_indices, w_indices)
                                for image_indices, t_indices, h_indices, w_indices in zip(
                                    image_indices, t_indices, h_indices, w_indices
                                )
                            )

                            if iter % 1 == 0:
                                print(
                                    '\r[Epoch %d/%d] [Batch %d/%d] [Total_Loss: %.10f]   '
                                    % (
                                        epoch,
                                        self.epochs,
                                        iter + 1,
                                        len(valloader),
                                        Loss_val.item(),
                                    ),
                                    end=''
                                )


                        print('\n[Epoch %d/%d] [AVE_Loss: %.6f]    '
                                % (
                                    epoch,
                                    self.epochs,
                                    AVE_Loss_val,
                                ),
                            )
                        AVE_Loss_val_list.append(AVE_Loss_val)
                        epoch_list_val.append(epoch)
                        plt.figure()
                        plt.plot(epoch_list_val, AVE_Loss_val_list)
                        plt.xlabel('Number of Epoch')
                        plt.ylabel('Loss')
                        plt.title('Loss Curve')
                        plt.savefig(self.output_dir + '/ValLoss.png')

                        output_patches = torch.stack(output_patches)
                        restructed_images = val_data.reconstruct_target_dataset(output_patches, output_indices)

                        if epoch % 50 == 0:
                            for i in range(len(val_data.inputFileNames)):
                                base_dir = self.output_dir + '/val'

                                result_path = os.path.join(base_dir, f'E_{epoch}_{val_data.inputFileNames[i]}')
                                os.makedirs(os.path.dirname(result_path), exist_ok=True)
                                tifffile.imwrite(result_path, torch.clamp(restructed_images[i], 0.0, 65535.0).type(torch.uint16).cpu().numpy())

                    del input, target, output, output_patches, output_indices, restructed_images

            if epoch % 10 == 0:
                new_loss_data = pd.DataFrame({'Epoch': [epoch], 'Train_Loss': [AVE_Loss_train], 'Val_Loss': [AVE_Loss_val]})
            else:
                new_loss_data = pd.DataFrame({'Epoch': [epoch], 'Train_Loss': [AVE_Loss_train]})
            with pd.ExcelWriter(self.output_dir + '/Loss.xlsx', mode='a', if_sheet_exists='overlay') as writer:
                new_loss_data.to_excel(writer, index=False, startrow=writer.sheets['Sheet1'].max_row, header=False)

            del Loss_train, AVE_Loss_train
            torch.cuda.empty_cache()

            print(f'Epoch{epoch}-Memory allocated:{torch.cuda.memory_allocated() / 1e6:.2f} MB')

            print("Save json...")
            args.mode = 'test'
            args.pth_dir = self.pth_dir
            args.results_dir = self.output_dir
            args2json(args, self.pth_dir + "/config.json")
            print(' ')

        args.x_overlap = 0.25
        args.y_overlap = 0.25
        args.gpu_ids = '0'
        print('Training finished. All models saved to disk.')

    def save_model(self, epoch, iter):
        model_save_name = self.pth_path + '/E_' + str(epoch + 1).zfill(4) + '_Iter_' + str(iter + 1).zfill(4) + '.pth'

        model_to_save = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model

        torch.save({'model_state_dict': model_to_save.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer is not None else None,
                    'scheduler_state_dict': self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
                    }
                    , model_save_name)
        return model_save_name

    def set_params(self, params_dict):
        for key, value in params_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)
        self.ngpu = str(self.GPU).count(',') + 1
        print('\033[1;31mTraining parameters -----> \033[0m')
        print(self.__dict__)

    def initialize_network(self):
        print('\033[1;31mInitialize Network -----> \033[0m')

        if self.model_type[0:9] == 'IRIS':
            self.model = IRIS()
        elif self.model_type == 'SwinIR':
            self.model = SwinIR(upscale=self.down_ratio, in_chans=self.t_patch_size, img_size=self.x_patch_size)
        elif self.model_type == 'ESRGAN':
            self.model = ESRGAN(in_channels=self.t_patch_size, upscale=self.down_ratio)
        elif self.model_type == 'UNet':
            self.model = UNet(channel=self.t_patch_size)
        elif self.model_type == 'RCAN':
            self.model = RCAN(scale_factor=self.down_ratio, n_colors=self.t_patch_size,)
        else:
            raise ValueError('Invalid model type: {}'.format(self.model_type))

        print('Model Type: ', self.model_type)
        self.model = self.model.cuda()

        self.optimizer = torch.optim.AdamW(params=self.model.parameters(), lr=self.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.05)
        lr_func = lambda epoch: min((epoch + 1) / (self.epochs*0.1 + 1e-8), 0.5 * (math.cos(epoch / self.epochs * math.pi) + 1))
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_func, verbose=True)


    def distribute_GPU(self):


        print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))

        if torch.cuda.is_available():
            self.model = self.model.cuda()
            self.model = nn.DataParallel(self.model, device_ids=range(self.ngpu))
            print('\033[1;31mUsing {} GPU(s) for training -----> \033[0m'.format(torch.cuda.device_count()))

    def prepare_file(self):
        if self.data_dir[-1] != '/':
            self.data_name = self.data_dir.split("/")[-1]
        else:
            self.data_name = self.data_dir.split("/")[-2]

        pth_name = self.data_name + '_' + datetime.datetime.now().strftime("%Y%m%d%H%M")
        print('pth_name', pth_name)
        self.pth_dir = str(Path(__file__).resolve().parent.joinpath(f'pth_{self.model_type}_{self.down_ratio}x_')) + datetime.datetime.now().strftime("%Y%m%d%H%M")
        self.pth_path = self.pth_dir
        print('pth file save path: ', self.pth_dir)

        self.output_dir = str(Path(__file__).resolve().parent.joinpath(f'results_{self.model_type}_{self.down_ratio}x_')) + datetime.datetime.now().strftime("%Y%m%d%H%M")
        print('Results file save path: ', self.output_dir)

        if not os.path.exists(self.pth_path):
            os.makedirs(self.pth_path)

        if not os.path.exists(self.output_dir):
            os.mkdir(self.output_dir)

    def save_yaml_train(self):
        yaml_name = self.pth_path + '//para.yaml'
        para = {
            'data_dir': 0,
            'epochs': 0,
            'batch_size': 0,
            'GPU': 0,
            'num_workers': 0,
            'lr': 0,
            'weight_pth': 0,
            'pin_memory': 0,
            'output_dir': 0,
            'pth_dir': 0,
            'down_ratio': 0,
            'model_type': 0,
        }

        para['data_dir'] = self.data_dir
        para['epochs'] = self.epochs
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

    @staticmethod
    def mask_generator(shape, factor, mask_type='linear'):

        B, C, H, W = shape

        mask = np.zeros(shape, dtype=np.uint8)
        if mask_type == 'linear':
            mask[::, ::, ::factor, ::] = 1
        elif mask_type == 'resonant':
            for y in range(H):
                row = (y % factor)
                if y % 2 == 0:
                    indices = np.arange(row, W, factor)
                else:
                    indices = np.arange(-1-row, -W-1, -factor)
                mask[::, ::, y, indices] = 1
        return mask

    def set_seed(self, seed=0):
        print(f'Using seed: {seed}')
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

    def pad_to_target(input, target, value=0):


        print('input shape: ', input.shape)
        print('target shape: ', target.shape)
        h_diff = target.shape[2] - input.shape[2]
        w_diff = target.shape[3] - input.shape[3]

        if h_diff > 0 or w_diff > 0:
            return torch.nn.functional.pad(input, (0, w_diff, 0, h_diff), value=value)
        else:
            return input


    def run(self, args):
        warnings.filterwarnings("ignore", category=UserWarning)
        self.prepare_file()
        self.save_yaml_train()
        self.initialize_network()
        self.distribute_GPU()
        self.train(args)
