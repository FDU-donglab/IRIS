# IRIS: Imaging Reconstruction from anIsotropic Sparse Sampling

IRIS is a deep-learning-based image reconstruction framework for two-photon microscopy. It reconstructs densely sampled images from data acquired with anisotropic sparse sampling: measurements are retained along the fast-scanning axis, while sampling is reduced along the slow-scanning axis. The repository provides the IRIS network, training and inference pipelines, comparison architectures, a pretrained 8× model, and a small TIFF demo dataset.

This README describes environment setup, training-data preparation, model training, and inference with the pretrained model included in this repository.

## Contents

- [Repository structure](#repository-structure)
- [Environment setup](#environment-setup)
- [Quick start: run the pretrained 8x model](#quick-start-run-the-pretrained-8x-model)
- [Prepare data for training](#prepare-data-for-training)
- [Train an IRIS model](#train-an-iris-model)
- [Run inference on your own data](#run-inference-on-your-own-data)
- [Implementation notes](#implementation-notes)
- [Citation and license](#citation-and-license)

## Repository structure

```text
IRIS-main/
├── main.py
├── params.json
├── requirements.txt
├── train.py
├── run.py
├── demo_train_pipeline.py
├── demo_test_pipeline.py
├── tif2h5.py
├── dataset.py
├── samplings.py
├── patchify.py
├── utils.py
├── models/
│   ├── IRIS.py
│   ├── ESRGAN.py
│   ├── RCAN.py
│   ├── SwinIR.py
│   └── UNet.py
├── demo/
│   ├── GCaMP6S_GT.tif
│   └── input/
│       └── GCaMP6S_input.tif
└── pth_IRIS_8x_202611301412/
    ├── E_0201_Iter_0125.pth
    ├── config.json
    └── para.yaml
```

| Path | Description |
|---|---|
| `main.py` | Command-line entry point for training and inference |
| `train.py` | Model training, validation, and checkpoint saving |
| `run.py` | Patch-based inference and weighted reconstruction |
| `demo_train_pipeline.py` | Training-data preprocessing and training workflow |
| `demo_test_pipeline.py` | Inference preprocessing and reconstruction workflow |
| `tif2h5.py` | TIFF-to-HDF5 preprocessing |
| `dataset.py` | Training and validation dataset loaders |
| `samplings.py` | Sparse-sampling simulation and missing-pixel initialization |
| `models/` | IRIS and comparison network definitions |
| `demo/input/GCaMP6S_input.tif` | Example 8× anisotropically sampled input sequence |
| `demo/GCaMP6S_GT.tif` | Corresponding densely sampled ground-truth sequence |
| `pth_IRIS_8x_202611301412/` | Configuration and pretrained 8× IRIS checkpoint |

## Environment setup

### Requirements

The code requires:

- Python 3.11
- PyTorch with CUDA support
- An NVIDIA GPU and a compatible NVIDIA driver

The reference software environment for this project used Python 3.11 and PyTorch 2.5.0. The commands below install the matching PyTorch 2.5.0 / torchvision 0.20.0 pair using the CUDA 12.1 wheel. If your NVIDIA driver requires a different CUDA wheel, select the corresponding PyTorch 2.5.0 build (for example, `cu118` or `cu124`) from the [PyTorch previous-versions installation page](https://pytorch.org/get-started/previous-versions/).

### Create a Conda environment

```bash
conda create -n iris python=3.11 -y
conda activate iris
python -m pip install --upgrade pip
```

### Install PyTorch

Example for the CUDA 12.1 wheel:

```bash
python -m pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu121
```

### Install the remaining dependencies

```bash
python -m pip install numpy==1.24.3 h5py scikit-image pyyaml matplotlib pandas tifffile scipy torchinfo tqdm einops timm openpyxl
```

> **Note:** `requirements.txt` records the Python and PyTorch dependencies in a non-standard pip format (`python==3.11` and `pytorch`). Install Python and the CUDA-enabled `torch`/`torchvision` packages using the commands above, then install the remaining packages. Do not use `pip install -r requirements.txt` as-is.

### Verify the installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected')"
```

The current training and inference implementation calls CUDA operations directly. A CUDA-enabled NVIDIA GPU is therefore required; CPU-only execution is not supported by the current pipeline.

## Quick start: run the pretrained 8x model

The repository includes a pretrained IRIS model for 8× reconstruction along the slow-scanning axis. The supplied demo input and ground truth are:

| Item | File | Array shape |
|---|---|---|
| Sparse input | `demo/input/GCaMP6S_input.tif` | `(30, 64, 512)` |
| Ground truth | `demo/GCaMP6S_GT.tif` | `(30, 512, 512)` |

The TIFF array convention is `(T, Y, X)`. For this demo, the input has 64 sampled rows and 512 columns; IRIS reconstructs the slow-axis dimension by a factor of 8 while retaining the fast-axis dimension.

### Run the demo

Run the command from the `IRIS-main` repository root:

```bash
python main.py --config-path ./pth_IRIS_8x_202611301412/config.json --test-path ./demo/input
```

The command uses:

- Model architecture: `IRIS`
- Upsampling factor: `8`
- Sampling dimension: `1` (slow-axis / Y-axis only)
- Checkpoint directory: `./pth_IRIS_8x_202611301412`
- Checkpoint: `E_0201_Iter_0125.pth`
- Input TIFF: `./demo/input/GCaMP6S_input.tif`
- Missing-row initialization: Gaussian noise (`fill: "gaussian"`)
- Inference batch size: `1`

The inference script reads the `.pth` checkpoint from the directory specified by `pth_dir` in `config.json`. The current implementation selects the last checkpoint after sorting the `.pth` filenames in that directory. The supplied directory contains the checkpoint listed above.

### Output

The preprocessing step creates an intermediate HDF5 file:

```text
demo/input/H5/GCaMP6S_input.h5
```

The reconstructed TIFF is saved under the results directory specified by the demo configuration. The output folder includes a run-specific timestamp, for example:

```text
results_IRIS_8x_202611301412/
└── DataFolderIs_input_YYYYMMDDHHMM/
    └── GCaMP6S_input.tif
```

The reconstructed output is a 16-bit TIFF with the expected shape:

```text
(30, 512, 512), uint16
```

You can compare it with `demo/GCaMP6S_GT.tif`. The demo input directory is used to store the generated `H5/` intermediate data; the original input TIFF is not overwritten.

## Prepare data for training

Training uses paired sparse-input and dense-target TIFF recordings. Each input recording must have a corresponding target recording with the **same filename**.

### Required directory layout

For example:

```text
your_training_dataset/
├── input/
│   ├── recording_001.tif
│   ├── recording_002.tif
│   └── ...
└── target/
    ├── recording_001.tif
    ├── recording_002.tif
    └── ...
```

The `input/` and `target/` folders must contain matching recording names. Each pair must represent the same field of view and time sequence.

### TIFF dimensions for 8× IRIS (1D sampling)

TIFF stacks use the array convention `(T, Y, X)`:

- `target/`: densely sampled ground-truth sequence, with shape `(T, Y, X)`.
- `input/`: sparsely sampled sequence, with shape `(T, Y/8, X)`.

For example, a target stack of `(T, 512, 512)` should be paired with an input stack of `(T, 64, 512)` for 8× sampling along Y. The input TIFFs should contain the acquired sparse measurements; the training pipeline does not create the sparse input recordings from the target TIFFs automatically.

The current training pipeline supports 2D TIFF images and 3D TIFF stacks. For sequence-based training, use 3D TIFF stacks and ensure that each input-target pair has corresponding frames and spatial alignment.

## Train an IRIS model

### 1. Create a training configuration

Create a JSON file in the repository root, for example `train_config.json`. The following settings reproduce the main configuration used by the supplied 8× IRIS model; update `train_folder` and `gpu_ids` for your machine.

```json
{
    "train_folder": "./your_training_dataset",
    "down_ratio": 8,
    "upsampling_strategy": "IRIS",
    "dimension": 1,
    "gpu_ids": "0",
    "x_patch_size": 512,
    "y_patch_size": 512,
    "t_patch_size": 1,
    "x_overlap": 0.0,
    "y_overlap": 0.0,
    "t_overlap": 0.0,
    "epochs": 200,
    "batch_size": 1,
    "lr": 0.0001,
    "pin_memory": true,
    "num_workers": 4,
    "results_dir": "",
    "mode": "train",
    "test_path": "",
    "pth_dir": "",
    "pth_path": "",
    "fill": "gaussian"
}
```

Important parameters:

| Parameter | Description |
|---|---|
| `train_folder` | Root directory containing the `input/` and `target/` folders |
| `down_ratio` | Slow-axis reconstruction factor; set to `8` for this model configuration |
| `upsampling_strategy` | Network architecture; use `IRIS` for the IRIS model |
| `dimension` | `1` for slow-axis-only sampling; `2` for two-axis sampling |
| `gpu_ids` | GPU IDs visible to the training process, as a string (for example, `"0"` or `"0,1"`) |
| `x_patch_size`, `y_patch_size` | Target patch dimensions |
| `t_patch_size` | Number of frames per training patch |
| `epochs` | Number of training epochs |
| `batch_size` | Training batch size; reduce it if GPU memory is insufficient |
| `lr` | Initial learning rate |
| `fill` | Initialization of unmeasured pixels; use `gaussian` to match the supplied checkpoint |

### 2. Start training

Run from the repository root:

```bash
python main.py --config-path ./train_config.json
```

The training pipeline will:

1. Split recordings into training and validation sets at the TIFF-recording level (80% training and 20% validation; random seed 211).
2. Generate `Train.txt` and `Val.txt` in the training dataset root.
3. Convert training TIFF data into HDF5 patch datasets under `input/` and `target/`.
4. Initialize the selected network and train it using the configured parameters.
5. Evaluate the model on the validation recordings and save training logs and checkpoints.

The current preprocessing implementation samples every 20th frame when creating the training HDF5 patches and uses at most the first 500 frames of each training TIFF for this step. Validation loading also samples every 20th frame and uses at most the first 200 frames per validation TIFF.

### 3. Training outputs

Training creates two timestamped directories in the repository root:

```text
pth_IRIS_8x_YYYYMMDDHHMM/
└── ...
results_IRIS_8x_YYYYMMDDHHMM/
└── ...
```

The model directory contains model checkpoints, `para.yaml`, and an automatically generated `config.json` that can be used for inference. Checkpoints are saved every 50 epochs at the end of the corresponding epoch. The results directory contains training/validation loss records and curves, including `Loss.xlsx`, `TrainLoss.png`, and `ValLoss.png`.

The checkpoint filename uses the code's `epoch + 1` naming convention. Thus, the checkpoint saved at the end of epoch 200 may have a filename beginning with `E_0201_`.

> **Important when changing the dataset or patch settings:** `Train.txt`, `Val.txt`, and the generated HDF5 files are reused when they already exist. If you change the recordings, train/validation split, patch size, or overlap, remove the old `Train.txt` and `Val.txt` files and the generated training HDF5 files under `input/` and `target/` before rerunning preprocessing.

## Run inference on your own data

1. Place one or more sparsely sampled TIFF files in a folder. The current inference preprocessing scans for `.tif` files directly inside that folder (not recursively).
2. Use the `config.json` generated in the trained model's checkpoint directory, or copy the supplied demo configuration.
3. Check that `down_ratio`, `upsampling_strategy`, `dimension`, `fill`, and `pth_dir` match the model being used.
4. Run:

```bash
python main.py --config-path ./path/to/model/config.json --test-path ./path/to/sparse_input_folder
```

The inference pipeline creates an `H5/` subfolder inside the input folder, performs patch-based reconstruction, blends the reconstructed patches, and saves the output TIFF sequence in the configured results directory.

For the supplied checkpoint, use `down_ratio: 8`, `upsampling_strategy: "IRIS"`, `dimension: 1`, and `fill: "gaussian"`. The input TIFF should follow the same axis convention and sampling geometry as the training data: `(T, Y/8, X)` for a dense target geometry of `(T, Y, X)`.

## Implementation notes

- **GPU requirement:** The current implementation uses CUDA directly and does not provide a CPU inference path.
- **Inference GPU selection:** `demo_test_pipeline.py` currently sets the inference GPU to `0`. Change its `GPU = '0'` setting if you need to select a different visible GPU.
- **Gaussian filling:** With `fill: "gaussian"`, acquired rows are retained at the 8-row interval and unmeasured rows are initialized with Gaussian noise of standard deviation 0.1 before network inference.
- **Input file discovery:** The inference preprocessing currently searches for top-level files matching `*.tif`; use the `.tif` extension and avoid placing unrelated TIFF files in the same input folder.
- **Checkpoint selection:** The inference code sorts the `.pth` files in `pth_dir` and loads the last one. If the directory contains multiple checkpoints and a particular checkpoint is required, ensure that the intended checkpoint is selected.
- **Intermediate files:** HDF5 preprocessing files are stored in `H5/` under the input folder. They can be deleted and regenerated if the input TIFFs or inference patch settings change.
- **Configuration paths:** Run commands from the repository root, or use absolute paths in the JSON configuration and command-line arguments. The `results_dir` path is interpreted relative to the current working directory. Use forward slashes in paths for command-line arguments, including on Windows.
- **Sampling geometry:** The supplied checkpoint is configured for 8× reconstruction along Y only. Do not use it with 2D downsampling or a different sampling factor without an appropriately trained model.

## Citation and license

If you use IRIS in academic work, please cite the associated IRIS publication. The full bibliographic information and DOI can be added here after publication.

The repository does not currently include a `LICENSE` file. Unless a license is added, no permission for reuse or redistribution should be assumed. The comparison implementations may also be subject to their respective upstream licenses and attribution requirements; please review those terms before redistribution.
