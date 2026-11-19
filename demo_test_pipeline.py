# Prepare inference patches and reconstruct input TIFF volumes.

import tif2h5
import run


def goTesting(args):
    DATA_DIR = args.test_path
    BATCH_SIZE = args.batch_size
    GPU = '0'
    MODEL_TYPE = args.upsampling_strategy
    DOWN_RATIO = args.down_ratio
    X_Patch_SIZE = args.x_patch_size
    Y_Patch_SIZE = args.y_patch_size
    T_Patch_SIZE = args.t_patch_size
    X_OVERLAP = args.x_overlap
    Y_OVERLAP = args.y_overlap
    T_OVERLAP = args.t_overlap
    NUM_WORKERS = args.num_workers
    PIN_MEMORY = True
    LEARNING_RATE = args.lr
    DIMENSION = args.dimension
    PTH_DIR = args.pth_dir
    OUTPUT_DIR = args.results_dir
    FILL = args.fill
    print(f"PTH_DIR: {PTH_DIR}")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")
    print(f"MODEL_TYPE: {MODEL_TYPE}")

    train_dict = {
        'data_dir': DATA_DIR,
        'batch_size': BATCH_SIZE,
        'GPU': GPU,
        'model_type': MODEL_TYPE,
        'num_workers': NUM_WORKERS,
        'lr': LEARNING_RATE,
        'pth_dir': PTH_DIR,
        'output_dir': OUTPUT_DIR,
        'pin_memory': PIN_MEMORY,
        'down_ratio': DOWN_RATIO,
        'x_patch_size': X_Patch_SIZE,
        'y_patch_size': Y_Patch_SIZE,
        't_patch_size': T_Patch_SIZE,
        'x_overlap': X_OVERLAP,
        'y_overlap': Y_OVERLAP,
        't_overlap': T_OVERLAP,
        'fill': FILL,
    }

    tif2h5.main(DATA_DIR, X_Patch_SIZE, T_Patch_SIZE, X_OVERLAP, T_OVERLAP, down_ratio=DOWN_RATIO, dimension=DIMENSION, mode='run')
    running = run.running_class(train_dict)
    running.run(args)
