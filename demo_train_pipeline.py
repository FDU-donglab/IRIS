# Prepare paired training data and launch model optimization.

import train
import tif2h5
import utils

def goTraining(args):
    DATA_DIR = args.train_folder
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    GPU = args.gpu_ids
    MODEL_TYPE = args.upsampling_strategy
    DOWN_RATIO = args.down_ratio
    X_Patch_SIZE = args.x_patch_size
    Y_Patch_SIZE = args.y_patch_size
    T_Patch_SIZE = args.t_patch_size
    X_OVERLAP = args.x_overlap
    Y_OVERLAP = args.y_overlap
    T_OVERLAP = args.t_overlap
    NUM_WORKERS = args.num_workers
    PIN_MEMORY = args.pin_memory
    LEARNING_RATE = args.lr
    WEIGHT_PTH = './pth'
    DIMENSION = args.dimension
    FILL = args.fill

    train_dict = {
        'data_dir': DATA_DIR,
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'GPU': GPU,
        'model_type': MODEL_TYPE,
        'num_workers': NUM_WORKERS,
        'lr': LEARNING_RATE,
        'weight_pth': WEIGHT_PTH,
        'pin_memory': PIN_MEMORY,
        'down_ratio': DOWN_RATIO,
        'x_patch_size': X_Patch_SIZE,
        'y_patch_size': Y_Patch_SIZE,
        't_patch_size': T_Patch_SIZE,
        'x_overlap': X_OVERLAP,
        'y_overlap': Y_OVERLAP,
        't_overlap': T_OVERLAP,
        'dimension': DIMENSION,
        'fill': FILL,
    }
    train_subset, val_subset = utils.split_train_val(DATA_DIR, train_ratio=0.8)
    tif2h5.run(DATA_DIR+'/target', patch_size=(T_Patch_SIZE, X_Patch_SIZE, Y_Patch_SIZE), overlap=(T_OVERLAP, X_OVERLAP, Y_OVERLAP), train_frames=500, train_ratio=0.8)
    tif2h5.run(DATA_DIR+'/input', patch_size=(T_Patch_SIZE, int(X_Patch_SIZE), int(Y_Patch_SIZE)), overlap=(T_OVERLAP, X_OVERLAP, Y_OVERLAP), down_ratio=DOWN_RATIO, train_frames=500, train_ratio=0.8, dimension=DIMENSION)
    training = train.training_class(train_dict)
    training.run(args)
