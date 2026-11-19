# Entry point for IRIS training and reconstruction.

from argparse import ArgumentParser
from demo_train_pipeline import goTraining
from demo_test_pipeline import goTesting
from utils import json2args
import os
import torch


def print_mode(mode):
    print(f"Running in {mode} mode")


def validate_path(path):
    if not path or not os.path.exists(path):
        raise ValueError(f"Invalid path: {path}")


# Select the requested train or test workflow from the JSON settings.
def main(config_path="./params.json", test_path=None):
    try:
        args = json2args(config_path)
        if args.mode == "train":
            print_mode("Training")
            goTraining(args)
        elif args.mode == "test":
            args.test_path = test_path
            validate_path(args.test_path)
            print_mode("Testing")
            goTesting(args)
        else:
            raise ValueError(f"Invalid mode: {args.mode}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
    except ValueError as e:
        print(f"Error: {e}")
    except AssertionError as e:
        print(f"Error: {e}")


if __name__ == '__main__':
    main(config_path="/data/root/AngXuan/1-VolSR_Spatial/20251223/pth_IRIS_8x_202611112327/config.json",
         test_path="/data/root/AngXuan/Data/Resolution/downsampled_y_8")
