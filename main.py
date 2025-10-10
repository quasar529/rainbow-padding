import torch
import numpy as np
import argparse
import random
from method import train


def fix_random_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--mode", choices=["data"], default="data")
    parser.add_argument("--save_interval", type=int, default=1)
    parser.add_argument("--model_type", type=str, default="llada_base")
    parser.add_argument("--method", type=str, default="sft")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pad_num", type=int, default=0
    )  # if cycle == 0 -> Just EOT / cycle == 2 -> "EOT + Pad0 + Pad1"
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument(
        "--resume_dir",
        type=str,
        default=None,
        help="folder that contains adapter_config.json, adapter_model.safetensors, training_state.pt",
    )
    return parser.parse_args()


def model_name_from_model_type(model_type):
    if model_type == "llada_base":
        return "GSAI-ML/LLaDA-8B-Base"
    elif model_type == "llada_instruct":
        return "GSAI-ML/LLaDA-8B-Instruct"
    elif model_type == "dream_base":
        return "Dream-org/Dream-v0-Base-7B"
    elif model_type == "dream_instruct":
        return "Dream-org/Dream-v0-Instruct-7B"
    else:
        raise NotImplementedError


def main(args):
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Mode: {args.mode}")
    print(f"Save Interval: {args.save_interval}")
    print(f"Model Type: {args.model_type}")
    print(f"Method: {args.method}")
    print(f"Seed: {args.seed}")

    # save results
    train(args.method, args)


if __name__ == "__main__":
    args = parse_args()
    args.model_name = model_name_from_model_type(args.model_type)
    fix_random_seed(args.seed)

    main(args)
