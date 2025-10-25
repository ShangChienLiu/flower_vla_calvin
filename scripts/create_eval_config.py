#!/usr/bin/env python3
"""
Create Evaluation Configuration Script
Easily create new evaluation configs by replacing paths in templates
"""

import argparse
import os
from pathlib import Path

def create_calvin_config(train_folder, checkpoint, output_name, device=0, sequences=100):
    """Create a new Calvin evaluation config"""
    template_path = Path("conf/eval_calvin_new.yaml")
    output_path = Path(f"conf/eval_calvin_{output_name}.yaml")
    
    if not template_path.exists():
        print(f"Template not found: {template_path}")
        return False
    
    with open(template_path, "r") as f:
        content = f.read()
    
    # Replace placeholders
    content = content.replace("{TRAIN_FOLDER}", train_folder)
    content = content.replace("{CHECKPOINT}", checkpoint)
    content = content.replace("device: 0", f"device: {device}")
    content = content.replace("num_sequences: 100", f"num_sequences: {sequences}")
    
    with open(output_path, "w") as f:
        f.write(content)
    
    print(f"Created Calvin evaluation config: {output_path}")
    return True

def create_libero_config(train_folder, checkpoint, output_name, device=1, sequences=50):
    """Create a new Libero evaluation config"""
    template_path = Path("conf/eval_libero_new.yaml")
    output_path = Path(f"conf/eval_libero_{output_name}.yaml")
    
    if not template_path.exists():
        print(f"Template not found: {template_path}")
        return False
    
    with open(template_path, "r") as f:
        content = f.read()
    
    # Replace placeholders
    content = content.replace("{TRAIN_FOLDER}", train_folder)
    content = content.replace("{CHECKPOINT}", checkpoint)
    content = content.replace("device: 1", f"device: {device}")
    content = content.replace("num_sequences: 50", f"num_sequences: {sequences}")
    
    with open(output_path, "w") as f:
        f.write(content)
    
    print(f"Created Libero evaluation config: {output_path}")
    return True

def main():
    parser = argparse.ArgumentParser(description="Create evaluation configurations")
    parser.add_argument("--model", choices=["calvin", "libero"], required=True, help="Model type")
    parser.add_argument("--train-folder", required=True, help="Path to training folder")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file")
    parser.add_argument("--name", required=True, help="Output config name (e.g., 'my_model')")
    parser.add_argument("--device", type=int, default=None, help="GPU device (0 or 1)")
    parser.add_argument("--sequences", type=int, default=None, help="Number of sequences")
    
    args = parser.parse_args()
    
    # Set defaults based on model type
    if args.device is None:
        args.device = 0 if args.model == "calvin" else 1
    if args.sequences is None:
        args.sequences = 100 if args.model == "calvin" else 50
    
    # Change to project directory
    os.chdir("/homeL/1sliu/dataHDD/1sliu/flower_vla_calvin")
    
    if args.model == "calvin":
        success = create_calvin_config(
            args.train_folder, args.checkpoint, args.name, 
            args.device, args.sequences
        )
    else:
        success = create_libero_config(
            args.train_folder, args.checkpoint, args.name, 
            args.device, args.sequences
        )
    
    if success:
        print(f"\nTo run evaluation:")
        if args.model == "calvin":
            print(f"python scripts/run_evaluation.py --model calvin --calvin-gpu {args.device}")
        else:
            print(f"python scripts/run_evaluation.py --model libero --libero-gpu {args.device}")

if __name__ == "__main__":
    main()
