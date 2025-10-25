#!/usr/bin/env python3
"""
Evaluation Runner Script
Handles .hydra directory setup and runs evaluations smoothly
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def setup_hydra_symlink(checkpoint_path, train_folder):
    """Create symlink for .hydra directory if needed"""
    checkpoint_dir = Path(checkpoint_path).parent
    hydra_source = Path(train_folder) / ".hydra"
    hydra_target = checkpoint_dir / ".hydra"
    
    if hydra_source.exists() and not hydra_target.exists():
        print(f"Creating .hydra symlink: {hydra_target} -> {hydra_source}")
        os.symlink(hydra_source, hydra_target)
        return True
    return False

def run_calvin_evaluation(config_name="eval_calvin_current", device=0, sequences=100):
    """Run Calvin model evaluation"""
    print(f"Running Calvin evaluation with {sequences} sequences on GPU {device}")
    
    # Set environment variables
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    
    # Run evaluation
    cmd = [
        "/homeL/1sliu/miniconda3/bin/conda", "run", "-n", "flower_cal",
        "python", "flower/evaluation/flower_evaluate.py",
        "--config-name", config_name
    ]
    
    log_file = f"flower/logs/evaluation/calvin/calvin_eval_{sequences}seq_gpu{device}.log"
    
    with open(log_file, "w") as f:
        result = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd="/homeL/1sliu/dataHDD/1sliu/flower_vla_calvin")
    
    return result.returncode == 0, log_file

def run_libero_evaluation(config_name="eval_libero_current", device=1, sequences=50):
    """Run Libero model evaluation"""
    print(f"Running Libero evaluation with {sequences} sequences on GPU {device}")
    
    # Set environment variables
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    
    # Run evaluation
    cmd = [
        "/homeL/1sliu/miniconda3/bin/conda", "run", "-n", "flower_cal",
        "python", "flower/evaluation/flower_eval_libero.py",
        "--config-name", config_name
    ]
    
    log_file = f"flower/logs/evaluation/libero/libero_eval_{sequences}seq_gpu{device}.log"
    
    with open(log_file, "w") as f:
        result = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd="/homeL/1sliu/dataHDD/1sliu/flower_vla_calvin")
    
    return result.returncode == 0, log_file

def main():
    parser = argparse.ArgumentParser(description="Run model evaluations")
    parser.add_argument("--model", choices=["calvin", "libero", "both"], default="both", help="Which model to evaluate")
    parser.add_argument("--calvin-gpu", type=int, default=0, help="GPU for Calvin evaluation")
    parser.add_argument("--libero-gpu", type=int, default=1, help="GPU for Libero evaluation")
    parser.add_argument("--calvin-sequences", type=int, default=100, help="Number of sequences for Calvin")
    parser.add_argument("--libero-sequences", type=int, default=50, help="Number of sequences for Libero")
    parser.add_argument("--background", action="store_true", help="Run in background")
    
    args = parser.parse_args()
    
    results = []
    
    if args.model in ["calvin", "both"]:
        success, log_file = run_calvin_evaluation(
            device=args.calvin_gpu, 
            sequences=args.calvin_sequences
        )
        results.append(("Calvin", success, log_file))
    
    if args.model in ["libero", "both"]:
        success, log_file = run_libero_evaluation(
            device=args.libero_gpu, 
            sequences=args.libero_sequences
        )
        results.append(("Libero", success, log_file))
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    for model, success, log_file in results:
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{model}: {status}")
        print(f"  Log: {log_file}")
    print("="*50)

if __name__ == "__main__":
    main()
