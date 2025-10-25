#!/usr/bin/env python3
"""
Simple Evaluation Script
Easy to use evaluation runner with proper error handling
"""

import os
import sys
import subprocess
import argparse
import time
from pathlib import Path

def run_evaluation(model_type, device, sequences, num_videos=None, log_io=False, background=False):
    """Run evaluation for specified model"""
    
    if model_type == "calvin":
        config = "eval_calvin_working"
        script = "flower/evaluation/flower_evaluate.py"
        log_dir = "flower/logs/evaluation/calvin"
    else:
        config = "eval_libero_working"
        script = "flower/evaluation/flower_eval_libero.py"
        log_dir = "flower/logs/evaluation/libero"
    
    # Create log directory
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    # Set up command
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = f"{log_dir}/{model_type}_eval_{sequences}seq_gpu{device}_{timestamp}.log"
    
    cmd = [
        "/homeL/1sliu/miniconda3/bin/conda", "run", "-n", "flower_cal",
        "python", script, "--config-name", config
    ]
    overrides = []
    if sequences is not None:
        overrides.append(f"num_sequences={sequences}")
    if num_videos is not None:
        overrides.append(f"num_videos={num_videos}")
    if log_io:
        overrides.append("log_io=True")
    if overrides:
        cmd.extend(overrides)
    
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    
    print(f"Running {model_type} evaluation:")
    print(f"  GPU: {device}")
    print(f"  Sequences: {sequences}")
    if num_videos is not None:
        print(f"  Videos recorded: {num_videos}")
    print(f"  Log: {log_file}")
    print(f"  Background: {background}")
    if log_io:
        print("  Logging detailed observation/action summaries.")
    
    if background:
        # Run in background
        with open(log_file, "w") as f:
            process = subprocess.Popen(
                cmd, 
                env=env, 
                stdout=f, 
                stderr=subprocess.STDOUT, 
                cwd="/homeL/1sliu/dataHDD/1sliu/flower_vla_calvin"
            )
        print(f"Started in background with PID: {process.pid}")
        return True, log_file, process.pid
    else:
        # Run and wait
        print("Starting evaluation...")
        with open(log_file, "w") as f:
            result = subprocess.run(
                cmd, 
                env=env, 
                stdout=f, 
                stderr=subprocess.STDOUT, 
                cwd="/homeL/1sliu/dataHDD/1sliu/flower_vla_calvin"
            )
        
        success = result.returncode == 0
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"Evaluation completed: {status}")
        return success, log_file

def main():
    parser = argparse.ArgumentParser(description="Simple model evaluation runner")
    parser.add_argument("model", choices=["calvin", "libero"], help="Model to evaluate")
    parser.add_argument("--device", type=int, default=None, help="GPU device (0 or 1)")
    parser.add_argument("--sequences", type=int, default=None, help="Number of sequences")
    parser.add_argument("--videos", type=int, default=None, help="Number of sequences to record to video")
    parser.add_argument("--log-io", action="store_true", help="Log observation/action summaries each step")
    parser.add_argument("--background", action="store_true", help="Run in background")
    
    args = parser.parse_args()
    
    # Set defaults
    if args.device is None:
        args.device = 0 if args.model == "calvin" else 1
    if args.sequences is None:
        args.sequences = 100 if args.model == "calvin" else 50
    
    result = run_evaluation(
        model_type=args.model,
        device=args.device,
        sequences=args.sequences,
        num_videos=args.videos,
        log_io=args.log_io,
        background=args.background,
    )
    
    if args.background:
        success, log_file, pid = result
        print(f"Started in background with PID: {pid}")
    else:
        success, log_file = result
    
    print(f"\nLog file: {log_file}")
    if not args.background:
        print(f"Status: {'SUCCESS' if success else 'FAILED'}")
        if not success:
            print("Check the log file for error details.")

if __name__ == "__main__":
    main()
