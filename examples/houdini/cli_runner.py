# cli_runner.py
# Unified CLI tool to collect, convert, train, evaluate, and deploy

import argparse
import subprocess
import sys
import os

ACTIONS = ["drive", "convert", "train", "finetune", "evaluate", "deploy"]

HELP_TEXT = """
CLI Runner - Robot Car Imitation Pipeline

Available actions:
  drive     - Start manual/autopilot driving and log data
  convert   - Convert buffer to imitation CSV
  train     - Train model from CSV (offline IQLearn)
  finetune  - Fine-tune trained model using RL
  evaluate  - Run trained model and record video
  deploy    - Deploy trained model in real time

Example:
  python cli_runner.py drive
  python cli_runner.py train --csv real_car_data.csv
"""

def run_script(script_name, args=[]):
    print(f"\n🚀 Running {script_name} {' '.join(args)}\n")
    subprocess.run([sys.executable, script_name] + args)

def main():
    parser = argparse.ArgumentParser(description="CLI controller for robot car pipeline")
    parser.add_argument("action", type=str, choices=ACTIONS, help="Action to perform")
    parser.add_argument("--csv", type=str, default="real_car_data.csv", help="Path to CSV")
    parser.add_argument("--model", type=str, default="real_car_model.pth", help="Model path")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes")
    parser.add_argument("--record", action="store_true", help="Save evaluation videos")
    args = parser.parse_args()

    if args.action == "drive":
        run_script("auto_pilot_control.py")
    elif args.action == "convert":
        from convert_buffer_to_csv import convert_buffer_to_csv
        from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper
        print("\n📦 Converting buffer using RecorderWrapper...")
        # assumes 'env' exists in control script
        env = RecorderWrapper(None, 10000)
        env.load_buffer("deepracer")
        convert_buffer_to_csv(env, output_csv=args.csv)
    elif args.action == "train":
        run_script("train_and_collect.py", ["--save_dataset_path", args.csv, "--model_save_path", args.model])
    elif args.action == "finetune":
        run_script("fine_tune_rl.py")
    elif args.action == "evaluate":
        cmd = ["--model_path", args.model, "--episodes", str(args.episodes)]
        if args.record: cmd.append("--record")
        run_script("evaluate_model.py", cmd)
    elif args.action == "deploy":
        run_script("deploy_model.py")
    else:
        print(HELP_TEXT)

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(HELP_TEXT)
    else:
        main()
