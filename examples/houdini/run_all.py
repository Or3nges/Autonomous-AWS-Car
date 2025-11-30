# run_all.py
import subprocess
import time

def run(script, args=[]):
    print(f"\n🚀 Running {script} {' '.join(args)}")
    subprocess.run(["python", script] + args)

def main():
    print("📦 Starting full robot car training pipeline...")

    # 1. Drive and collect data (manual/autopilot)
    run("auto_pilot_control.py")  # user exits manually

    # 2. Convert buffer to CSV
    print("\n📄 Converting buffer to CSV...")
    from convert_buffer_to_csv import convert_buffer_to_csv
    from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper
    env = RecorderWrapper(None, 10000)
    env.load_buffer("deepracer")
    convert_buffer_to_csv(env, output_csv="real_car_data.csv")

    # 3. Train using imitation learning
    run("train_and_collect.py", ["--save_dataset_path", "real_car_data.csv", "--model_save_path", "real_car_model.pth"])

    # 4. Fine-tune with online RL
    run("fine_tune_rl.py")

    # 5. Evaluate
    run("evaluate_model.py")

    # 6. Deploy to robot
    run("deploy_model.py")

    print("\n✅ Full pipeline completed successfully!")

if __name__ == "__main__":
    main()
