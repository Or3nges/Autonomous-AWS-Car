import time
from typing import Optional, Tuple, Union

import gymnasium as gym
import numpy as np
from imitation_gym_wrappers.remote_gym_wrapper import GymClient


class CarRacingControl:
    """
    Manual control interface for the DeepRacer environment.

    This class provides simple functions for students to control a car in the
    DeepRacer environment.
    """

    def __init__(self, default_throttle=0.5):
        """Initialize the CarRacingControl without starting the environment."""
        self.env = None
        self.running = False
        self.action = np.array([0.0, 0.0])  # [steer, gas, brake]
        self.last_observation = None
        self.render_mode = "rgb_array"
        self.default_throttle = default_throttle

    def start_car(self, num, ip=None, adapter=None) -> None:
        """
        Start the CarRacing environment in a separate thread.
        """
        if self.running:
            print("Car is already running!")
            return

        num = 1
        self.env = GymClient(f"deepracer-0{num}.dis.lab", 7340, adapter=adapter, ip=ip)
        self.last_observation, _ = self.env.reset()
        self.action = np.array([0.0, 0.0])
        self.running = True

        print(
            "Car started! You can now control it with drive_forward(), drive_left(), etc."
        )

    def drive_forward(self) -> None:
        """Apply forward throttle with no steering."""
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        self.action = np.array([self.default_throttle, 0.0])  # [steer, gas, brake]
        observation, reward, terminated, truncated, info = self.env.step(self.action)
        self.last_observation = observation
        print("Driving forward!")

    def break_car(self) -> None:
        """Apply brakes to slow down the car."""
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        self.action = np.array([-0.2, 0.0])
        observation, reward, terminated, truncated, info = self.env.step(self.action)
        self.last_observation = observation
        time.sleep(0.5)
        self.action = np.array([0.0, 0.0])
        observation, reward, terminated, truncated, info = self.env.step(self.action)
        self.last_observation = observation
        print("Braking!")
        if terminated or truncated:
            input("Drove off the track, please reset me!")
            self.last_observation, _ = self.env.reset()

    def brake(self) -> None:
        """Alternative spelling for break_car()."""
        self.break_car()

    def drive_left(self) -> None:
        """Steer left with moderate throttle."""
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        self.action = np.array([self.default_throttle, 1.0])  # [steer, gas, brake]
        observation, reward, terminated, truncated, info = self.env.step(self.action)
        self.last_observation = observation
        print("Turning left!")
        if terminated or truncated:
            input("Drove off the track, please reset me!")
            self.last_observation, _ = self.env.reset()

    def drive_right(self) -> None:
        """Steer right with moderate throttle."""
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        self.action = np.array([self.default_throttle, -1.0])  # [steer, gas, brake]
        observation, reward, terminated, truncated, info = self.env.step(self.action)
        self.last_observation = observation
        print("Turning right!")
        if terminated or truncated:
            input("Drove off the track, please reset me!")
            self.last_observation, _ = self.env.reset()

    def throttle(self, amount: float) -> None:
        """
        Set the throttle to a specific value.

        Args:
            amount: Throttle value between 0.0 (no throttle) and 1.0 (full throttle)
        """
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        # Ensure the throttle is within valid bounds
        amount = max(-1.0, min(1.0, amount))
        self.action[0] = amount  # gas
        print(f"Throttle set to {amount:.2f}")

    def steer(self, amount: float) -> None:
        """
        Set the steering to a specific value.

        Args:
            amount: Steering value between -1.0 (full left) and 1.0 (full right)
        """
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        # Ensure the steering is within valid bounds
        amount = max(-1.0, min(1.0, amount))
        self.action[1] = amount
        print(f"Steering set to {amount:.2f}")

    def apply_action(self) -> None:
        """
        Apply an action previously set by `throttle` or `steer`.
        """
        observation, reward, terminated, truncated, info = self.env.step(self.action)
        self.last_observation = observation
        print(f"Applied action {self.action}")
        if terminated or truncated:
            input("Drove off the track, please reset me!")
            self.last_observation, _ = self.env.reset()

    def restart_race(self) -> None:
        """Reset the environment to start a new race."""
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        self.action = np.array([0.0, 0.0])  # [steer, gas, brake]
        if self.env:
            self.last_observation, _ = self.env.reset()
        print("Race restarted!")

    def stop(self) -> None:
        """Stop the environment and close all resources."""
        if not self.running:
            print("Car is not already running.")
            return
        self.running = False
        if self.env:
            self.env.close()
        print("Car stopped and environment closed.")

    def get_observation(self) -> np.array:
        return self.last_observation

    def get_image(self) -> np.array:
        return self.env.render()


# Create global instance for easy import
car = CarRacingControl()


# Expose the functions at the module level
def start_car(num, adapter=None, ip=None):
    assert adapter or ip, "You have to give your ip adress!"
    car.start_car(num, adapter=adapter, ip=ip)


def drive_forward():
    car.drive_forward()


def break_car():
    car.break_car()


def brake():
    car.brake()


def drive_left():
    car.drive_left()


def drive_right():
    car.drive_right()


def throttle(amount):
    car.throttle(amount)


def steer(amount):
    car.steer(amount)


def restart_race():
    car.restart_race()


def stop():
    car.stop()


def get_observation():
    return car.get_observation()


def get_image():
    return car.get_image()


def apply_action():
    car.apply_action()
