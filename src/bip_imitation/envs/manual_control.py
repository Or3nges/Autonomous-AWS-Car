import os
import threading
import time
from typing import Optional, Tuple, Union

import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import bip_imitation.envs

matplotlib.use("TkAgg")
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure

# Force headless mode
os.environ["SDL_VIDEODRIVER"] = "dummy"


class CarRacingHeadless:
    """
    Manual control interface for the Gymnasium CarRacing environment
    that works without requiring a display.

    This implementation uses matplotlib to display frames periodically,
    rather than trying to use pygame's built-in rendering.
    """

    def __init__(self):
        """Initialize the CarRacingHeadless without starting the environment."""
        self.env = None
        self.running = False
        self.thread = None
        self.action = np.array([0.0, 0.0])  # [steer, gas, brake]
        self.last_observation = None
        self.fps = 30
        self.display_interval = 0.1  # Update display every 0.1 seconds
        self.last_display_time = 0
        self.fig = None
        self.ax = None
        self.display_thread = None
        self.display_running = False

    def start_car(self, show_display=True) -> None:
        """
        Start the CarRacing environment in a separate thread.

        Args:
            show_display: Whether to show the game display using matplotlib
        """
        if self.running:
            print("Car is already running!")
            return

        try:
            # Always use rgb_array mode since we're handling display ourselves
            self.env = gym.make(
                "InternalStateCarRacing-v0", render_mode="rgb_array", continuous=True
            )
            self.last_observation, _ = self.env.reset()
            self.action = np.array([0.0, 0.0])  # [steer, gas, brake]
            self.running = True

            # Start the environment thread
            self.thread = threading.Thread(target=self._run_environment)
            self.thread.daemon = True  # Thread will close when main program exits
            self.thread.start()

            # Start display thread if requested
            if show_display:
                self.display_running = True
                self.display_thread = threading.Thread(target=self._display_loop)
                self.display_thread.daemon = True
                self.display_thread.start()

            print(
                "Car started! You can now control it with drive_forward(), drive_left(), etc."
            )

        except Exception as e:
            print(f"Failed to start CarRacing environment: {e}")
            if self.env:
                self.env.close()
                self.env = None

    def _display_loop(self):
        """Run a separate thread to display the game state periodically using matplotlib."""
        plt.ion()  # Interactive mode on
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.ax.set_title("CarRacing Display")
        self.ax.axis("off")
        img_display = self.ax.imshow(np.zeros((96, 96, 3), dtype=np.uint8))

        while self.display_running:
            if self.last_observation is not None:
                img_display.set_data(self.env.render())
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()
            time.sleep(1 / self.fps)  # Update display at 10 FPS

    def get_display_image(self):
        """
        Get the current observation as a matplotlib figure.
        Useful for displaying in notebooks.
        """
        if self.last_observation is None:
            return None

        fig = Figure(figsize=(8, 8))
        canvas = FigureCanvas(fig)
        ax = fig.subplots()
        ax.imshow(self.env.render())
        ax.set_title("CarRacing View")
        ax.axis("off")
        return fig

    def _run_environment(self) -> None:
        """Run the environment continuously in a separate thread."""
        frame_time = 1.0 / self.fps

        while self.running:
            start_time = time.time()

            try:
                # Take a step in the environment with the current action
                observation, reward, terminated, truncated, info = self.env.step(
                    self.action
                )
                self.last_observation = observation

                # Reset if the episode ended
                if terminated or truncated:
                    self.last_observation, _ = self.env.reset()

            except Exception as e:
                print(f"Error in environment thread: {e}")
                self.running = False
                break

            # Sleep to maintain the desired frame rate
            elapsed = time.time() - start_time
            sleep_time = max(0, frame_time - elapsed)
            time.sleep(sleep_time)

    def drive_forward(self) -> None:
        """Apply forward throttle with no steering."""
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        self.action = np.array([0.0, 0.8])  # [steer, gas, brake]
        print("Driving forward!")

    def break_car(self) -> None:
        """Apply brakes to slow down the car."""
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        self.action = np.array([0.0, -0.8])  # [steer, gas, brake]
        print("Braking!")

    def brake(self) -> None:
        """Alternative spelling for break_car()."""
        self.break_car()

    def drive_left(self) -> None:
        """Steer left with moderate throttle."""
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        self.action = np.array([-0.8, 0.5])  # [steer, gas, brake]
        print("Turning left!")

    def drive_right(self) -> None:
        """Steer right with moderate throttle."""
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        self.action = np.array([0.8, 0.5])  # [steer, gas, brake]
        print("Turning right!")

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
        amount = max(0.0, min(1.0, amount))
        self.action[1] = amount  # gas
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
        self.action[0] = amount
        print(f"Steering set to {amount:.2f}")

    def restart_race(self) -> None:
        """Reset the environment to start a new race."""
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return
        self.action = np.array([0.0, 0.0])  # [steer, gas, brake]
        self.last_observation, _ = self.env.reset()
        print("Race restarted!")

    def render(self) -> np.ndarray:
        """
        Render the current environment state as an RGB image.

        Returns:
            np.ndarray: The RGB image of the current state (96x96x3)
        """
        if not self.running or self.env is None:
            return np.zeros((96, 96, 3), dtype=np.uint8)
        return self.env.render()

    def get_image(self) -> np.ndarray:
        """
        Get the current observation image from the environment.

        Returns:
            np.ndarray: The RGB image of the current state (96x96x3)
        """
        if not self.running:
            print("Car is not running! Call start_car() first.")
            return None
        return self.render()

    def get_observation(self) -> Tuple[float]:
        """
        Get the current observation from the environment.

        Returns:
            offset: The offset of the car to the road
            angle_to_road: the angle the car has to the road currently
            angle_to_2m: the angle to the road 2m ahead
            angle_to_5m: the angle to the road 5m ahead
            angle_to_10m: the angle to the road 10m ahead
            angular_velocity: the cars angular velocity
            velocity: the cars velocity
        """
        offset = self.last_observation[0]
        angle_to_road = self.last_observation[1]
        angle_to_2m = self.last_observation[2]
        angle_to_5m = self.last_observation[3]
        angle_to_10m = self.last_observation[4]
        angular_velocity = self.last_observation[5]
        velocity = self.last_observation[6]

        return (
            offset,
            angle_to_road,
            angle_to_2m,
            angle_to_5m,
            angle_to_10m,
            angular_velocity,
            velocity,
        )

    def stop(self) -> None:
        """Stop the environment and close all resources."""
        if not self.running:
            print("Car is not already running.")
            return
        self.running = False
        self.display_running = False

        if self.thread:
            self.thread.join(timeout=1.0)
        if self.display_thread:
            self.display_thread.join(timeout=1.0)
        if self.env:
            self.env.close()

        # Close matplotlib display
        if self.fig is not None:
            plt.close(self.fig)

        print("Car stopped and environment closed.")


# Create global instance for easy import
car = CarRacingHeadless()


# Expose the functions at the module level for easier use by beginners
def start_car(show_display=True):
    car.start_car(show_display)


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


def get_image():
    return car.get_image()


def get_display_image():
    return car.get_display_image()


def stop():
    car.stop()


def get_observation():
    return car.get_observation()
