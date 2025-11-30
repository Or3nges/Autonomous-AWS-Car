#!/usr/bin/env python3
"""
Yellow Line Following Car Racing Solution

This script implements a car that follows yellow dotted lines on a race track.
It combines computer vision for line detection with the car racing environment
to automatically navigate the track by staying centered on the yellow lines.

Uses the same packages and structure as other examples in this project.
"""

import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional

# Import the car racing control functions
from bip_imitation.envs.manual_control import (
    start_car,
    throttle,
    steer,
    get_observation,
    get_image,
    restart_race,
    stop,
    brake
)


class YellowLineFollower:
    """
    A car racing agent that follows yellow dotted lines using computer vision
    and the car's internal sensors.
    """
    
    def __init__(self, base_speed: float = 0.4, debug: bool = False):
        """
        Initialize the yellow line follower.
        
        Args:
            base_speed: Base throttle speed (0.0 to 1.0)
            debug: Whether to show debug information and images
        """
        self.base_speed = base_speed
        self.debug = debug
        self.running = False
        
        # PID controller parameters for steering
        self.kp = 0.008  # Proportional gain
        self.ki = 0.0001  # Integral gain  
        self.kd = 0.002  # Derivative gain
        
        # PID state variables
        self.prev_error = 0.0
        self.integral = 0.0
        
        # Line detection parameters
        self.yellow_lower = np.array([20, 100, 100])  # HSV lower bound for yellow
        self.yellow_upper = np.array([30, 255, 255])  # HSV upper bound for yellow
        
        print("Yellow Line Follower initialized!")
        print(f"Base speed: {base_speed}")
        print(f"Debug mode: {debug}")

    def detect_yellow_line(self, frame: np.ndarray) -> Tuple[Optional[int], np.ndarray]:
        """
        Detect yellow lines in the given frame using computer vision.
        
        Args:
            frame: RGB image from the car's camera
            
        Returns:
            Tuple of (center_x_position, mask) where center_x_position is None if no line found
        """
        if frame is None:
            return None, np.zeros((96, 96), dtype=np.uint8)
        
        # Convert RGB to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        
        # Create mask for yellow color
        mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)
        
        # Focus on the lower portion of the image (where the road is)
        height = mask.shape[0]
        roi_mask = mask[int(height * 0.6):, :]  # Bottom 40% of image
        
        # Use morphological operations to clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel)
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel)
        
        # Find moments to calculate center of yellow line
        moments = cv2.moments(roi_mask)
        
        if moments["m00"] > 500:  # Minimum area threshold
            cx = int(moments["m10"] / moments["m00"])
            return cx, mask
        
        return None, mask

    def calculate_steering_from_vision(self, frame: np.ndarray) -> float:
        """
        Calculate steering input based on computer vision line detection.
        
        Args:
            frame: RGB image from car's camera
            
        Returns:
            Steering value between -1.0 (left) and 1.0 (right)
        """
        if frame is None:
            return 0.0
            
        cx, mask = self.detect_yellow_line(frame)
        
        if cx is None:
            # No line detected, slight steering adjustment
            return 0.0
        
        # Calculate error from center
        frame_center = frame.shape[1] // 2
        error = cx - frame_center
        
        # Normalize error to steering range
        max_error = frame.shape[1] // 2
        normalized_error = error / max_error
        
        # Apply PID control
        self.integral += normalized_error
        derivative = normalized_error - self.prev_error
        
        steering = (self.kp * normalized_error + 
                   self.ki * self.integral + 
                   self.kd * derivative)
        
        self.prev_error = normalized_error
        
        # Clamp steering to valid range
        steering = max(-1.0, min(1.0, steering))
        
        if self.debug:
            print(f"Vision - Center X: {cx}, Error: {error:.2f}, Steering: {steering:.3f}")
        
        return steering

    def calculate_steering_from_sensors(self, obs: Tuple[float]) -> float:
        """
        Calculate steering input based on car's internal sensors.
        
        Args:
            obs: Observation tuple from get_observation()
            
        Returns:
            Steering value between -1.0 (left) and 1.0 (right)
        """
        if obs is None or len(obs) < 7:
            return 0.0
            
        offset, angle_to_road, angle_to_2m, angle_to_5m, angle_to_10m, angular_velocity, velocity = obs
        
        # Combine offset and angle information for steering decision
        # Offset tells us how far we are from center of road
        # Angles tell us the direction of upcoming curves
        
        # Primary steering based on offset (keep centered)
        offset_steering = -offset * 0.3
        
        # Predictive steering based on upcoming road angles
        predictive_steering = (angle_to_2m * 0.4 + 
                             angle_to_5m * 0.3 + 
                             angle_to_10m * 0.2)
        
        # Current angle correction
        angle_steering = -angle_to_road * 0.5
        
        # Combine all steering inputs
        total_steering = offset_steering + predictive_steering + angle_steering
        
        # Clamp to valid range
        total_steering = max(-1.0, min(1.0, total_steering))
        
        if self.debug:
            print(f"Sensors - Offset: {offset:.3f}, Angle: {angle_to_road:.3f}, "
                  f"Future angles: [{angle_to_2m:.2f}, {angle_to_5m:.2f}, {angle_to_10m:.2f}], "
                  f"Steering: {total_steering:.3f}")
        
        return total_steering

    def calculate_speed(self, obs: Tuple[float], steering_magnitude: float) -> float:
        """
        Calculate appropriate speed based on current conditions.
        
        Args:
            obs: Observation tuple from get_observation()
            steering_magnitude: Absolute value of current steering input
            
        Returns:
            Throttle value between 0.0 and 1.0
        """
        if obs is None or len(obs) < 7:
            return self.base_speed
            
        offset, angle_to_road, angle_to_2m, angle_to_5m, angle_to_10m, angular_velocity, velocity = obs
        
        # Reduce speed for sharp turns
        upcoming_turn_magnitude = abs(angle_to_2m) + abs(angle_to_5m)
        
        # Speed reduction factors
        turn_factor = max(0.5, 1.0 - upcoming_turn_magnitude * 0.5)
        steering_factor = max(0.7, 1.0 - steering_magnitude * 0.3)
        
        # Calculate final speed
        target_speed = self.base_speed * turn_factor * steering_factor
        
        return max(0.1, min(1.0, target_speed))

    def run_step(self) -> bool:
        """
        Execute one step of the line following algorithm.
        
        Returns:
            True if step was successful, False if should stop
        """
        try:
            # Get sensor data
            obs = get_observation()
            
            # Get camera image
            frame = get_image()
            
            if obs is None:
                print("Warning: No observation data available")
                return False
            
            # Calculate steering from both vision and sensors
            vision_steering = self.calculate_steering_from_vision(frame)
            sensor_steering = self.calculate_steering_from_sensors(obs)
            
            # Combine vision and sensor steering (weighted average)
            # Give more weight to vision when line is detected, otherwise rely on sensors
            if frame is not None:
                combined_steering = 0.7 * vision_steering + 0.3 * sensor_steering
            else:
                combined_steering = sensor_steering
            
            # Calculate appropriate speed
            steering_magnitude = abs(combined_steering)
            target_speed = self.calculate_speed(obs, steering_magnitude)
            
            # Apply controls
            steer(combined_steering)
            throttle(target_speed)
            
            if self.debug:
                offset, angle_to_road, _, _, _, _, velocity = obs
                print(f"Combined - Steering: {combined_steering:.3f}, Speed: {target_speed:.3f}, "
                      f"Velocity: {velocity:.2f}, Offset: {offset:.3f}")
            
            return True
            
        except Exception as e:
            print(f"Error in run_step: {e}")
            return False

    def start_following(self, duration: float = 60.0):
        """
        Start the yellow line following behavior.
        
        Args:
            duration: How long to run in seconds (0 for infinite)
        """
        print(f"Starting yellow line following for {duration} seconds...")
        print("Press Ctrl+C to stop early")
        
        self.running = True
        start_time = time.time()
        step_count = 0
        
        try:
            while self.running:
                # Check time limit
                if duration > 0 and (time.time() - start_time) > duration:
                    print(f"Completed {duration} second run!")
                    break
                
                # Execute one step
                success = self.run_step()
                if not success:
                    print("Step failed, stopping...")
                    break
                
                step_count += 1
                
                # Small delay to prevent overwhelming the system
                time.sleep(0.05)  # 20 FPS
                
                # Progress update every 200 steps (about 10 seconds)
                if step_count % 200 == 0:
                    elapsed = time.time() - start_time
                    print(f"Running for {elapsed:.1f}s, completed {step_count} steps")
        
        except KeyboardInterrupt:
            print("\nStopped by user")
        
        finally:
            self.running = False
            # Gentle stop
            throttle(0.0)
            steer(0.0)
            time.sleep(0.5)
            print(f"Finished after {step_count} steps")


def main():
    """
    Main function demonstrating the yellow line follower.
    """
    print("=== Yellow Line Following Car Racing Demo ===")
    print("This demo shows a car following yellow dotted lines using computer vision")
    print("and sensor data from the racing environment.")
    print()
    
    # Start the car racing environment
    print("Starting car racing environment...")
    start_car(show_display=True)  # Show the visual display
    time.sleep(2)  # Give environment time to initialize
    
    # Create the line follower
    follower = YellowLineFollower(base_speed=0.4, debug=True)
    
    try:
        # Run the line following algorithm
        follower.start_following(duration=30.0)  # Run for 30 seconds
        
    except Exception as e:
        print(f"Error during execution: {e}")
    
    finally:
        # Clean shutdown
        print("Stopping car racing environment...")
        stop()
        print("Demo completed!")


if __name__ == "__main__":
    main()
