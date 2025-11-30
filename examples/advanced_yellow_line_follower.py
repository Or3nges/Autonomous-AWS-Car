#!/usr/bin/env python3
"""
Advanced Yellow Line Follower with Sensor Fusion

This advanced example combines computer vision (camera) with the car's internal
sensors (offset, angles, velocity) to create a robust line following system.
It demonstrates sensor fusion and more sophisticated control algorithms.
"""

import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, List

# Import the car racing functions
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


class AdvancedLineFollower:
    """
    Advanced line follower that combines computer vision with sensor data.
    """
    
    def __init__(self, debug: bool = True):
        """
        Initialize the advanced line follower.
        
        Args:
            debug: Whether to print debug information
        """
        self.debug = debug
        
        # PID Controller parameters
        self.kp_vision = 0.6   # Proportional gain for vision
        self.ki_vision = 0.01  # Integral gain for vision  
        self.kd_vision = 0.1   # Derivative gain for vision
        
        self.kp_sensor = 0.8   # Proportional gain for sensors
        self.ki_sensor = 0.02  # Integral gain for sensors
        self.kd_sensor = 0.15  # Derivative gain for sensors
        
        # PID state variables
        self.prev_vision_error = 0.0
        self.prev_sensor_error = 0.0
        self.vision_integral = 0.0
        self.sensor_integral = 0.0
        
        # Speed control parameters
        self.base_speed = 0.4
        self.min_speed = 0.15
        self.max_speed = 0.7
        
        # Line detection parameters  
        self.yellow_lower = np.array([15, 80, 80])   # More permissive yellow detection
        self.yellow_upper = np.array([35, 255, 255])
        
        # Moving average for smoothing
        self.steering_history: List[float] = []
        self.history_length = 5
        
        print("Advanced Line Follower initialized!")

    def detect_yellow_line_advanced(self, frame: np.ndarray) -> Tuple[Optional[float], Optional[float], np.ndarray]:
        """
        Advanced yellow line detection with multiple techniques.
        
        Args:
            frame: RGB image from camera
            
        Returns:
            Tuple of (line_center, line_angle, processed_mask)
        """
        if frame is None:
            return None, None, np.zeros((96, 96), dtype=np.uint8)
        
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        
        # Create yellow mask
        mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)
        
        # Advanced preprocessing
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Focus on road area (bottom 40% of image)
        height, width = mask.shape
        roi_start = int(height * 0.6)
        roi_mask = mask[roi_start:, :]
        
        # Try to find line center using moments
        moments = cv2.moments(roi_mask)
        
        line_center = None
        line_angle = None
        
        if moments["m00"] > 200:  # Sufficient yellow pixels
            # Calculate center
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"]) + roi_start
            line_center = cx
            
            # Try to estimate line angle using contours
            contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Find largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                
                if len(largest_contour) >= 5:  # Need at least 5 points to fit ellipse
                    # Fit ellipse to estimate line direction
                    ellipse = cv2.fitEllipse(largest_contour)
                    line_angle = ellipse[2]  # Angle of ellipse
        
        return line_center, line_angle, mask

    def calculate_vision_steering(self, frame: np.ndarray) -> Tuple[float, bool]:
        """
        Calculate steering based on computer vision.
        
        Args:
            frame: RGB image from camera
            
        Returns:
            Tuple of (steering_value, line_detected)
        """
        line_center, line_angle, mask = self.detect_yellow_line_advanced(frame)
        
        if line_center is None:
            return 0.0, False
        
        # Calculate center error
        frame_center = frame.shape[1] / 2
        center_error = (line_center - frame_center) / frame_center
        
        # PID control for vision
        self.vision_integral += center_error
        derivative = center_error - self.prev_vision_error
        
        steering = (self.kp_vision * center_error + 
                   self.ki_vision * self.vision_integral + 
                   self.kd_vision * derivative)
        
        self.prev_vision_error = center_error
        
        # Apply angle correction if available
        if line_angle is not None:
            # Convert angle to steering adjustment
            angle_adjustment = np.sin(np.radians(line_angle)) * 0.2
            steering += angle_adjustment
        
        return np.clip(steering, -1.0, 1.0), True

    def calculate_sensor_steering(self, obs: Tuple[float]) -> float:
        """
        Calculate steering based on car's internal sensors.
        
        Args:
            obs: Observation tuple from get_observation()
            
        Returns:
            Steering value
        """
        if obs is None or len(obs) < 7:
            return 0.0
        
        offset, angle_to_road, angle_to_2m, angle_to_5m, angle_to_10m, angular_velocity, velocity = obs
        
        # Main error is offset from road center
        offset_error = -offset  # Negative because offset is inverted
        
        # PID control for sensors
        self.sensor_integral += offset_error
        derivative = offset_error - self.prev_sensor_error
        
        steering = (self.kp_sensor * offset_error + 
                   self.ki_sensor * self.sensor_integral + 
                   self.kd_sensor * derivative)
        
        # Add predictive steering based on road curvature
        predictive_steering = (angle_to_2m * 0.5 + 
                             angle_to_5m * 0.3 + 
                             angle_to_10m * 0.2)
        
        # Current angle correction
        angle_correction = -angle_to_road * 0.4
        
        total_steering = steering + predictive_steering + angle_correction
        
        self.prev_sensor_error = offset_error
        
        return np.clip(total_steering, -1.0, 1.0)

    def fusion_steering(self, vision_steering: float, sensor_steering: float, 
                       line_detected: bool, confidence: float = 1.0) -> float:
        """
        Fuse vision and sensor steering commands.
        
        Args:
            vision_steering: Steering from computer vision
            sensor_steering: Steering from sensors
            line_detected: Whether yellow line was detected
            confidence: Confidence in vision detection (0-1)
            
        Returns:
            Fused steering command
        """
        if line_detected and confidence > 0.3:
            # When line is clearly detected, trust vision more
            weight_vision = 0.7 * confidence
            weight_sensor = 1.0 - weight_vision
        else:
            # When line is unclear, rely more on sensors
            weight_vision = 0.2
            weight_sensor = 0.8
        
        fused_steering = (weight_vision * vision_steering + 
                         weight_sensor * sensor_steering)
        
        # Add to history for smoothing
        self.steering_history.append(fused_steering)
        if len(self.steering_history) > self.history_length:
            self.steering_history.pop(0)
        
        # Apply moving average smoothing
        smoothed_steering = np.mean(self.steering_history)
        
        return np.clip(smoothed_steering, -1.0, 1.0)

    def adaptive_speed_control(self, obs: Tuple[float], steering_magnitude: float) -> float:
        """
        Adaptively control speed based on track conditions.
        
        Args:
            obs: Observation tuple
            steering_magnitude: Absolute steering value
            
        Returns:
            Target speed
        """
        if obs is None or len(obs) < 7:
            return self.base_speed
        
        offset, angle_to_road, angle_to_2m, angle_to_5m, angle_to_10m, angular_velocity, velocity = obs
        
        # Speed reduction factors
        turn_severity = abs(angle_to_2m) + abs(angle_to_5m) + abs(angle_to_10m)
        steering_factor = 1.0 - (steering_magnitude * 0.4)
        turn_factor = 1.0 - (turn_severity * 0.3)
        
        # Encourage higher speed on straight sections
        straight_bonus = 1.0 + (0.3 if turn_severity < 0.2 else 0.0)
        
        target_speed = self.base_speed * steering_factor * turn_factor * straight_bonus
        
        return np.clip(target_speed, self.min_speed, self.max_speed)

    def run_advanced_step(self) -> bool:
        """
        Execute one step of advanced line following.
        
        Returns:
            True if successful, False if should stop
        """
        try:
            # Get sensor data and camera image
            obs = get_observation()
            frame = get_image()
            
            if obs is None:
                return False
            
            # Calculate steering from both sources
            vision_steering, line_detected = self.calculate_vision_steering(frame)
            sensor_steering = self.calculate_sensor_steering(obs)
            
            # Fuse the steering commands
            final_steering = self.fusion_steering(vision_steering, sensor_steering, line_detected)
            
            # Calculate adaptive speed
            steering_magnitude = abs(final_steering)
            target_speed = self.adaptive_speed_control(obs, steering_magnitude)
            
            # Apply controls
            steer(final_steering)
            throttle(target_speed)
            
            if self.debug:
                offset, angle_to_road, _, _, _, _, velocity = obs
                print(f"Vision: {vision_steering:.3f}, Sensor: {sensor_steering:.3f}, "
                      f"Final: {final_steering:.3f}, Speed: {target_speed:.3f}, "
                      f"Line: {line_detected}, Offset: {offset:.3f}")
            
            return True
            
        except Exception as e:
            print(f"Error in advanced step: {e}")
            return False

    def run_advanced_following(self, duration: float = 45.0):
        """
        Run the advanced line following algorithm.
        
        Args:
            duration: How long to run in seconds
        """
        print(f"Starting advanced line following for {duration} seconds...")
        print("Using sensor fusion of computer vision + internal sensors")
        
        start_time = time.time()
        step_count = 0
        
        try:
            while time.time() - start_time < duration:
                success = self.run_advanced_step()
                if not success:
                    break
                
                step_count += 1
                time.sleep(0.05)  # 20 FPS
                
                # Progress update
                if step_count % 200 == 0:
                    elapsed = time.time() - start_time
                    print(f"Advanced following: {elapsed:.1f}s elapsed, {step_count} steps")
        
        except KeyboardInterrupt:
            print("\nStopped by user")
        
        finally:
            # Gentle stop
            throttle(0.0)
            steer(0.0)
            print(f"Advanced following completed after {step_count} steps")


def main():
    """
    Main function for the advanced line follower demonstration.
    """
    print("=== Advanced Yellow Line Follower Demo ===")
    print("This demo combines computer vision with sensor data for robust line following.")
    print("Features: PID control, sensor fusion, adaptive speed, line prediction")
    print()
    
    # Start car environment
    print("Starting car racing environment...")
    start_car(show_display=True)
    time.sleep(2)
    
    # Create advanced follower
    follower = AdvancedLineFollower(debug=True)
    
    try:
        # Run the advanced algorithm
        follower.run_advanced_following(duration=30.0)
        
    except Exception as e:
        print(f"Error during execution: {e}")
    
    finally:
        print("Stopping car racing environment...")
        stop()
        print("Advanced demo completed!")


if __name__ == "__main__":
    main()
