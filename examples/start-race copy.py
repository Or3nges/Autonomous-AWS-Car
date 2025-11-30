#!/usr/bin/env python3
"""
Enhanced Yellow Line Following Car Racing Solution

This script implements a car that follows yellow dotted lines on a race track.
It combines computer vision for line detection with the car racing environment
to automatically navigate the track by staying centered on the yellow lines.

Enhanced version that uses the proper car racing environment instead of webcam.
"""

import time
import cv2
import numpy as np
from typing import Tuple, Optional

# Import the car racing control functions
from bip_imitation.envs.manual_control import (
    start_car,
    throttle,
    steer,
    get_observation,
    get_image,
    stop
)


class PIDController:
    """Simple PID controller for smooth steering"""
    
    def __init__(self, kp=0.8, ki=0.1, kd=0.2):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0.0
        self.integral = 0.0
    
    def calculate(self, error):
        """Calculate PID output"""
        self.integral += error
        derivative = error - self.prev_error
        
        output = (self.kp * error + 
                 self.ki * self.integral + 
                 self.kd * derivative)
        
        self.prev_error = error
        return output


def detect_yellow_line(frame):
    """
    Detect yellow lines in the camera frame and return the center position.
    
    Args:
        frame: RGB image from the car's camera
        
    Returns:
        Tuple of (center_x_position, processed_mask)
    """
    if frame is None:
        return None, np.zeros((96, 96), dtype=np.uint8)
    
    # Convert RGB to HSV for better yellow detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

    # Yellow detection in HSV (more robust ranges)
    lower_yellow = np.array([15, 80, 80])   # More permissive lower bound
    upper_yellow = np.array([35, 255, 255]) # More permissive upper bound
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # Clean up the mask with morphological operations
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Focus on bottom portion of image (road area)
    height = mask.shape[0]
    roi_mask = mask[int(height * 0.6):, :]  # Bottom 40% of image

    # Use moments to find center of yellow line
    moments = cv2.moments(roi_mask)
    if moments["m00"] > 200:  # Minimum area threshold
        cx = int(moments["m10"] / moments["m00"])
        return cx, mask
    return None, mask


def calculate_steering_from_vision(frame, pid_controller):
    """
    Calculate steering based on yellow line position using PID control.
    
    Args:
        frame: RGB image from car's camera
        pid_controller: PID controller instance
        
    Returns:
        Steering value between -1.0 (left) and 1.0 (right)
    """
    if frame is None:
        return 0.0
    
    cx, mask = detect_yellow_line(frame)
    
    if cx is None:
        # No line detected - return neutral steering
        return 0.0
    
    # Calculate error from center
    frame_center = frame.shape[1] // 2
    error = cx - frame_center
    
    # Normalize error to [-1, 1] range
    max_error = frame.shape[1] // 2
    normalized_error = error / max_error
    
    # Apply PID control
    steering = pid_controller.calculate(normalized_error)
    
    # Clamp steering to valid range
    steering = max(-1.0, min(1.0, steering))
    
    print(f"Lijn centrum: {cx}, Afwijking: {error}, Sturing: {steering:.3f}")
    
    return steering


def calculate_speed_based_on_steering(steering_magnitude, base_speed=0.4):
    """
    Adjust speed based on how much steering is needed.
    Slow down for sharp turns, speed up for straight sections.
    
    Args:
        steering_magnitude: Absolute value of steering input
        base_speed: Base throttle speed
        
    Returns:
        Adjusted speed value
    """
    # Reduce speed when steering heavily
    speed_factor = max(0.6, 1.0 - steering_magnitude * 0.5)
    adjusted_speed = base_speed * speed_factor
    
    return max(0.2, min(0.8, adjusted_speed))


def follow_yellow_line():
    """
    Main yellow line following function using the car racing environment.
    """
    print("Starting enhanced yellow line following...")
    print("Car will follow yellow dotted lines using computer vision and PID control")
    
    # Initialize PID controller
    pid_controller = PIDController(kp=0.6, ki=0.05, kd=0.15)
    
    # Run parameters
    base_speed = 0.4
    start_time = time.time()
    run_duration = 30.0  # Run for 30 seconds
    step_count = 0
    
    print(f"Running for {run_duration} seconds...")
    
    try:
        while time.time() - start_time < run_duration:
            # Get camera image from the car
            camera_frame = get_image()
            
            # Get sensor data for additional context
            obs = get_observation()
            
            if camera_frame is not None:
                # Calculate steering based on yellow line position
                steering_command = calculate_steering_from_vision(camera_frame, pid_controller)
                
                # Adjust speed based on steering magnitude
                steering_magnitude = abs(steering_command)
                speed_command = calculate_speed_based_on_steering(steering_magnitude, base_speed)
                
                # Apply controls to the car
                steer(steering_command)
                throttle(speed_command)
                
                # Debug output
                if step_count % 20 == 0:  # Print every 20 steps
                    print(f"Stap {step_count}: Sturing={steering_command:.3f}, Snelheid={speed_command:.3f}")
                
            else:
                # No camera data - maintain current course
                throttle(base_speed * 0.8)
                steer(0.0)
                print("Geen camera beeld - rechtdoor rijden")
            
            step_count += 1
            time.sleep(0.05)  # 20 FPS
            
    except KeyboardInterrupt:
        print("\nGestopt door gebruiker")
    
    except Exception as e:
        print(f"Fout tijdens uitvoering: {e}")
    
    finally:
        # Stop the car safely
        throttle(0.0)
        steer(0.0)
        print(f"Voltooid na {step_count} stappen")


def main():
    """
    Main function to demonstrate the enhanced yellow line follower.
    """
    print("=== Verbeterde Yellow Line Following Demo ===")
    print("Deze demo toont een auto die gele stippellijnen volgt met computer vision")
    print("en PID-regeling in de racing omgeving.")
    print()
    
    # Start the car racing environment
    print("Start racing omgeving...")
    start_car(show_display=True)  # Show the visual display
    time.sleep(2)  # Give environment time to initialize
    
    try:
        # Run the enhanced line following algorithm
        follow_yellow_line()
        
    except Exception as e:
        print(f"Fout tijdens uitvoering: {e}")
    
    finally:
        # Clean shutdown
        print("Stop racing omgeving...")
        stop()
        print("Demo voltooid!")

if __name__ == "__main__":
    main()