#!/usr/bin/env python3
"""
Enhanced Yellow Line Following Car Racing Solution with Sensor Fusion

This script implements a robust car that follows yellow dotted lines on a race track.
It combines computer vision for line detection with the car's internal sensors
to automatically navigate the track by staying centered on the yellow lines.

Features:
- Advanced yellow line detection with multiple techniques
- Sensor fusion (camera + internal sensors)
- PID control for smooth steering
- Adaptive speed control based on turns
- Robust error handling and fallback mechanisms
"""

import time
import cv2
import numpy as np
from typing import Tuple, Optional, List

# Import the car racing control functions
from bip_imitation.envs.manual_control import (
    start_car,
    throttle,
    steer,
    get_observation,
    get_image,
    stop
)


class EnhancedPIDController:
    """Enhanced PID controller with anti-windup and output limiting"""
    
    def __init__(self, kp=0.8, ki=0.1, kd=0.2, output_limit=1.0, windup_limit=1.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self.windup_limit = windup_limit
        
        self.prev_error = 0.0
        self.integral = 0.0
        
    def calculate(self, error, dt=0.05):
        """Calculate PID output with anti-windup"""
        # Proportional term
        proportional = self.kp * error
        
        # Integral term with windup protection
        self.integral += error * dt
        self.integral = max(-self.windup_limit, min(self.windup_limit, self.integral))
        integral = self.ki * self.integral
        
        # Derivative term
        derivative = self.kd * (error - self.prev_error) / dt
        
        # Calculate output
        output = proportional + integral + derivative
        
        # Limit output
        output = max(-self.output_limit, min(self.output_limit, output))
        
        self.prev_error = error
        return output
    
    def reset(self):
        """Reset the controller state"""
        self.prev_error = 0.0
        self.integral = 0.0


class EnhancedYellowLineFollower:
    """Enhanced yellow line follower with sensor fusion and adaptive control"""
    
    def __init__(self, debug=True):
        self.debug = debug
        
        # PID Controllers
        self.vision_pid = EnhancedPIDController(kp=0.6, ki=0.05, kd=0.15)
        self.sensor_pid = EnhancedPIDController(kp=0.8, ki=0.02, kd=0.2)
        
        # Speed control parameters
        self.base_speed = 0.4
        self.min_speed = 0.15
        self.max_speed = 0.7
        
        # Yellow line detection parameters
        self.yellow_lower = np.array([15, 80, 80])
        self.yellow_upper = np.array([35, 255, 255])
        
        # Smoothing and state tracking
        self.steering_history = []
        self.max_history = 5
        self.line_lost_count = 0
        self.max_line_lost = 10
        
        print("Enhanced Yellow Line Follower initialized!")
    
    def detect_yellow_line_advanced(self, frame):
        """
        Advanced yellow line detection with multiple techniques
        
        Args:
            frame: RGB image from car's camera
            
        Returns:
            Tuple of (center_x, line_angle, confidence, debug_mask)
        """
        if frame is None:
            return None, None, 0.0, np.zeros((96, 96), dtype=np.uint8)
        
        # Convert RGB to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        
        # Create yellow mask
        mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)
        
        # Advanced morphological operations
        kernel_close = np.ones((5, 5), np.uint8)
        kernel_open = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        
        # Focus on road area (bottom portion of image)
        height, width = mask.shape
        roi_start = int(height * 0.6)
        roi_mask = mask[roi_start:, :]
        
        # Calculate line center using moments
        moments = cv2.moments(roi_mask)
        center_x = None
        confidence = 0.0
        
        if moments["m00"] > 200:  # Minimum area threshold
            center_x = int(moments["m10"] / moments["m00"])
            confidence = min(1.0, moments["m00"] / 2000.0)  # Normalize confidence
        
        # Try to estimate line angle using contours
        line_angle = None
        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours and center_x is not None:
            # Find the largest contour (likely the main line)
            largest_contour = max(contours, key=cv2.contourArea)
            
            if len(largest_contour) > 5:
                # Fit an ellipse to estimate line direction
                try:
                    ellipse = cv2.fitEllipse(largest_contour)
                    line_angle = np.radians(ellipse[2])  # Convert to radians
                except cv2.error:
                    line_angle = 0.0
        
        return center_x, line_angle, confidence, mask
    
    def calculate_vision_steering(self, frame):
        """Calculate steering command from vision"""
        center_x, line_angle, confidence, mask = self.detect_yellow_line_advanced(frame)
        
        if center_x is None:
            self.line_lost_count += 1
            return 0.0, 0.0  # steering, confidence
        
        self.line_lost_count = 0
        
        # Calculate error from image center
        frame_center = frame.shape[1] // 2
        position_error = (center_x - frame_center) / (frame.shape[1] // 2)
        
        # Add angle correction if available
        angle_correction = 0.0
        if line_angle is not None:
            # Small angles should result in small corrections
            angle_correction = np.sin(line_angle) * 0.3
        
        # Combined error
        total_error = position_error + angle_correction
        
        # Apply PID control
        steering = self.vision_pid.calculate(total_error)
        
        if self.debug:
            print(f"Vision: center_x={center_x}, error={position_error:.3f}, "
                  f"angle={line_angle:.3f if line_angle else 'None'}, "
                  f"steering={steering:.3f}, confidence={confidence:.2f}")
        
        return steering, confidence
    
    def calculate_sensor_steering(self, obs):
        """Calculate steering command from sensor data"""
        if obs is None or len(obs) < 7:
            return 0.0, 0.0
        
        offset, angle_to_road, angle_to_2m, angle_to_5m, angle_to_10m, angular_velocity, velocity = obs
        
        # Primary steering based on offset from road center
        offset_error = -offset
        
        # Predictive steering based on upcoming road curvature
        predictive_error = (angle_to_2m * 0.5 + angle_to_5m * 0.3 + angle_to_10m * 0.2)
        
        # Current angle correction
        angle_error = -angle_to_road * 0.6
        
        # Combine errors
        total_error = offset_error + predictive_error + angle_error
        
        # Apply PID control
        steering = self.sensor_pid.calculate(total_error)
        
        # Calculate confidence based on how centered we are
        confidence = max(0.0, 1.0 - abs(offset) * 2.0)
        
        if self.debug:
            print(f"Sensors: offset={offset:.3f}, angle_road={angle_to_road:.3f}, "
                  f"future_angles=[{angle_to_2m:.2f}, {angle_to_5m:.2f}], "
                  f"steering={steering:.3f}, confidence={confidence:.2f}")
        
        return steering, confidence
    
    def fuse_steering_commands(self, vision_steering, vision_confidence, 
                             sensor_steering, sensor_confidence):
        """Intelligently fuse vision and sensor steering commands"""
        
        # If line is lost for too long, rely more on sensors
        if self.line_lost_count > self.max_line_lost:
            weight_vision = 0.2
            weight_sensor = 0.8
        else:
            # Weight based on confidence levels
            total_confidence = vision_confidence + sensor_confidence
            if total_confidence > 0:
                weight_vision = vision_confidence / total_confidence * 0.7  # Prefer vision when available
                weight_sensor = sensor_confidence / total_confidence * 0.3
            else:
                weight_vision = 0.5
                weight_sensor = 0.5
        
        # Fuse the commands
        fused_steering = (weight_vision * vision_steering + 
                         weight_sensor * sensor_steering)
        
        # Smooth with moving average
        self.steering_history.append(fused_steering)
        if len(self.steering_history) > self.max_history:
            self.steering_history.pop(0)
        
        smoothed_steering = np.mean(self.steering_history)
        
        if self.debug:
            print(f"Fusion: vision_w={weight_vision:.2f}, sensor_w={weight_sensor:.2f}, "
                  f"fused={fused_steering:.3f}, smoothed={smoothed_steering:.3f}")
        
        return smoothed_steering
    
    def calculate_adaptive_speed(self, obs, steering_magnitude):
        """Calculate speed based on road conditions and steering needs"""
        base_speed = self.base_speed
        
        if obs is not None and len(obs) >= 7:
            _, _, angle_to_2m, angle_to_5m, angle_to_10m, _, velocity = obs
            
            # Reduce speed for upcoming turns
            upcoming_curvature = abs(angle_to_2m) + abs(angle_to_5m) * 0.7 + abs(angle_to_10m) * 0.5
            turn_factor = max(0.5, 1.0 - upcoming_curvature * 0.8)
            
            # Reduce speed when steering heavily
            steering_factor = max(0.6, 1.0 - steering_magnitude * 0.6)
            
            # Combine factors
            speed_modifier = turn_factor * steering_factor
            target_speed = base_speed * speed_modifier
        else:
            # Fallback: just reduce speed based on steering
            steering_factor = max(0.7, 1.0 - steering_magnitude * 0.4)
            target_speed = base_speed * steering_factor
        
        # Clamp to valid range
        target_speed = max(self.min_speed, min(self.max_speed, target_speed))
        
        return target_speed
    
    def run_step(self):
        """Execute one control step"""
        try:
            # Get sensor data and camera image
            obs = get_observation()
            frame = get_image()
            
            # Calculate steering from both sources
            vision_steering, vision_confidence = self.calculate_vision_steering(frame)
            sensor_steering, sensor_confidence = self.calculate_sensor_steering(obs)
            
            # Fuse steering commands
            final_steering = self.fuse_steering_commands(
                vision_steering, vision_confidence,
                sensor_steering, sensor_confidence
            )
            
            # Calculate adaptive speed
            steering_magnitude = abs(final_steering)
            target_speed = self.calculate_adaptive_speed(obs, steering_magnitude)
            
            # Apply controls
            steer(final_steering)
            throttle(target_speed)
            
            if self.debug:
                print(f"Final: steering={final_steering:.3f}, speed={target_speed:.3f}")
                print("-" * 60)
            
            return True
            
        except Exception as e:
            print(f"Error in run_step: {e}")
            return False
    
    def run(self, duration=60.0):
        """Run the enhanced line follower"""
        print(f"Starting enhanced yellow line following for {duration} seconds...")
        print("Press Ctrl+C to stop early")
        
        start_time = time.time()
        step_count = 0
        
        try:
            while time.time() - start_time < duration:
                success = self.run_step()
                if not success:
                    print("Step failed, stopping...")
                    break
                
                step_count += 1
                time.sleep(0.05)  # 20 FPS
                
                # Progress update
                if step_count % 200 == 0:
                    elapsed = time.time() - start_time
                    print(f"Running for {elapsed:.1f}s, completed {step_count} steps")
        
        except KeyboardInterrupt:
            print("\nStopped by user")
        
        finally:
            # Safe stop
            throttle(0.0)
            steer(0.0)
            print(f"Finished after {step_count} steps")


def main():
    """Main function"""
    print("=== Enhanced Yellow Line Following Demo ===")
    print("Advanced car racing demo with sensor fusion and adaptive control")
    print()
    
    # Start the car racing environment
    print("Starting car racing environment...")
    start_car(show_display=True)
    time.sleep(2)  # Give environment time to initialize
    
    # Create and run the enhanced follower
    follower = EnhancedYellowLineFollower(debug=True)
    
    try:
        follower.run(duration=45.0)  # Run for 45 seconds
        
    except Exception as e:
        print(f"Error during execution: {e}")
    
    finally:
        # Clean shutdown
        print("Stopping car racing environment...")
        stop()
        print("Demo completed!")


if __name__ == "__main__":
    main()
