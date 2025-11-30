#!/usr/bin/env python3
"""
Simple Yellow Line Detection Example

This is a simplified version that demonstrates the basic computer vision
concepts for detecting yellow lines and steering the car accordingly.
Perfect for learning and understanding the core concepts.
"""

import time
import cv2
import numpy as np

# Import the car racing functions
from bip_imitation.envs.manual_control import (
    start_car,
    throttle,
    steer,
    get_image,
    restart_race,
    stop
)


def detect_yellow_line_center(frame):
    """
    Detect the center of yellow lines in the camera image.
    
    Args:
        frame: RGB image from the car's camera
        
    Returns:
        center_x: X coordinate of line center, or None if no line found
    """
    if frame is None:
        return None
    
    # Convert RGB to HSV color space (better for color detection)
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    
    # Define yellow color range in HSV
    lower_yellow = np.array([20, 100, 100])  # Lower HSV threshold for yellow
    upper_yellow = np.array([30, 255, 255])  # Upper HSV threshold for yellow
    
    # Create a mask that shows only yellow pixels
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # Focus only on the bottom part of the image (where the road is)
    height = yellow_mask.shape[0]
    road_area = yellow_mask[int(height * 0.7):, :]  # Bottom 30% of image
    
    # Find the center of the yellow line using image moments
    moments = cv2.moments(road_area)
    
    if moments["m00"] > 100:  # If enough yellow pixels are found
        # Calculate center x-coordinate
        center_x = int(moments["m10"] / moments["m00"])
        return center_x
    
    return None


def calculate_steering_correction(frame):
    """
    Calculate how much to steer based on where the yellow line is.
    
    Args:
        frame: RGB image from the car's camera
        
    Returns:
        steering: Value between -1.0 (left) and 1.0 (right)
    """
    # Find where the yellow line center is
    line_center = detect_yellow_line_center(frame)
    
    if line_center is None:
        # No line detected, go straight
        return 0.0
    
    # Calculate how far the line is from the image center
    image_center = frame.shape[1] // 2  # Middle of the image width
    offset = line_center - image_center
    
    # Convert offset to steering command
    max_offset = frame.shape[1] // 2  # Maximum possible offset
    steering = offset / max_offset * 0.5  # Scale down for gentler steering
    
    # Make sure steering is within valid range
    steering = max(-1.0, min(1.0, steering))
    
    print(f"Line center: {line_center}, Image center: {image_center}, "
          f"Offset: {offset}, Steering: {steering:.3f}")
    
    return steering


def follow_yellow_line_simple():
    """
    Simple yellow line following function.
    The car will try to keep the yellow line in the center of its camera view.
    """
    print("Starting simple yellow line following...")
    print("The car will try to keep yellow lines centered in its view.")
    
    # Set a constant forward speed
    base_speed = 0.3
    throttle(base_speed)
    
    # Run for a limited time
    start_time = time.time()
    run_duration = 20.0  # Run for 20 seconds
    
    while time.time() - start_time < run_duration:
        try:
            # Get the current camera image
            camera_image = get_image()
            
            # Calculate how to steer based on yellow line position
            steering_command = calculate_steering_correction(camera_image)
            
            # Apply the steering
            steer(steering_command)
            
            # Keep moving forward
            throttle(base_speed)
            
            # Small delay
            time.sleep(0.1)
            
        except Exception as e:
            print(f"Error: {e}")
            break
    
    # Stop the car
    throttle(0.0)
    steer(0.0)
    print("Simple yellow line following completed!")


def main():
    """
    Main demonstration function.
    """
    print("=== Simple Yellow Line Following Demo ===")
    print("This demo shows basic computer vision for following yellow lines.")
    print()
    
    # Start the car environment
    print("Starting car...")
    start_car(show_display=True)
    time.sleep(2)  # Wait for initialization
    
    try:
        # Run the simple line following
        follow_yellow_line_simple()
        
    except KeyboardInterrupt:
        print("\nStopped by user")
    
    except Exception as e:
        print(f"Error: {e}")
    
    finally:
        # Always stop the car environment
        print("Stopping car...")
        stop()
        print("Demo finished!")


if __name__ == "__main__":
    main()
