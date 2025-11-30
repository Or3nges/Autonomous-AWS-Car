# Example 1: Basic Car Control
# This example demonstrates the simplest way to control the car manually

import time

from bip_imitation.envs.deepracer_manual_control import (
    apply_action,
    brake,
    drive_forward,
    drive_left,
    drive_right,
    get_image,
    restart_race,
    start_car,
)

# give your ip
ip = "10.203.14.134"
# Start the car simulation
start_car(num=1, ip=ip)

# Now you can manually control the car by calling these functions
# Try running each of these in a Python console or notebook:

# Drive forward
drive_forward()
time.sleep(0.5)

# Turn left while moving
drive_left()
time.sleep(0.5)

# Turn right while moving
drive_right()
time.sleep(0.5)

# Apply brakes to slow down
brake()
time.sleep(0.5)

# Example 2: Precise Control
# This example shows how to get more precise control of the car

from bip_imitation.envs.deepracer_manual_control import steer, throttle

# Reset the race
restart_race()

# Apply 50% throttle
throttle(0.5)
apply_action()
time.sleep(0.5)

# Steer slightly to the left
steer(0.3)
apply_action()
time.sleep(0.5)

# Increase throttle to 70%
throttle(0.6)
apply_action()
time.sleep(0.5)

# Make a sharp right turn
steer(-0.9)
apply_action()
time.sleep(0.5)

brake()

# Example 3: Advanced - Reacting to driving
# This example shows how to access the game state for processing

from bip_imitation.envs.deepracer_manual_control import drive_forward, get_observation

# Reset the race
restart_race()

# Move forward
throttle(0.2)
apply_action()

# Wait a moment for the car to move
time.sleep(0.5)


# get information about the car
obs = get_observation()
print(obs)

# get image
image = get_image()
print(image)

# brake again
brake()
