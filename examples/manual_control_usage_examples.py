# Example 1: Basic Car Control
# This example demonstrates the simplest way to control the car manually

import time

from bip_imitation.envs.manual_control import (
    brake,
    drive_forward,
    drive_left,
    drive_right,
    restart_race,
    start_car,
)

# Start the car simulation
start_car()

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

from bip_imitation.envs.manual_control import steer, throttle

# Reset the race
restart_race()

# Apply 50% throttle
throttle(0.5)
time.sleep(0.5)

# Steer slightly to the right
steer(0.3)
time.sleep(0.5)

# Increase throttle to 70%
throttle(0.7)
time.sleep(0.5)

# Make a sharp left turn
steer(-0.9)
time.sleep(0.5)

# Example 3: Advanced - Reacting to driving
# This example shows how to access the game state for processing

from bip_imitation.envs.manual_control import drive_forward, get_observation

# Reset the race
restart_race()

# Move forward
throttle(0.2)

# Wait a moment for the car to move
time.sleep(0.5)


# get information about the car
obs = get_observation()

offset = obs[0]
angle_to_road = obs[1]
angle_to_2m = obs[2]
angle_to_5m = obs[3]
angle_to_10m = obs[4]
angular_velocity = obs[5]
velocity = obs[6]

# simple lane keeping - just for demonstration purposes, does not really work ;)
for _ in range(10):
    obs = get_observation()

    offset = obs[0]
    angle_to_road = obs[1]
    angle_to_2m = obs[2]
    angle_to_5m = obs[3]
    angle_to_10m = obs[4]
    angle_to_30m = obs[4]
    angular_velocity = obs[5]
    velocity = obs[6]

    throttle(0.2)
    steer(0.0)
    if offset < 0 and angle_to_road > 0:
        steer(-0.2)
    elif offset > 0 and angle_to_road < 0:
        steer(0.2)
    time.sleep(0.5)
