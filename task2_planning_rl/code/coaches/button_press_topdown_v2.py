import numpy as np
import numpy as np

def policy(observation, target_pos):
    # Extract end-effector position
    eef_pos = observation[0:3]
    
    # Extract button position (first_obj_pos)
    button_pos = observation[4:7]
    
    # Define offsets to approach the button from above, then press down
    # The button needs to be pushed downwards (z-axis)
    
    # Phase 1: Move above the button
    # XY alignment, Z slightly above
    hover_pos = button_pos + np.array([0.0, 0.0, 0.05])
    
    # Determine vector to target
    if eef_pos[2] < button_pos[2] + 0.02 and np.linalg.norm(eef_pos[:2] - button_pos[:2]) < 0.02:
        # We are above and aligned, push straight down through the button
        target = button_pos + np.array([0.0, 0.0, -0.05])
    elif np.linalg.norm(eef_pos[:2] - button_pos[:2]) > 0.015:
        # Move XY above hover position first, keeping Z safe
        target = np.array([button_pos[0], button_pos[1], max(eef_pos[2], hover_pos[2])])
    else:
        # Move down to press
        target = button_pos + np.array([0.0, 0.0, -0.05])

    # Compute raw delta
    delta = target - eef_pos
    
    # Scale action (environment scales delta by 1/100, so multiply by 100 to get desired movement in cm)
    action_xyz = delta * 100.0
    
    # Clip actions to [-1, 1]
    action_xyz = np.clip(action_xyz, -1.0, 1.0)
    
    # Keep gripper open (-1) or neutral during button press
    gripper = -1.0
    
    return np.array([action_xyz[0], action_xyz[1], action_xyz[2], gripper])
