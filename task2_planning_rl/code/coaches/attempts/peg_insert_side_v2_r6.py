import numpy as np
import numpy as np

def policy(observation, target_pos):
    # Extract states from observation
    ee_pos = observation[0:3]
    gripper = observation[3]
    peg_pos = observation[4:7]
    
    # The peg head position is offset from the peg base/object position:
    peg_head_pos = peg_pos + np.array([-0.12, 0, 0])
    
    action = np.zeros(4)
    
    # Condition to check if we are already holding the peg:
    # If the hand is very close to the peg head and the z-position is lifted (> 0.05)
    is_holding = (np.linalg.norm(ee_pos - peg_head_pos) < 0.04) and (ee_pos[2] > 0.04)
    
    # Let's also use a simple heuristic: if the peg head z is significantly above table (> 0.04), we've lifted it.
    if peg_head_pos[2] > 0.04 or is_holding:
        # Phase 2: Move the peg head to the target hole position
        # To make peg_head_pos reach target_pos, we command the end-effector to target_pos 
        # (since the end-effector grasps the peg head directly).
        action[0:3] = (target_pos - ee_pos) * 15.0
        action[3] = 1.0  # Keep gripper firmly closed
    else:
        # Phase 1: Grasp the peg
        xy_dist = np.linalg.norm(ee_pos[:2] - peg_head_pos[:2])
        
        if xy_dist > 0.02:
            # Step 1: Move above the peg head first
            waypoint = peg_head_pos + np.array([0.0, 0.0, 0.06])
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = -1.0  # Open gripper
        elif ee_pos[2] > peg_head_pos[2] + 0.02:
            # Step 2: Move straight down onto the peg head
            action[0:3] = (peg_head_pos - ee_pos) * 15.0
            action[3] = -1.0  # Open gripper
        else:
            # Step 3: Close gripper and lift slightly
            waypoint = peg_head_pos + np.array([0.0, 0.0, 0.1])
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = 1.0  # Close gripper

    action = np.clip(action, -1.0, 1.0)
    return action
