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
    
    # Check if the peg has been successfully lifted off the table (z > 0.04)
    is_lifted = peg_head_pos[2] > 0.04
    
    if is_lifted:
        # Phase 2: Insert the peg into the target hole.
        action[0:3] = (target_pos - ee_pos) * 15.0
        action[3] = 1.0  # Keep gripper firmly closed
    else:
        # Phase 1: Approach and grasp the peg head
        xy_dist = np.linalg.norm(ee_pos[:2] - peg_head_pos[:2])
        z_diff = ee_pos[2] - peg_head_pos[2]
        
        # We need to explicitly command gripper closing when we are at the peg head!
        # Previously, is_lifted was checking peg_head_pos[2] > 0.04, which remains False 
        # until the peg is ALREADY lifted, but the policy never commanded action[3] = 1.0 
        # while at the peg head to actually lift it!
        
        if xy_dist > 0.025:
            # Step 1: Move above the peg head
            waypoint = peg_head_pos + np.array([0.0, 0.0, 0.08])
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = -1.0  # Open gripper
        elif z_diff > 0.015:
            # Step 2: Move straight down onto the peg head
            action[0:3] = (peg_head_pos - ee_pos) * 15.0
            action[3] = -1.0  # Open gripper
        else:
            # Step 3: We are at the peg head! Close gripper and lift up.
            waypoint = peg_head_pos + np.array([0.0, 0.0, 0.12])
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = 1.0  # CLOSE GRIPPER!

    action = np.clip(action, -1.0, 1.0)
    return action
