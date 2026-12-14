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
    # or if we are firmly commanding movement to target.
    is_lifted = peg_head_pos[2] > 0.04
    
    if is_lifted:
        # Phase 2: Insert the peg into the target hole.
        # To align the peg head with the target hole, we move the end-effector to target_pos.
        action[0:3] = (target_pos - ee_pos) * 15.0
        action[3] = 1.0  # Keep gripper firmly closed (+1.0 closes fingers)
    else:
        # Phase 1: Approach and grasp the peg head
        xy_dist = np.linalg.norm(ee_pos[:2] - peg_head_pos[:2])
        
        if xy_dist > 0.03:
            # Step 1: Move above the peg head
            waypoint = peg_head_pos + np.array([0.0, 0.0, 0.08])
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = -1.0  # Open gripper (-1.0 opens fingers)
        elif ee_pos[2] > peg_head_pos[2] + 0.015:
            # Step 2: Move straight down onto the peg head
            action[0:3] = (peg_head_pos - ee_pos) * 15.0
            action[3] = -1.0  # Open gripper
        else:
            # Step 3: Close gripper and lift up towards a safe intermediate height
            waypoint = peg_head_pos + np.array([0.0, 0.0, 0.12])
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = 1.0  # Close gripper (+1.0 closes fingers)

    action = np.clip(action, -1.0, 1.0)
    return action
