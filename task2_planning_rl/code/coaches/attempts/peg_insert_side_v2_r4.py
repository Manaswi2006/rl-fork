import numpy as np
import numpy as np

def policy(observation, target_pos):
    # Extract states from observation
    ee_pos = observation[0:3]
    gripper = observation[3]
    peg_pos = observation[4:7]
    
    # Define peg head position relative to the peg object position
    # From env code: peg_head_position = first_obj_pos + np.array([-0.12, 0, 0])
    peg_head_pos = peg_pos + np.array([-0.12, 0, 0])
    
    # Strategy phases:
    # 1. Approach above the peg head
    # 2. Move down to grasp the peg head
    # 3. Close gripper
    # 4. Lift peg slightly up
    # 5. Move towards the target hole (with offset for insertion)
    # 6. Push into the hole
    
    # Distance to peg head
    dist_to_peg = np.linalg.norm(ee_pos - peg_head_pos)
    
    # We define pre-grasp offset (above the peg head)
    pre_grasp_pos = peg_head_pos + np.array([0.0, 0.0, 0.05])
    
    # Insertion target: the hole is target_pos
    # We want to align the peg head with the hole
    dist_to_target = np.linalg.norm(peg_head_pos - target_pos)
    
    # Action components [dx, dy, dz, grip]
    action = np.zeros(4)
    
    # Check if we are holding the peg (heuristic: gripper is closed-ish and close to peg)
    # Actually, we can sequence based on steps implicitly or purely spatial state:
    
    # Phase 1: If not yet close to the peg or above it, and we haven't inserted it yet
    if dist_to_target > 0.03:
        if ee_pos[2] < peg_head_pos[2] + 0.02 and dist_to_peg < 0.05:
            # We are near/around the peg, close the gripper
            action[0:3] = (peg_head_pos - ee_pos) * 10.0
            action[3] = 1.0  # Close gripper
        elif dist_to_peg > 0.03:
            # Move towards pre-grasp position above the peg
            target_approach = pre_grasp_pos if ee_pos[2] > peg_head_pos[2] else peg_head_pos
            # Add a slight offset to approach from the side if needed, but above is safer
            if np.linalg.norm(ee_pos - pre_grasp_pos) > 0.02:
                action[0:3] = (pre_grasp_pos - ee_pos) * 10.0
            else:
                action[0:3] = (peg_head_pos - ee_pos) * 10.0
            action[3] = -1.0  # Open gripper
        else:
            # Move down to peg head
            action[0:3] = (peg_head_pos - ee_pos) * 10.0
            action[3] = -1.0
            
        # If we are holding the peg (z is somewhat high and close to peg) and we need to go to target:
        if ee_pos[2] > peg_head_pos[2] - 0.01 and dist_to_peg < 0.04:
            # Lift and move to target
            # Target alignment: we want peg_head_pos to match target_pos
            insertion_vector = target_pos - peg_head_pos
            action[0:3] = (target_pos - peg_head_pos) * 10.0
            # Keep gripper closed
            action[3] = 1.0
    else:
        # Final push into the hole
        action[0:3] = (target_pos - ee_pos) * 10.0
        action[3] = 1.0

    # Clip actions to [-1, 1]
    action = np.clip(action, -1.0, 1.0)
    return action
