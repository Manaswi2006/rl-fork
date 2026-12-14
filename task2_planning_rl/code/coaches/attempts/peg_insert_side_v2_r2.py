import numpy as np
import numpy as np

def policy(observation, target_pos):
    # Extract end-effector position
    eef_pos = observation[0:3]
    
    # Extract peg position (first_obj_pos)
    peg_pos = observation[4:7]
    
    # The peg head position where we need to grasp
    peg_head_pos = peg_pos + np.array([-0.12, 0, 0])
    
    # Hole position is the target_pos
    hole_pos = target_pos
    
    # Distances
    dist_to_peg_head = np.linalg.norm(eef_pos - peg_head_pos)
    dist_peg_to_hole = np.linalg.norm(peg_head_pos - hole_pos)
    
    # We need a robust sequence:
    # 1. Move above the peg head (pre-grasp)
    # 2. Move down to grasp the peg head
    # 3. Close the gripper tightly (grip = 1.0)
    # 4. Lift slightly / move directly towards the hole
    # 5. Insert into the hole
    
    pre_grasp_pos = peg_head_pos + np.array([0.0, 0.0, 0.06])
    
    # Determine phase based on distance to peg head and gripper state / peg position
    if dist_to_peg_head > 0.035 and dist_peg_to_hole > 0.05:
        # Phase 1: Go above the peg head first
        if np.linalg.norm(eef_pos - pre_grasp_pos) > 0.02:
            action_pos = (pre_grasp_pos - eef_pos) * 20.0
            action_grip = -1.0  # Open gripper
        else:
            # Move down to peg head
            action_pos = (peg_head_pos - eef_pos) * 20.0
            action_grip = -1.0  # Open gripper
    elif dist_to_peg_head <= 0.035 and dist_peg_to_hole > 0.05:
        # Phase 2: At/near peg head, close gripper to grasp
        action_pos = (peg_head_pos - eef_pos) * 20.0
        action_grip = 1.0  # Close gripper
    else:
        # Phase 3: Grasp secured (or close enough), push peg directly into the hole
        # Add a slight z-offset to ensure clearance during push if needed, but hole_pos has correct z
        target_insert = hole_pos + np.array([0.0, 0.0, 0.0])
        action_pos = (target_insert - eef_pos) * 20.0
        action_grip = 1.0  # Keep gripper closed

    # Clip action positions to [-1, 1]
    action_pos = np.clip(action_pos, -1.0, 1.0)
    
    action = np.array([action_pos[0], action_pos[1], action_pos[2], action_grip])
    return action
