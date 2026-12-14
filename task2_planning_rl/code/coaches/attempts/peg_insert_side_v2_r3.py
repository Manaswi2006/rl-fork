import numpy as np
import numpy as np

def policy(observation, target_pos):
    # Extract end-effector position
    eef_pos = observation[0:3]
    
    # Extract gripper open measurement
    gripper_open = observation[3]
    
    # Extract peg position (first_obj_pos)
    peg_pos = observation[4:7]
    
    # The peg head position where we need to grasp
    peg_head_pos = peg_pos + np.array([-0.12, 0, 0])
    
    # Hole position is the target_pos
    hole_pos = target_pos
    
    # Distances
    dist_to_peg_head = np.linalg.norm(eef_pos - peg_head_pos)
    dist_peg_to_hole = np.linalg.norm(peg_head_pos - hole_pos)
    
    # Define pre-grasp position safely above the peg head
    pre_grasp_pos = peg_head_pos + np.array([0.0, 0.0, 0.08])
    
    # State machine logic:
    # 1. If we haven't grasped the peg yet (peg is far from hole and gripper is not firmly closed):
    #    - First move above pre_grasp_pos
    #    - Then move down to peg_head_pos with gripper open (-1.0)
    #    - Once close to peg head, close gripper (+1.0)
    # 2. Once grasped (or close to peg head with closed gripper), move towards the hole
    
    if dist_peg_to_hole > 0.04:
        # Check if we are aligned above/at the peg head
        if dist_to_peg_head > 0.04:
            # If far from peg head, go to pre-grasp position first
            if np.linalg.norm(eef_pos - pre_grasp_pos) > 0.03:
                action_pos = (pre_grasp_pos - eef_pos) * 20.0
            else:
                action_pos = (peg_head_pos - eef_pos) * 20.0
            action_grip = -1.0  # Open gripper
        else:
            # Close to peg head, now descend/align and close gripper
            action_pos = (peg_head_pos - eef_pos) * 20.0
            action_grip = 1.0  # Close gripper
    else:
        # Peg is near the hole, push directly into the hole
        action_pos = (hole_pos - eef_pos) * 20.0
        action_grip = 1.0  # Keep gripper closed

    # If we are holding the peg (close to peg head and gripper command is closed), guide directly to hole
    if dist_to_peg_head < 0.05 and dist_peg_to_hole > 0.04:
        action_pos = (hole_pos - eef_pos) * 20.0
        action_grip = 1.0

    # Clip action positions to [-1, 1]
    action_pos = np.clip(action_pos, -1.0, 1.0)
    
    action = np.array([action_pos[0], action_pos[1], action_pos[2], action_grip])
    return action
