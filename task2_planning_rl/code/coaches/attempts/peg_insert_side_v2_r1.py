import numpy as np
import numpy as np

def policy(observation, target_pos):
    # Extract end-effector position
    eef_pos = observation[0:3]
    
    # Extract peg position (first_obj_pos)
    peg_pos = observation[4:7]
    
    # Peg head position is offset from the peg center
    # In peg-insert-side, the peg is lying horizontally or vertically, let's look at the offset carefully.
    # The environment prompt says: peg_head_position = first_obj_pos + np.array([-0.12, 0, 0])
    peg_head_pos = peg_pos + np.array([-0.12, 0, 0])
    
    # Hole position is the target_pos
    hole_pos = target_pos
    
    # Distances
    dist_to_peg_head = np.linalg.norm(eef_pos - peg_head_pos)
    dist_peg_to_hole = np.linalg.norm(peg_head_pos - hole_pos)
    
    # Multipliers for proportional control
    # Actions are scaled by 1/100 by the env, so we need strong proportional gains (e.g. 20-50)
    
    # Phase 1: If peg is not yet inserted into the hole
    if dist_peg_to_hole > 0.04:
        # Check if we are close to the peg head
        if dist_to_peg_head > 0.02:
            # Approach slightly above the peg head first to avoid crashing, then move down
            pre_peg_pos = peg_head_pos + np.array([0.0, 0.0, 0.05])
            if np.linalg.norm(eef_pos - pre_peg_pos) > 0.02:
                action_pos = (pre_peg_pos - eef_pos) * 25.0
            else:
                action_pos = (peg_head_pos - eef_pos) * 25.0
            # Open gripper to prepare for grasping
            action_grip = -1.0
        else:
            # Close enough to peg head, close gripper tightly to grasp it
            action_pos = (peg_head_pos - eef_pos) * 25.0
            action_grip = 1.0
    else:
        # Phase 2: Peg is close to the hole, push it directly into the hole
        action_pos = (hole_pos - eef_pos) * 25.0
        action_grip = 1.0

    # If we are holding the peg (close to peg head), guide it smoothly towards the hole
    if dist_to_peg_head < 0.05:
        # Interpolate movement from peg head to hole to ensure stable trajectory
        action_pos = (hole_pos - eef_pos) * 25.0
        action_grip = 1.0  # Keep holding firmly

    # Clip actions to [-1, 1] for dx, dy, dz, and grip
    action_pos = np.clip(action_pos, -1.0, 1.0)
    
    action = np.array([action_pos[0], action_pos[1], action_pos[2], action_grip])
    return action
