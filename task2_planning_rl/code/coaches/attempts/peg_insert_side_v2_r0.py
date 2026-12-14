import numpy as np
import numpy as np

def policy(observation, target_pos):
    # Extract end-effector position
    eef_pos = observation[0:3]
    
    # Extract peg position (first_obj_pos)
    peg_pos = observation[4:7]
    
    # Peg head position is offset from the peg center
    peg_head_pos = peg_pos + np.array([-0.12, 0, 0])
    
    # Hole position is the target_pos
    hole_pos = target_pos
    
    # Define phases based on distances
    # 1. Approach peg head
    # 2. Grasp peg (close gripper)
    # 3. Move peg head to hole
    # 4. Insert into hole
    
    dist_to_peg_head = np.linalg.norm(eef_pos - peg_head_pos)
    dist_peg_to_hole = np.linalg.norm(peg_head_pos - hole_pos)
    
    # Gripper state: observation[3] is gripper distance apart (approx 0.05 is open, 0 is closed)
    gripper_open = 1.0
    
    # Phase 1: Approach the peg head if not close enough or not grasped
    # We want to align nicely: slightly above/behind the peg head to push it forward into the hole,
    # or grab it directly. Let's aim to grasp right at the peg head.
    
    # Let's define a pre-grasp position slightly offset in x or z if needed, 
    # but direct approach works well in MetaWorld if tuned.
    
    # If the peg is still far from the hole (not inserted yet)
    if dist_peg_to_hole > 0.03:
        if dist_to_peg_head > 0.02:
            # Move towards peg head, keep gripper open
            action_pos = (peg_head_pos - eef_pos) * 15.0
            action_grip = -1.0
        else:
            # Close enough to peg head, close gripper to grasp
            action_pos = (peg_head_pos - eef_pos) * 15.0
            action_grip = 1.0
    else:
            # Already close to hole, push further in
            action_pos = (hole_pos - eef_pos) * 15.0
            action_grip = 1.0

    # If we are holding the peg (close to peg head and gripper closed or closing), 
    # guide the peg head to the hole.
    if dist_to_peg_head < 0.04:
        # Move towards the hole smoothly from the peg head position
        # Target an approach vector directly into the hole
        target_approach = hole_pos + np.array([0.0, 0.0, 0.0])
        action_pos = (target_approach - eef_pos) * 15.0
        action_grip = 1.0  # Keep holding

    # Clip actions to [-1, 1] for dx, dy, dz, and grip
    action_pos = np.clip(action_pos, -1.0, 1.0)
    
    action = np.array([action_pos[0], action_pos[1], action_pos[2], action_grip])
    return action
