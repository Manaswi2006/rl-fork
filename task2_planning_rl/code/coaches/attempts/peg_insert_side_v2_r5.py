import numpy as np
import numpy as np

def policy(observation, target_pos):
    # Extract states from observation
    ee_pos = observation[0:3]
    gripper = observation[3]
    peg_pos = observation[4:7]
    
    # The environment description states:
    # "peg_head_position = first_obj_pos + np.array([-0.12, 0, 0])"
    peg_head_pos = peg_pos + np.array([-0.12, 0, 0])
    
    # We want to grasp the peg head. The end-effector needs to be at the peg head.
    # Let's define phases based on distance to the peg head and whether we have grasped/lifted it.
    
    dist_to_peg_head = np.linalg.norm(ee_pos - peg_head_pos)
    
    # Check if we are close to the peg head and low enough to grasp
    # The peg head is at some z (~0.025 or higher if lifted).
    # If the gripper is closed and we are holding it, we can move to the target.
    # A robust way without memory is checking if the end-effector is very close to the peg head
    # AND our grip is closed (or we command close when close).
    
    action = np.zeros(4)
    
    # Let's check distance between peg head and target hole
    dist_peg_to_target = np.linalg.norm(peg_head_pos - target_pos)
    
    # Phase 1: Reach above the peg head first to align properly in X-Y, then move down.
    # Or simply track a 3D waypoint: 
    # If we are not holding the peg yet (peg is on table, z approx 0.025):
    if peg_head_pos[2] < 0.05 and dist_peg_to_target > 0.05:
        # We need to grasp the peg head.
        # Target position for EE to grasp: exactly at peg_head_pos
        # Let's approach from slightly above if we are far in X-Y, else go straight to peg_head_pos.
        xy_dist = np.linalg.norm(ee_pos[:2] - peg_head_pos[:2])
        
        if xy_dist > 0.03:
            # Move above the peg head first
            waypoint = peg_head_pos + np.array([0.0, 0.0, 0.05])
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = -1.0 # Open gripper
        elif ee_pos[2] > peg_head_pos[2] + 0.02:
            # Move straight down onto the peg head
            waypoint = peg_head_pos
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = -1.0 # Open gripper
        else:
            # Close enough to grasp! Move to peg head and close gripper.
            action[0:3] = (peg_head_pos - ee_pos) * 15.0
            action[3] = 1.0 # Close gripper
    else:
        # Phase 2: Peg is lifted or we are ready to move it to the target hole.
        # To insert the peg into the hole (target_pos), the peg_head_pos should align with target_pos.
        # Therefore, the end-effector should be offset from target_pos by the same vector as peg_head to ee,
        # or more simply, drive peg_head_pos directly towards target_pos by moving EE so that peg_head_pos = target_pos.
        # Since peg_head_pos = ee_pos (when grasped), we can just drive ee_pos towards target_pos!
        
        waypoint = target_pos
        action[0:3] = (waypoint - ee_pos) * 15.0
        action[3] = 1.0 # Keep gripper closed

    action = np.clip(action, -1.0, 1.0)
    return action
