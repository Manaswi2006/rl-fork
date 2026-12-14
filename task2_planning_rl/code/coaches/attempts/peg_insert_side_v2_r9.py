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
    
    # Let's inspect the condition for switching to Phase 2 (insertion).
    # Since peg_head_pos[2] might be noisy or never quite reach 0.04 without correct grasping,
    # let's use a robust geometric condition: if the hand is very close to the peg head 
    # AND we are above a certain height (meaning we lifted it), OR we check distance to target.
    # Actually, a stateless check for whether we have the peg lifted:
    # If the hand is close to the peg head AND peg_head_pos[2] > 0.035:
    is_lifted = (peg_head_pos[2] > 0.035) and (np.linalg.norm(ee_pos - peg_head_pos) < 0.05)
    
    if is_lifted:
        # Phase 2: Insert the peg into the target hole.
        # Drive end-effector directly towards the target hole.
        action[0:3] = (target_pos - ee_pos) * 15.0
        action[3] = 1.0  # Keep gripper firmly closed
    else:
        # Phase 1: Approach, grasp, and lift the peg head.
        # Notice in previous failures: `xy_dist > 0.025` or `z_diff > 0.015` might have kept the 
        # policy in step 1 or 2 (open gripper) for too long, or never triggered the close condition 
        # because `z_diff` wasn't small enough or xy_dist was slightly larger.
        # Let's simplify into clear positional stages with generous tolerances.
        
        xy_dist = np.linalg.norm(ee_pos[:2] - peg_head_pos[:2])
        
        if xy_dist > 0.04:
            # Stage 1: Move above the peg head
            waypoint = peg_head_pos + np.array([0.0, 0.0, 0.08])
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = -1.0  # Open gripper
        elif ee_pos[2] > peg_head_pos[2] + 0.02:
            # Stage 2: Move straight down onto the peg head
            waypoint = peg_head_pos + np.array([0.0, 0.0, 0.0])
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = -1.0  # Open gripper
        else:
            # Stage 3: Close gripper and lift up
            waypoint = peg_head_pos + np.array([0.0, 0.0, 0.15])
            action[0:3] = (waypoint - ee_pos) * 15.0
            action[3] = 1.0  # Close gripper to grasp the peg!

    action = np.clip(action, -1.0, 1.0)
    return action
