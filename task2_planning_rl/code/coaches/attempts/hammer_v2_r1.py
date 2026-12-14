import numpy as np
import numpy as np

def policy(observation, target_pos):
    # Extract states from observation
    eef_pos = observation[0:3]
    gripper = observation[3]
    hammer_pos = observation[4:7]
    
    # Hammer head position based on environment description
    hammer_head_pos = hammer_pos + np.array([0.16, 0.06, 0.0])
    
    action = np.zeros(4)
    
    # Distance from EEF to hammer center/handle
    # We want to approach slightly behind/above the hammer center to grasp securely
    grasp_offset = np.array([0.0, -0.04, 0.02])
    grasp_target = hammer_pos + grasp_offset
    
    dist_to_hammer = np.linalg.norm(eef_pos - grasp_target)
    
    # Check if we have successfully lifted the hammer or are holding it firmly
    # The hammer initial z is around 0.03. If hammer_pos[2] > 0.08, we've lifted it.
    is_lifted = hammer_pos[2] > 0.08
    
    # Also check if gripper is closed enough around it
    is_holding = is_lifted or (dist_to_hammer < 0.03 and observation[3] < 0.2)

    if not is_holding:
        # Phase 1: Approach and grasp the hammer
        if dist_to_hammer > 0.03:
            # Move towards grasp target with open gripper
            diff = grasp_target - eef_pos
            action[0:3] = np.clip(diff * 10.0, -1.0, 1.0)
            action[3] = -1.0  # Open gripper
        else:
            # Reached the hammer, now close gripper and lift slightly
            lift_target = hammer_pos + np.array([0.0, 0.0, 0.12])
            diff = lift_target - eef_pos
            action[0:3] = np.clip(diff * 10.0, -1.0, 1.0)
            action[3] = 1.0  # Close gripper
    else:
        # Phase 2: Hammer the nail at target_pos
        # We need to swing the hammer head onto the nail (target_pos)
        # Position the hammer head above the nail first, then drive downwards powerfully.
        
        desired_head_pos = target_pos + np.array([0.0, 0.0, 0.12])
        desired_eef_pos = desired_head_pos - np.array([0.16, 0.06, 0.0])
        
        head_dist = np.linalg.norm(hammer_head_pos[:2] - target_pos[:2])
        
        if head_dist > 0.04:
            # Move above the nail
            diff = desired_eef_pos - eef_pos
            action[0:3] = np.clip(diff * 8.0, -1.0, 1.0)
        else:
            # Smash down onto the nail
            smash_head_pos = target_pos + np.array([0.0, 0.0, -0.05])
            smash_eef_pos = smash_head_pos - np.array([0.16, 0.06, 0.0])
            diff = smash_eef_pos - eef_pos
            action[0:3] = np.clip(diff * 15.0, -1.0, 1.0)
            
        # Maintain firm grip on the hammer
        action[3] = 1.0

    return action
