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
    
    # In the previous attempt, grasp_offset was [0.0, -0.04, 0.02], which caused the gripper
    # to stay stuck at y=0.401 (since hammer y is around 0.415, minus 0.04 kept it off or missed).
    # Let's target directly on top of the hammer handle/center first, then descend.
    
    # Check if we have lifted the hammer or are holding it firmly
    is_lifted = hammer_pos[2] > 0.06
    
    # Distance to hammer center
    dist_to_hammer = np.linalg.norm(eef_pos[:2] - hammer_pos[:2])
    
    # Phase 1: Grasp the hammer
    if not is_lifted:
        # If we are not directly above the hammer horizontally, move above it first
        if dist_to_hammer > 0.02 or eef_pos[2] < hammer_pos[2] + 0.08:
            # Approach from slightly above the hammer
            approach_pos = hammer_pos + np.array([0.0, 0.0, 0.08])
            
            # If close horizontally, descend and close gripper
            if dist_to_hammer < 0.02:
                approach_pos = hammer_pos + np.array([0.0, 0.0, 0.01])
                action[3] = 1.0  # Close gripper
            else:
                action[3] = -1.0 # Open gripper
                
            diff = approach_pos - eef_pos
            action[0:3] = np.clip(diff * 12.0, -1.0, 1.0)
        else:
            # Lift up
            lift_target = hammer_pos + np.array([0.0, 0.0, 0.15])
            diff = lift_target - eef_pos
            action[0:3] = np.clip(diff * 12.0, -1.0, 1.0)
            action[3] = 1.0  # Keep gripper closed
            
    else:
        # Phase 2: Hammer the nail at target_pos
        # Position the hammer head above the nail, then drive downwards powerfully.
        desired_head_pos = target_pos + np.array([0.0, 0.0, 0.12])
        desired_eef_pos = desired_head_pos - np.array([0.16, 0.06, 0.0])
        
        head_dist_xy = np.linalg.norm(hammer_head_pos[:2] - target_pos[:2])
        
        if head_dist_xy > 0.04:
            # Move above the nail
            diff = desired_eef_pos - eef_pos
            action[0:3] = np.clip(diff * 10.0, -1.0, 1.0)
        else:
            # Smash down onto the nail
            smash_head_pos = target_pos + np.array([0.0, 0.0, -0.05])
            smash_eef_pos = smash_head_pos - np.array([0.16, 0.06, 0.0])
            diff = smash_eef_pos - eef_pos
            action[0:3] = np.clip(diff * 15.0, -1.0, 1.0)
            
        # Maintain firm grip on the hammer
        action[3] = 1.0

    return action
