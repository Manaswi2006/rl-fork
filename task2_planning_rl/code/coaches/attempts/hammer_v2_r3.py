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
    
    # Check if we have lifted the hammer or are holding it firmly
    is_lifted = hammer_pos[2] > 0.06
    
    # Distance to hammer center in XY plane
    dist_to_hammer = np.linalg.norm(eef_pos[:2] - hammer_pos[:2])
    
    # Phase 1: Grasp the hammer
    if not is_lifted:
        # We need to make sure the gripper is open first when approaching, 
        # then descend, close, and lift.
        # Let's check height and horizontal distance.
        if dist_to_hammer > 0.03:
            # Move above the hammer with open gripper
            approach_pos = hammer_pos + np.array([0.0, 0.0, 0.08])
            diff = approach_pos - eef_pos
            action[0:3] = np.clip(diff * 12.0, -1.0, 1.0)
            action[3] = -1.0  # Open gripper
        elif eef_pos[2] > hammer_pos[2] + 0.03:
            # Descend onto the hammer
            descend_pos = hammer_pos + np.array([0.0, 0.0, 0.01])
            diff = descend_pos - eef_pos
            action[0:3] = np.clip(diff * 12.0, -1.0, 1.0)
            action[3] = -1.0  # Keep open while descending
        elif gripper > 0.3:
            # Close gripper securely around the hammer
            action[0:3] = np.clip((hammer_pos - eef_pos) * 12.0, -1.0, 1.0)
            action[3] = 1.0  # Close gripper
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
