import numpy as np
import numpy as np

def policy(observation, target_pos):
    # Extract states from observation
    eef_pos = observation[0:3]
    gripper = observation[3]
    hammer_pos = observation[4:7]
    
    # Estimate hammer head position based on environment description
    # hammer_head_pos = first_obj_pos + np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + np.array([0.16, 0.06, 0.0])
    
    # The nail target position is given by target_pos.
    # The task requires:
    # 1. Reach the hammer handle / body
    # 2. Grasp the hammer
    # 3. Use the hammer head to strike the nail (target_pos)
    
    # Let's define phases based on positions
    # If the hammer is far from the target (not yet hammered), or we need to grasp it first.
    
    # Check if we are holding the hammer (approximate check: eef close to hammer and z close)
    holding_distance = np.linalg.norm(eef_pos - hammer_pos)
    
    # Phase 1: Reach and grasp hammer if we are not holding it yet
    # We consider holding if eef is very close to hammer and gripper is closed (or closing)
    # Actually, we can check distance to hammer. If distance > 0.05, move to hammer.
    
    action = np.zeros(4)
    
    if holding_distance > 0.04 and hammer_pos[2] < target_pos[2] + 0.15:
        # Move above/to the hammer handle
        # Hammer handle is slightly offset from hammer_pos
        grasp_target = hammer_pos + np.array([0.0, 0.0, 0.02])
        
        # If we are above, move down
        if abs(eef_pos[0] - grasp_target[0]) < 0.03 and abs(eef_pos[1] - grasp_target[1]) < 0.03:
            grasp_target = hammer_pos + np.array([0.0, 0.0, -0.01])
            action[3] = 1.0  # Close gripper
        else:
            action[3] = -1.0 # Open gripper
            
        diff = grasp_target - eef_pos
        action[0:3] = np.clip(diff * 10.0, -1.0, 1.0)
        
    else:
        # Phase 2: Hammer the nail
        # We want to swing the hammer head into the nail (target_pos)
        # Hammer head pos should move towards target_pos
        
        # Let's position the hammer head above the nail, then drive it down onto the nail
        # Target for hammer head is target_pos (where the nail is)
        
        # Calculate where the end-effector needs to be so that the hammer head hits the target
        # hammer_head_pos = eef_pos + offset_to_hammer + [0.16, 0.06, 0.0] approximately, 
        # but simpler: drive hammer_head_pos directly towards target_pos with some overshooting for impact.
        
        # If hammer head is above the nail, smash down. Otherwise, move above nail first.
        head_to_target = target_pos - hammer_head_pos
        
        # Keep grip closed
        action[3] = 1.0
        
        # If lateral alignment with nail is not close enough, align first, else smash down
        lateral_dist = np.linalg.norm(head_to_target[:2])
        
        if lateral_dist > 0.05:
            # Move hammer head above the nail
            desired_head_pos = target_pos + np.array([0.0, 0.0, 0.10])
            desired_eef_pos = desired_head_pos - np.array([0.16, 0.06, 0.0])
            diff = desired_eef_pos - eef_pos
            action[0:3] = np.clip(diff * 8.0, -1.0, 1.0)
        else:
            # Smash down onto the nail!
            desired_head_pos = target_pos + np.array([0.0, 0.0, -0.05])
            desired_eef_pos = desired_head_pos - np.array([0.16, 0.06, 0.0])
            diff = desired_eef_pos - eef_pos
            action[0:3] = np.clip(diff * 15.0, -1.0, 1.0)
            
    return action
