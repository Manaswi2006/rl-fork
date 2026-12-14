import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components
    # observation = [x_hand, y_hand, z_hand, gripper_open, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Distances
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    
    # Previous reward had large magnitudes because it was summed over the episode horizon 
    # without proper bounded scaling and potential clipping issues.
    # Let's design a tightly bounded, smooth reward in [-1, 1] per step, 
    # or strictly balance components to be well within [-0.5, 0.5] each.

    # Temperature parameters
    temp_hand_obj = 0.2
    temp_obj_target = 0.3

    # Shape rewards to be strictly between 0 and 0.5
    # When hand is on the object, r_hand_obj -> 0.5
    r_hand_to_obj = 0.5 * np.exp(-dist_hand_to_obj / temp_hand_obj)
    
    # When object is at the target, r_obj_target -> 0.5
    r_obj_to_target = 0.5 * np.exp(-dist_obj_to_target / temp_obj_target)
    
    # Total reward per step is strictly bounded between 0 and 1.0
    reward = r_hand_to_obj + r_obj_to_target
    
    # Clip just to be completely safe
    reward = np.clip(reward, 0.0, 1.0)
    
    reward_components = {
        "r_hand_to_obj": r_hand_to_obj,
        "r_obj_to_target": r_obj_to_target,
    }
    
    return reward, reward_components
