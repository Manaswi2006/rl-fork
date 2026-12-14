import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components
    # observation = [x_hand, y_hand, z_hand, gripper_open, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Distances
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    
    # Temperature parameters for exponential scaling
    # Increased scale so gradients are smoother and span a proper range
    temp_obj_to_target = 0.3
    temp_hand_to_obj = 0.2
    
    # Normalized components to map tightly into [-0.5, 0.5] range
    # When distance is large, exp approaches 0 -> component approaches -0.5
    # When distance is 0, exp is 1 -> component approaches +0.5
    r_obj_to_target = np.exp(-dist_obj_to_target / temp_obj_to_target) - 0.5
    r_hand_to_obj = np.exp(-dist_hand_to_obj / temp_hand_to_obj) - 0.5
    
    # Sum components such that total reward is strictly bounded within [-1.0, 1.0]
    reward = r_obj_to_target + r_hand_to_obj
    
    # Clip just to be mathematically safe
    reward = np.clip(reward, -1.0, 1.0)
    
    reward_components = {
        "cube_to_target": r_obj_to_target,
        "hand_to_cube": r_hand_to_obj,
    }
    
    return reward, reward_components
