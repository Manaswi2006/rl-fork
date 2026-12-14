import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components
    # observation = [x_hand, y_hand, z_hand, gripper_open, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Distance from object to target (hole)
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    
    # Distance from hand to object
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    
    # Temperature parameters for exponential scaling
    # Increased temperatures to smooth gradients over larger distances
    temp_obj_to_target = 0.3
    temp_hand_to_obj = 0.3
    
    # Transformed components strictly bounded in [0, 1]
    # We want to encourage the hand to get close to the cube, and the cube to get close to the target
    r_hand_to_obj = np.exp(-dist_hand_to_obj / temp_hand_to_obj)
    r_obj_to_target = np.exp(-dist_obj_to_target / temp_obj_to_target)
    
    # Scale components so their sum is strictly in [-1, 1]
    # Here, each component is in [0, 0.5], so total reward is in [0, 1]
    r_hand_scaled = 0.5 * r_hand_to_obj
    r_target_scaled = 0.5 * r_obj_to_target
    
    reward = r_hand_scaled + r_target_scaled
    
    # Clip just in case
    reward = np.clip(reward, -1.0, 1.0)
    
    reward_components = {
        "hand_to_cube": r_hand_scaled,
        "cube_to_target": r_target_scaled,
    }
    
    return reward, reward_components
