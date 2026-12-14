import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for sweeping a green cube into a hole with the robot end-effector.
    Task scores are 0, indicating the previous reward design failed to guide the policy effectively.
    The components 'cube_to_target' and 'hand_to_cube' had large magnitudes and were not properly bounded.
    
    We will redesign the reward to be strictly bounded between [-1, 1] by using normalized 
    exponential distance rewards and ensure the sum matches the total reward.
    """
    
    # Unpack observation components
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Distances
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    
    # Temperature parameters for scaling
    temp_obj = 0.3
    temp_hand = 0.2
    
    # Bounded components in range [0, 0.5] each, so their sum is in [0, 1]
    # We want to maximize proximity of object to target, and hand to object.
    r_obj_to_target = 0.5 * np.exp(-dist_obj_to_target / temp_obj)
    r_hand_to_obj = 0.5 * np.exp(-dist_hand_to_obj / temp_hand)
    
    # Total reward in [0, 1], let's shift/scale to [-0.5, 0.5] or keep in [0, 1] 
    # To use full [-1, 1] range: 
    # Let's map each to [-0.5, 0.5] such that sum is in [-1, 1].
    r_obj_comp = np.exp(-dist_obj_to_target / temp_obj) - 0.5      # range [-0.5, 0.5]
    r_hand_comp = np.exp(-dist_hand_to_obj / temp_hand) - 0.5    # range [-0.5, 0.5]
    
    total_reward = r_obj_comp + r_hand_comp
    
    # Ensure strict clipping to [-1, 1]
    total_reward = np.clip(total_reward, -1.0, 1.0)
    
    reward_components = {
        "cube_to_target": r_obj_comp,
        "hand_to_cube": r_hand_comp,
    }
    
    return total_reward, reward_components
