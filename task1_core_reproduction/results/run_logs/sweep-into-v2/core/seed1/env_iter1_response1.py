import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components
    # observation = [x_hand, y_hand, z_hand, gripper_open, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Distances
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    
    # The previous reward components had magnitudes in the hundreds because they were summed per timestep without scaling or bounding per-step rewards into a proper range.
    # To fix this, we will define bounded per-step rewards in [0, 1] and then scale the sum or weight them properly, 
    # ensuring the final total reward is strictly bounded within [-1, 1].
    
    temp_hand_to_obj = 0.2
    temp_obj_to_target = 0.5
    
    # Dense shaping rewards bounded in [0, 1]
    r_hand_to_obj = np.exp(-dist_hand_to_obj / temp_hand_to_obj)
    r_obj_to_target = np.exp(-dist_obj_to_target / temp_obj_to_target)
    
    # Combine into a single per-step reward, then scale down so the episodic total remains well-behaved, 
    # or directly map to [-1, 1]. Let's weight them so the agent prioritizes moving to the object, then pushing it to the target.
    # To strictly enforce the total reward to be in [-1, 1] *at every timestep*:
    # Let's combine them into a normalized range [-1, 1].
    
    # For instance, a combined progress metric:
    # We want hand close to object when object is far from target, and object close to target.
    # Let's make total per-step reward live in [-1, 0] or [0, 1]. 
    # Let's use a weighted sum that maps smoothly to [0, 1] and subtract 0.5 to center it, or simply use a weighted average:
    
    combined = 0.3 * r_hand_to_obj + 0.7 * r_obj_to_target
    # combined is in [0, 1]. Let's map it to [-1, 1] or keep it in [0, 1] (since [-1, 1] is the constraint, [0, 1] is valid).
    # Let's scale it to [-1, 1] to provide both positive and negative feedback:
    reward = 2.0 * combined - 1.0
    
    # Split the reward consistently into components that sum up to `reward`:
    # reward = (0.6 * r_hand_to_obj - 0.5) + (1.4 * r_obj_to_target - 0.5) = 2.0 * combined - 1.0
    r_hand_comp = 0.6 * r_hand_to_obj - 0.5
    r_target_comp = 1.4 * r_obj_to_target - 0.5
    
    total_reward = r_hand_comp + r_target_comp
    total_reward = np.clip(total_reward, -1.0, 1.0)
    
    reward_components = {
        "hand_to_cube": r_hand_comp,
        "cube_to_target": r_target_comp,
    }
    
    return total_reward, reward_components
