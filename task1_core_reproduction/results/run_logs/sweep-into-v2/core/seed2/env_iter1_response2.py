import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for sweeping a green cube into a hole using the robot end-effector.
    
    Inputs:
    - observation: 6-tuple/array of [x_hand, y_hand, z_hand, gripper_open, x_obj, y_obj, z_obj, qx, qy, qz, qw]
    - action: 2-tuple/array of [delta_x, delta_y, delta_z, gripper_torque]
    - target_pos: 3D position of the hole/target
    
    Returns:
    - total_reward: float constrained to [-1, 1]
    - reward_components: dictionary of individual reward components
    """
    # Unpack observation components
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Calculate distances
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    
    # Temperature parameters for exponential scaling
    temp_hand = 0.2
    temp_target = 0.5
    
    # Normalized and shaped components mapped strictly to [0, 1] ranges
    # 1. Reaching reward: close to 1 when hand is near the object, 0 otherwise
    r_hand_to_obj = np.exp(-dist_hand_to_obj / temp_hand)
    
    # 2. Sweeping/Progress reward: close to 1 when object is at the target, 0 otherwise
    r_obj_to_target = np.exp(-dist_obj_to_target / temp_target)
    
    # Combine components with weights such that the sum is strictly bounded in [-1, 1]
    # Let's allocate 0.3 weight to reaching and 0.7 weight to pushing the cube to the target.
    # To keep total reward in [-1, 1], we can sum them directly if each is in [0, 1] and we weight them properly, 
    # or center them around [-0.5, 0.5]. 
    # Let's use a weighted average that sums to a range within [-1, 1]:
    # e.g., total = 0.3 * r_hand_to_obj + 0.7 * r_obj_to_target, which ranges from [0, 1].
    # To use negative rewards as well or strictly balance, let's map each component to [-0.5, 0.5]:
    
    comp_hand = 0.5 * r_hand_to_obj
    comp_target = 0.5 * r_obj_to_target
    
    total_reward = comp_hand + comp_target
    
    # Clip just to be mathematically safe
    total_reward = np.clip(total_reward, -1.0, 1.0)
    
    reward_components = {
        "hand_to_cube": comp_hand,
        "cube_to_target": comp_target,
    }
    
    return total_reward, reward_components
