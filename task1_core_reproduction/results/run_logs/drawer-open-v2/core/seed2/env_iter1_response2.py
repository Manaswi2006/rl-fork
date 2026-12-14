import numpy as np
def reward_function(observation, action, target_pos):
    # Extract relevant components from observation
    # observation = [pos_hand_xyz(3), gripper_open_norm(1), first_obj_pos_xyz(3), first_obj_quat(4)]
    pos_hand = observation[0:3]         # End-effector position (x,y,z)
    gripper_open = observation[3]       # Gripper opening, normalized (0 closed, 1 open)
    first_obj_pos = observation[4:7]    # Drawer handle position (x,y,z)

    # Distances
    dist_hand_to_handle = np.linalg.norm(pos_hand - first_obj_pos)
    dist_handle_to_target = np.linalg.norm(first_obj_pos - target_pos)

    # Temperature parameters for shaping
    temp_hand_dist = 0.2
    temp_handle_target = 0.5

    # 1. Reaching reward: high when hand is close to handle
    r_hand_close = np.exp(-dist_hand_to_handle / temp_hand_dist)

    # 2. Opening reward: high when drawer handle is close to target position
    r_handle_target = np.exp(-dist_handle_to_target / temp_handle_target)

    # 3. Gripper action penalty / reward: encourage closing gripper (gripper_open close to 0)
    # Using a smooth penalty for wide open gripper when far from handle, or just gentle incentive
    r_gripper = 1.0 - gripper_open

    # Combine components with strict weighting such that total sum is strictly in [-1, 1]
    # Let's construct raw score in [0, 1] and then map to [-1, 1] or directly keep sum in [-1, 1].
    # Component breakdown summing directly to total_reward:
    # We want total_reward = w1 * r_handle_target + w2 * r_hand_close + w3 * r_gripper mapped to [-1, 1].
    
    # Let's define individual components such that each is bounded and their sum forms the total reward in [-1, 1].
    # Weights: 0.6 for handle to target (main task), 0.3 for hand to handle, 0.1 for gripper state.
    # To make them strictly match [-1, 1], let's compute a base reward in [0, 1] and scale, 
    # but the individual components must sum exactly to the total reward.

    # Base components in [0, 1]
    comp_target = r_handle_target                     # weight 0.5
    comp_reach = r_hand_close                         # weight 0.3
    comp_grip = np.clip(1.0 - gripper_open, 0.0, 1.0) # weight 0.2

    # Weighted sum in [0, 1]
    weighted_sum = 0.5 * comp_target + 0.3 * comp_reach + 0.2 * comp_grip

    # Map from [0, 1] to [-1, 1]
    total_reward = 2.0 * weighted_sum - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # To ensure exact consistency (sum of components equals total_reward), 
    # we can scale each component linearly so their sum matches total_reward.
    # Alternatively, define the components directly as fractions of total_reward:
    scale_factor = total_reward / (0.5 + 0.3 + 0.2) # since max sum of components is 1.0, wait:
    
    # Let's construct individual components that sum to total_reward directly:
    # Since weighted_sum is in [0, 1], total_reward = 2 * weighted_sum - 1 = weighted_sum - (1 - weighted_sum) ... 
    # Simpler approach: define components that naturally sum to total_reward.
    
    r_handle_comp = 0.5 * (2.0 * comp_target - 1.0)
    r_reach_comp = 0.3 * (2.0 * comp_reach - 1.0)
    r_grip_comp = 0.2 * (2.0 * comp_grip - 1.0)

    total_reward = r_handle_comp + r_reach_comp + r_grip_comp
    total_reward = np.clip(total_reward, -1.0, 1.0)

    reward_components = {
        "handle_to_target": r_handle_comp,
        "hand_to_handle": r_reach_comp,
        "gripper_closed": r_grip_comp,
    }

    return total_reward, reward_components
