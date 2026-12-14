import numpy as np
def reward_function(observation, action, target_pos):
    # Extract relevant components from observation
    # observation = [pos_hand_xyz(3), gripper_open_norm(1), first_obj_pos_xyz(3), first_obj_quat(4)]
    pos_hand = observation[0:3]         # End-effector position (x,y,z)
    gripper_open = observation[3]       # Gripper opening, normalized (0 closed, 1 open)
    first_obj_pos = observation[4:7]    # Drawer handle position (x,y,z)

    # Compute distances
    dist_hand_to_handle = np.linalg.norm(pos_hand - first_obj_pos)
    dist_handle_to_target = np.linalg.norm(first_obj_pos - target_pos)

    # Temperatures for exponential shaping (strictly positive)
    temp_hand_dist = 0.2
    temp_handle_target = 0.5

    # 1. Reaching reward: exponential decay of distance between hand and handle
    r_hand_close = np.exp(-dist_hand_to_handle / temp_hand_dist)

    # 2. Progress reward: exponential decay of distance between handle and target position
    r_handle_target = np.exp(-dist_handle_to_target / temp_handle_target)

    # 3. Action / Gripper penalty: encourage small change actions or keeping gripper closed
    # Using action magnitude to penalize erratic movement, bounded in [0, 1]
    action_penalty = np.exp(-np.linalg.norm(action[:3]) / 0.5)

    # Combine components directly into [0, 1] range without complex post-scaling tricks 
    # that caused identical component values in the previous iteration.
    # Weights sum to 1.0
    raw_reward = 0.4 * r_handle_target + 0.4 * r_hand_close + 0.2 * action_penalty

    # Map raw_reward from [0, 1] to [-1, 1]
    total_reward = 2.0 * raw_reward - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Distribute the total reward consistently among components so their sum equals total_reward
    comp_weight_1 = 0.4 * (2.0 * r_handle_target - 1.0)
    comp_weight_2 = 0.4 * (2.0 * r_hand_close - 1.0)
    comp_weight_3 = 0.2 * (2.0 * action_penalty - 1.0)

    reward_components = {
        "handle_to_target": float(comp_weight_1),
        "hand_to_handle": float(comp_weight_2),
        "action_smoothness": float(comp_weight_3),
    }

    return float(total_reward), reward_components
