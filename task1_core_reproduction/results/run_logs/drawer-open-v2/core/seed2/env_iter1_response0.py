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

    # Temperatures for exponential shaping
    temp_hand_dist = 0.2
    temp_handle_target = 0.5

    # 1. Reaching reward: high when hand is close to the handle
    r_hand_close = np.exp(-dist_hand_to_handle / temp_hand_dist)

    # 2. Progress reward: high when the drawer handle is close to the target position
    r_handle_target = np.exp(-dist_handle_to_target / temp_handle_target)

    # 3. Action / Gripper penalty to prevent erratic behavior
    r_action_penalty = -0.05 * np.sum(np.square(action))

    # Combine components such that the total raw sum lies within a stable range, 
    # then map strictly to [-1, 1] using tanh or linear clipping.
    # Here let's weight progress most heavily, then reaching, then action penalty.
    raw_reward = 0.5 * r_handle_target + 0.3 * r_hand_close + 0.2 * r_action_penalty

    # Since r_handle_target and r_hand_close are in [0, 1] and action penalty is negative,
    # raw_reward roughly falls into [-0.1, 0.8]. Let's map it cleanly to [-1, 1].
    total_reward = np.clip(2.0 * raw_reward - 1.0, -1.0, 1.0)

    # Distribute the total_reward proportionately among components to ensure exact summation
    comp_sum = (0.5 * r_handle_target) + (0.3 * r_hand_close) + (0.2 * (r_action_penalty + 1.0))
    if comp_sum > 1e-6:
        w1 = (0.5 * r_handle_target) / comp_sum
        w2 = (0.3 * r_hand_close) / comp_sum
        w3 = (0.2 * (r_action_penalty + 1.0)) / comp_sum
    else:
        w1, w2, w3 = 1/3, 1/3, 1/3

    r_handle_target_final = total_reward * w1
    r_hand_close_final = total_reward * w2
    r_action_final = total_reward * w3

    reward_components = {
        "handle_to_target": r_handle_target_final,
        "hand_to_handle": r_hand_close_final,
        "action_penalty": r_action_final,
    }

    return total_reward, reward_components
