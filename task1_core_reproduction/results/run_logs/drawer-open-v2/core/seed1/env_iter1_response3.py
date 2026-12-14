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

    # Temperature parameters for exponential shaping
    temp_hand_dist = 0.2
    temp_handle_target = 0.5
    temp_gripper = 2.0

    # Individual components bounded in [0, 1]
    r_hand_close = np.exp(-dist_hand_to_handle / temp_hand_dist)
    r_handle_target = np.exp(-dist_handle_to_target / temp_handle_target)
    r_gripper_closed = np.exp(-gripper_open * temp_gripper)

    # Weighted combination summing to 1 (before shifting)
    # Give highest priority to handle moving to target, then reaching handle, then closing gripper
    raw_reward = 0.5 * r_handle_target + 0.3 * r_hand_close + 0.2 * r_gripper_closed

    # Scale raw_reward from [0, 1] to [-1, 1]
    total_reward = 2.0 * raw_reward - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Scale individual components so their sum equals total_reward
    # We map each [0,1] component to its share of the [-1,1] range: 2 * (weight * component) - weight
    # Let's verify: sum(2 * w_i * c_i - w_i) = 2 * sum(w_i * c_i) - sum(w_i) = 2 * raw_reward - 1 = total_reward.
    w1 = 0.5
    w2 = 0.3
    w3 = 0.2

    comp_handle_target = 2.0 * w1 * r_handle_target - w1
    comp_hand_close = 2.0 * w2 * r_hand_close - w2
    comp_gripper_closed = 2.0 * w3 * r_gripper_closed - w3

    reward_components = {
        "handle_to_target": float(comp_handle_target),
        "hand_to_handle": float(comp_hand_close),
        "gripper_closed": float(comp_gripper_closed),
    }

    return float(total_reward), reward_components
