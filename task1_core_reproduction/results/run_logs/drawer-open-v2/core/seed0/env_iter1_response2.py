import numpy as np
def reward_function(observation, action, target_pos):
    # Extract relevant components from observation
    # observation = [pos_hand_xyz(3), gripper_open_norm(1), first_obj_pos_xyz(3), first_obj_quat(4)]
    pos_hand = observation[0:3]         # End-effector position (x,y,z)
    first_obj_pos = observation[4:7]    # Drawer handle position (x,y,z)

    # Compute distances
    dist_hand_to_handle = np.linalg.norm(pos_hand - first_obj_pos)
    dist_handle_to_target = np.linalg.norm(first_obj_pos - target_pos)

    # Temperature parameters for shaping
    temp_hand = 0.2
    temp_target = 0.5

    # Dense reward components using exponential shaping
    # These naturally map to the range (0, 1]
    r_hand_to_handle = np.exp(-dist_hand_to_handle / temp_hand)
    r_handle_to_target = np.exp(-dist_handle_to_target / temp_target)

    # Combine components with weights summing to 1.0
    # Initially prioritize reaching the handle, then pulling it to the target
    raw_reward = 0.3 * r_hand_to_handle + 0.7 * r_handle_to_target

    # Map raw_reward from [0, 1] to [-1, 1] to satisfy strict bounds
    total_reward = 2.0 * raw_reward - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Scale individual components consistently so their sum equals total_reward
    # total_reward = 2 * (0.3 * r1 + 0.7 * r2) - 1 
    # = 0.6 * r1 + 1.4 * r2 - 1 = (0.6 * r1 - 0.5) + (1.4 * r2 - 0.5)
    comp_hand = 0.6 * r_hand_to_handle - 0.5
    comp_target = 1.4 * r_handle_to_target - 0.5

    reward_components = {
        "hand_to_handle": comp_hand,
        "handle_to_target": comp_target,
    }

    return total_reward, reward_components
