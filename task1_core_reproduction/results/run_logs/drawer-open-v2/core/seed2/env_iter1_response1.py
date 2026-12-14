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

    # Define temperatures for exponential components
    temp_hand_dist = 0.2
    temp_handle_target = 0.5

    # 1. Reaching reward: high when end-effector is close to the handle
    r_hand_close = np.exp(-dist_hand_to_handle / temp_hand_dist)

    # 2. Progress reward: high when the drawer handle is close to the target
    r_handle_target = np.exp(-dist_handle_to_target / temp_handle_target)

    # 3. Action penalty / smoothness or gripping bonus
    # Encourage closing the gripper (gripper_open close to 0) only when close to the handle, 
    # or just give a mild shaping for keeping the gripper closed.
    # Let's use a simple penalty for large useless actions or open gripper.
    r_gripper = 1.0 - gripper_open  # Higher when closed

    # Combine components with weights such that the raw sum falls nicely, 
    # and then map/clip the total reward strictly to [-1, 1].
    # To strictly ensure sum of components equals total reward, 
    # we compute the components directly as fractions of the final [-1, 1] reward.
    
    # Let's define a combined raw score in [0, 1]
    # Reaching and gripping matter initially, handle_to_target matters as it opens.
    raw_score = 0.2 * r_hand_close + 0.2 * r_gripper + 0.6 * r_handle_target
    
    # Map [0, 1] to [-1, 1]
    total_reward = 2.0 * raw_score - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Split total reward proportionally into components to satisfy consistency:
    # sum(reward_components.values()) == total_reward
    sum_raw = (0.2 * r_hand_close) + (0.2 * r_gripper) + (0.6 * r_handle_target)
    if sum_raw > 1e-6:
        w_hc = (0.2 * r_hand_close) / sum_raw
        w_gr = (0.2 * r_gripper) / sum_raw
        w_ht = (0.6 * r_handle_target) / sum_raw
    else:
        w_hc = w_gr = w_ht = 1.0 / 3.0

    r_hand_close_comp = total_reward * w_hc
    r_gripper_comp = total_reward * w_gr
    r_handle_target_comp = total_reward * w_ht

    reward_components = {
        "hand_to_handle": r_hand_close_comp,
        "gripper_closed": r_gripper_comp,
        "handle_to_target": r_handle_target_comp,
    }

    return total_reward, reward_components
