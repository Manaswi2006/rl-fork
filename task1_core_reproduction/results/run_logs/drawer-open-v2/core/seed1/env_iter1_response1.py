import numpy as np
def reward_function(observation, action, target_pos):
    # Extract relevant components from observation
    pos_hand = observation[0:3]         # End-effector position (x,y,z)
    gripper_open = observation[3]       # Gripper opening, normalized (0 closed, 1 open)
    first_obj_pos = observation[4:7]    # Drawer handle position (x,y,z)

    # Compute distances
    dist_hand_to_handle = np.linalg.norm(pos_hand - first_obj_pos)
    dist_handle_to_target = np.linalg.norm(first_obj_pos - target_pos)

    # Define temperature parameters for exponential scaling
    temp_hand_dist = 0.2
    temp_handle_target = 0.5

    # Sub-reward 1: Reaching the handle
    r_hand_close = np.exp(-dist_hand_to_handle / temp_hand_dist)

    # Sub-reward 2: Opening the drawer towards the target
    r_handle_target = np.exp(-dist_handle_to_target / temp_handle_target)

    # Sub-reward 3: Gripper action consistency (encourage holding/closing slightly)
    # Using action[3] (gripper torque) or gripper_open state directly
    r_gripper = 1.0 - np.clip(gripper_open, 0.0, 1.0)

    # Combine components with strict weighting to lie in [0, 1]
    # 50% for pulling/opening the drawer, 30% for reaching the handle, 20% for gripper state
    raw_reward = 0.5 * r_handle_target + 0.3 * r_hand_close + 0.2 * r_gripper

    # Scale raw_reward from [0, 1] to [-1, 1] to strictly fit the required range
    total_reward = 2.0 * raw_reward - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Define individual reward components that strictly sum up to total_reward
    # We proportionally scale each sub-reward to sum to total_reward
    comp_target = 0.5 * (2.0 * r_handle_target - 1.0)
    comp_reach = 0.3 * (2.0 * r_hand_close - 1.0)
    comp_gripper = 0.2 * (2.0 * r_gripper - 1.0)

    reward_components = {
        "handle_to_target": comp_target,
        "hand_to_handle": comp_reach,
        "gripper_closed": comp_gripper,
    }

    # Ensure precise consistency
    component_sum = comp_target + comp_reach + comp_gripper
    if abs(component_sum - total_reward) > 1e-5:
        # Fallback to evenly distributing if any floating point mismatch occurs
        diff = total_reward - component_sum
        reward_components["handle_to_target"] += diff

    return total_reward, reward_components
