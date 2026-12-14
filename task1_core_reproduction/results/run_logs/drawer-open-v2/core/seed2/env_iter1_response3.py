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

    # Temperatures for exponential shaping (strictly defined inside the function)
    temp_hand_dist = 0.2
    temp_handle_target = 0.5

    # 1. Reaching reward: exponential decay of distance between hand and handle
    r_hand_close = np.exp(-dist_hand_to_handle / temp_hand_dist)

    # 2. Progress reward: how close the drawer handle is to the target position
    r_handle_target = np.exp(-dist_handle_to_target / temp_handle_target)

    # 3. Gripper action reward: Encourage the agent to close the gripper slightly when near the handle,
    # or keep it closed. We can reward a low gripper_open value when close to the handle.
    # If hand is close, reward closing the gripper (gripper_open close to 0).
    # Let's formulate it smoothly: r_grip = (1.0 - gripper_open) * r_hand_close
    r_gripper = (1.0 - gripper_open) * r_hand_close

    # Combine components to form a total reward in [0, 1] range
    # Task completion relies heavily on pulling the handle to the target, and initially reaching & gripping it.
    raw_reward = 0.6 * r_handle_target + 0.2 * r_hand_close + 0.2 * r_gripper

    # Scale raw_reward from [0, 1] to [-1, 1] to strictly fit the required output range
    total_reward = 2.0 * raw_reward - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Correspondingly scale individual components so that their sum equals total_reward
    # total_reward = 2 * (0.6 * r_handle_target + 0.2 * r_hand_close + 0.2 * r_gripper) - 1
    # We can distribute the constant -1 across components or assign it to one, 
    # but a linear scaling of components is cleaner:
    r_handle_target_comp = 2.0 * 0.6 * r_handle_target - 0.4  # sum of constants = -1: -0.6 - 0.2 - 0.2 = -1
    r_hand_close_comp = 2.0 * 0.2 * r_hand_close - 0.3
    r_gripper_comp = 2.0 * 0.2 * r_gripper - 0.3

    # Let's ensure exact consistency: sum of components == total_reward
    # Alternatively, scale the positive components proportionally:
    component_sum = (0.6 * r_handle_target + 0.2 * r_hand_close + 0.2 * r_gripper)
    if component_sum > 1e-6:
        r_handle_target_comp = (0.6 * r_handle_target / component_sum) * (total_reward + 1.0) - 0.5
        r_hand_close_comp = (0.2 * r_hand_close / component_sum) * (total_reward + 1.0) - 0.25
        r_gripper_comp = (0.2 * r_gripper / component_sum) * (total_reward + 1.0) - 0.25
    else:
        r_handle_target_comp = total_reward / 3.0
        r_hand_close_comp = total_reward / 3.0
        r_gripper_comp = total_reward / 3.0

    reward_components = {
        "handle_to_target": r_handle_target_comp,
        "hand_to_handle": r_hand_close_comp,
        "gripper_closed": r_gripper_comp,
    }

    # Final sanity check to guarantee exact summation
    diff = total_reward - sum(reward_components.values())
    if abs(diff) > 1e-7:
        reward_components["handle_to_target"] += diff

    return total_reward, reward_components
