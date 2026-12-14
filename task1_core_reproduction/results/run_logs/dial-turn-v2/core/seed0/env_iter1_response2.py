import numpy as np
def reward_function(observation, action, target_pos):
    # Extract components from observation
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj]
    pos_eef = observation[0:3]
    obj_pos = observation[4:7]

    # Temperature parameters for exponential transformations
    temp_pos = 5.0
    temp_target = 2.0

    # 1. End-effector to dial proximity reward
    dist_eef_obj = np.linalg.norm(pos_eef - obj_pos)
    r_pos = np.exp(-temp_pos * dist_eef_obj)  # ranges in (0, 1]

    # 2. Dial to target position reward (since the target_pos is fixed, measure distance)
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)  # ranges in (0, 1]

    # 3. Action smoothness/penalty to prevent erratic movements
    r_action = -np.mean(np.square(action))  # ranges in [-1, 0]

    # Weights for balancing components
    w_pos = 0.3
    w_target = 0.6
    w_action = 0.1

    # Compute individual weighted components ensuring each stays within a proper range
    comp_pos = w_pos * r_pos
    comp_target = w_target * r_target
    comp_action = w_action * (r_action + 1.0)  # shift r_action to [0, 1] roughly, then scale

    # Total reward mapped tightly to [-1, 1]
    # Maximum possible sum: w_pos(1) + w_target(1) + w_action(1) = 1.0
    # Minimum possible sum: w_pos(0) + w_target(0) + w_action(0) = 0.0
    # Let's map it directly to [-1, 1] by scaling and shifting:
    raw_sum = comp_pos + comp_target + comp_action  # range [0, 1]
    reward = 2.0 * raw_sum - 1.0  # range [-1, 1]

    # Scale components proportionally to sum up exactly to the total reward
    total_components = {
        "r_pos": 2.0 * comp_pos - (w_pos),
        "r_target": 2.0 * comp_target - (w_target),
        "r_action": 2.0 * comp_action - (w_action)
    }

    reward = sum(total_components.values())

    return reward, total_components
