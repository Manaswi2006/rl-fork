import numpy as np
def reward_function(observation, action, target_pos):
    # Extract components from observation
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj]
    pos_eef = observation[0:3]
    obj_pos = observation[4:7]

    # Temperature parameters for exponential transformations
    temp_pos = 5.0
    temp_target = 5.0

    # 1. Reaching reward: Encourage the end-effector to get close to the dial
    dist_eef_obj = np.linalg.norm(pos_eef - obj_pos)
    r_pos = np.exp(-temp_pos * dist_eef_obj)  # Range (0, 1]

    # 2. Turning reward: Encourage the dial's position to move towards the target position
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)  # Range (0, 1]

    # Combine components such that the total reward is strictly within [-1, 1]
    # We weight r_pos (reaching) and r_target (task progression)
    w_pos = 0.3
    w_target = 0.7

    # Shift components to be within [-1, 1] range: 2 * r - 1 maps (0, 1] to (-1, 1]
    comp_pos = w_pos * (2.0 * r_pos - 1.0)
    comp_target = w_target * (2.0 * r_target - 1.0)

    total_reward = comp_pos + comp_target

    # Ensure absolute bounds on total reward
    total_reward = np.clip(total_reward, -1.0, 1.0)

    reward_components = {
        "r_pos": comp_pos,
        "r_target": comp_target
    }

    # Ensure consistency exactly
    total_reward = sum(reward_components.values())

    return total_reward, reward_components
