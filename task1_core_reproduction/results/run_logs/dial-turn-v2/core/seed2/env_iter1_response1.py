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
    r_pos = np.exp(-temp_pos * dist_eef_obj)

    # 2. Turning/Task reward: Encourage the dial's position to move towards the target position
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)

    # Combine components with strict weighting to ensure the total reward is bounded in [-1, 1]
    # We want the maximum possible sum to be 1.0
    w_pos = 0.3
    w_target = 0.7

    # Since r_pos and r_target are in [0, 1], their weighted sum is already in [0, 1]
    total_reward = w_pos * r_pos + w_target * r_target

    # Ensure total reward strictly falls within [0, 1] (which is a subset of [-1, 1])
    total_reward = float(np.clip(total_reward, 0.0, 1.0))

    reward_components = {
        "r_pos": float(w_pos * r_pos),
        "r_target": float(w_target * r_target)
    }

    # Verify consistency
    total_components = sum(reward_components.values())
    total_reward = total_components

    return total_reward, reward_components
