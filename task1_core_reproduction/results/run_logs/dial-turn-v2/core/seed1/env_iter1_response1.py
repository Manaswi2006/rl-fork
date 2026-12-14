import numpy as np
def reward_function(observation, action, target_pos):
    # Extract components from observation
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj]
    pos_eef = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Temperature parameters for exponential transformations
    temp_pos = 5.0
    temp_target = 2.0

    # 1. Reaching reward: Encourage the end-effector to get close to the dial
    dist_eef_obj = np.linalg.norm(pos_eef - obj_pos)
    r_pos = np.exp(-temp_pos * dist_eef_obj)  # ranges in (0, 1]

    # 2. Task reward: Encourage the dial (obj_pos) to get close to the target position
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)  # ranges in (0, 1]

    # 3. Gripper action penalty/incentive: encourage using the gripper action appropriately
    # We want a smooth control signal, so we penalize large erratic changes or extreme torques
    r_grip = -0.1 * np.sum(np.square(action[3]))

    # Combine components with proper weights to ensure the total reward stays in [-1, 1]
    w_pos = 0.3
    w_target = 0.6
    w_grip = 0.1

    comp_pos = w_pos * r_pos
    comp_target = w_target * r_target
    comp_grip = w_grip * r_grip

    total_reward = comp_pos + comp_target + comp_grip

    # Ensure bounds strictly within [-1, 1]
    total_reward = np.clip(total_reward, -1.0, 1.0)

    reward_components = {
        "r_pos": comp_pos,
        "r_target": comp_target,
        "r_grip": comp_grip
    }

    # Make sure total reward matches the sum of components exactly
    total_reward = sum(reward_components.values())

    return total_reward, reward_components
