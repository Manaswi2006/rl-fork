import numpy as np
def reward_function(observation, action, target_pos):
    # Extract components from observation
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj]
    pos_eef = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Temperature parameters for exponential transformations
    temp_pos = 2.0
    temp_target = 5.0

    # 1. Reaching reward: Encourage end-effector to get close to the dial
    dist_eef_obj = np.linalg.norm(pos_eef - obj_pos)
    r_pos = np.exp(-temp_pos * dist_eef_obj)  # range (0, 1]

    # 2. Progress/Target reward: Encourage the dial to move towards the target position
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)  # range (0, 1]

    # 3. Action penalty for erratic behavior or smooth control
    r_action = -np.mean(np.square(action[:3]))  # penalize large erratic movements

    # Weights to balance the components
    w_pos = 0.3
    w_target = 0.6
    w_action = 0.1

    # Individual components scaled strictly between -1 and 1 or proper fractions
    # Let's map r_pos from (0,1] to roughly [0, 1]
    comp_pos = w_pos * r_pos
    comp_target = w_target * r_target
    comp_action = w_action * r_action

    total_reward = comp_pos + comp_target + comp_action

    # Ensure total reward is constrained to [-1, 1]
    total_reward = float(np.clip(total_reward, -1.0, 1.0))

    reward_components = {
        "r_pos": float(comp_pos),
        "r_target": float(comp_target),
        "r_action": float(comp_action)
    }

    # Recalculate total_reward as exact sum of components to satisfy consistency
    total_reward = sum(reward_components.values())

    return total_reward, reward_components
