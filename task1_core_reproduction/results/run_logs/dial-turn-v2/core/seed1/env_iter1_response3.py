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

    # 1. Reaching reward: encourage end-effector to get close to the dial
    dist_eef_obj = np.linalg.norm(pos_eef - obj_pos)
    r_pos = np.exp(-temp_pos * dist_eef_obj)  # range (0, 1]

    # 2. Progress reward: encourage dial to move towards the target position
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)  # range (0, 1]

    # 3. Action smoothness/penalty: discourage erratic actions
    r_action = -np.mean(np.square(action))  # range [-1, 0]

    # Weights to balance the components and ensure total reward stays in [-1, 1]
    w_pos = 0.3
    w_target = 0.6
    w_action = 0.1

    comp_pos = w_pos * r_pos
    comp_target = w_target * r_target
    comp_action = w_action * (r_action + 1.0)  # shift r_action to [0, 1] before weighting

    reward = comp_pos + comp_target + comp_action
    
    # Clip to ensure bounds [-1, 1]
    reward = np.clip(reward, -1.0, 1.0)

    reward_components = {
        "r_pos": comp_pos,
        "r_target": comp_target,
        "r_action": comp_action
    }

    # Ensure total reward is strictly equal to the sum of components
    total_components = sum(reward_components.values())
    reward = float(total_components)

    return reward, reward_components
