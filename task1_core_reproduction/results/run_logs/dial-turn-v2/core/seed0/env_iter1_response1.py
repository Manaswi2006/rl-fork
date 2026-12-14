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
    r_pos = np.exp(-temp_pos * dist_eef_obj)  # ranges in (0, 1]

    # 2. Turning/Target reward: Encourage the dial to move toward the target position
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)  # ranges in (0, 1]

    # 3. Action smoothness/penalty: Penalize erratic high-magnitude actions
    r_action = -np.mean(np.square(action))  # ranges in [-1, 0]

    # Combine components to strictly fit total reward in [-1, 1]
    # We want the agent to first reach the dial, then turn it.
    w_pos = 0.3
    w_target = 0.6
    w_action = 0.1

    comp_pos = w_pos * r_pos
    comp_target = w_target * r_target
    comp_action = w_action * (r_action + 1.0) # shift r_action to [0, 1] before weighting

    total_reward = comp_pos + comp_target + comp_action
    
    # Clip just in case, though math keeps it in bounds
    total_reward = float(np.clip(total_reward, -1.0, 1.0))

    reward_components = {
        "r_pos": float(comp_pos),
        "r_target": float(comp_target),
        "r_action": float(comp_action)
    }

    # Ensure exact consistency between total reward and sum of components
    total_reward = sum(reward_components.values())

    return total_reward, reward_components
