import numpy as np
def reward_function(observation, action, target_pos):
    # Extract components from observation
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj]
    pos_eef = observation[0:3]
    obj_pos = observation[4:7]

    # Temperature parameters for exponential transformations
    temp_pos = 5.0
    temp_target = 2.0

    # 1. Distance from end-effector to the dial (reaching component)
    dist_eef_obj = np.linalg.norm(pos_eef - obj_pos)
    r_pos = np.exp(-temp_pos * dist_eef_obj)  # ranges in (0, 1]

    # 2. Distance from dial to the target position (turning component)
    # The previous target component was flawed (constant negative values). 
    # Using a Gaussian/exponential kernel so it peaks at 1 when dial reaches target_pos.
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)  # ranges in (0, 1]

    # 3. Action smoothness / penalty for erratic actions
    r_action = np.exp(-0.1 * np.sum(np.square(action[:3])))

    # Weights for each component
    w_pos = 0.3
    w_target = 0.6
    w_action = 0.1

    # Compute individual weighted components ensuring they stay bounded and properly scaled
    comp_pos = w_pos * r_pos
    comp_target = w_target * r_target
    comp_action = w_action * r_action

    # Total reward calculation (strictly bounded in [0, 1] or [-1, 1])
    # Here, maximum possible sum is w_pos + w_target + w_action = 1.0
    total_reward = comp_pos + comp_target + comp_action

    # Scale to [-1, 1] if desired, or keep in [0, 1]. Let's map [0, 1] to [-1, 1] or just keep positive components sum to max 1.0.
    # The prompt requires total reward constrained to [-1, 1]. A sum of positive bounded components in [0, 1] naturally satisfies this,
    # but let's shift to [-1, 1] to utilize the full range: 2 * total_reward - 1.
    
    scaled_total = 2.0 * total_reward - 1.0

    # Scale components consistently
    reward_components = {
        "r_pos": 2.0 * comp_pos - (w_pos),
        "r_target": 2.0 * comp_target - (w_target),
        "r_action": 2.0 * comp_action - (w_action)
    }

    reward = sum(reward_components.values())

    return reward, reward_components
