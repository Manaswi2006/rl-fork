import numpy as np
def reward_function(observation, action, target_pos):
    # Extract components from observation
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj]
    pos_eef = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Temperature parameters for exponential transformations
    temp_pos = 5.0
    temp_target = 5.0

    # 1. Reaching reward: encourage end-effector to be close to the dial
    dist_eef_obj = np.linalg.norm(pos_eef - obj_pos)
    r_pos = np.exp(-temp_pos * dist_eef_obj)  # range (0, 1]

    # 2. Turning/Target reward: encourage dial position to move towards target_pos
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)  # range (0, 1]

    # 3. Gripper action penalty / smooth control
    # Encourage gentle actions or keeping gripper closed/open appropriately
    r_grip = -0.1 * np.sum(np.square(action))  # range [-0.4, 0]

    # Weights for each component ensuring total reward is bounded in [-1, 1]
    w_pos = 0.3
    w_target = 0.6
    w_grip = 0.1

    comp_pos = w_pos * r_pos
    comp_target = w_target * r_target
    comp_grip = w_grip * (r_grip + 1.0) # shift so it fits nicely

    # Let's directly construct the reward components to sum up to total reward within [-1, 1]
    # Total reward = w_pos * r_pos + w_target * r_target + w_grip * r_action
    
    r_reaching = 0.3 * np.exp(-5.0 * dist_eef_obj)
    r_progress = 0.6 * np.exp(-5.0 * dist_obj_target)
    r_action = 0.1 * (1.0 - np.mean(np.abs(action)))

    reward = r_reaching + r_progress + r_action
    
    # Clip to strictly be within [-1, 1] just in case
    reward = np.clip(reward, -1.0, 1.0)

    reward_components = {
        "r_reaching": r_reaching,
        "r_progress": r_progress,
        "r_action": r_action
    }

    # Ensure exact consistency
    reward = sum(reward_components.values())

    return reward, reward_components
