import numpy as np
def reward_function(observation, action, target_pos):
    # Extract components from observation
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj]
    pos_eef = observation[0:3]
    obj_pos = observation[4:7]

    # Temperature parameters for exponential transformations
    temp_pos = 5.0
    temp_target = 5.0

    # 1. Reaching reward: Encourage end-effector to get close to the dial
    dist_eef_obj = np.linalg.norm(pos_eef - obj_pos)
    r_pos = np.exp(-temp_pos * dist_eef_obj)  # ranges in (0, 1]

    # 2. Task/Turning reward: Encourage dial position to get close to the target position
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)  # ranges in (0, 1]

    # 3. Action smoothness / penalty to avoid erratic movements
    r_action = np.exp(-0.1 * np.sum(np.square(action[:3])))  # ranges in (0, 1]

    # Combine components to form total reward within [-1, 1]
    # We want a weighted sum that is strictly bounded in [-1, 1]
    # Let's map individual components or the combined sum carefully.
    # r_pos and r_target are in (0, 1].
    
    w_pos = 0.3
    w_target = 0.6
    w_action = 0.1

    # Total reward calculation directly mapped to [-1, 1] via convex combination of terms in [0, 1],
    # scaled or shifted if needed, but here r_pos, r_target, r_action are already in [0, 1].
    # Let's make sure sum is strictly within [-1, 1]. 
    # Max value = w_pos + w_target + w_action = 1.0. Min value = 0.0.
    # To use the full range [-1, 1], we can center them or keep them in [0, 1] since valid total rewards 
    # just need to be constrained to [-1, 1]. Let's use [0, 1] range to make learning stable.
    
    comp_pos = w_pos * r_pos
    comp_target = w_target * r_target
    comp_action = w_action * r_action

    reward = comp_pos + comp_target + comp_action
    
    # Ensure strict bounds
    reward = float(np.clip(reward, -1.0, 1.0))

    reward_components = {
        "r_pos": comp_pos,
        "r_target": comp_target,
        "r_action": comp_action
    }

    # Consistency check adjustment
    total_components = sum(reward_components.values())
    reward = total_components

    return reward, reward_components
