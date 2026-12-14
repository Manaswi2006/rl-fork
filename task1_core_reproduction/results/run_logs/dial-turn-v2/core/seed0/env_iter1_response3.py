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

    # 2. Distance from dial's position to target position (turning component)
    # Since target_pos is fixed and dial position might not change much initially, 
    # use a smooth exponential reward rather than linear inversion.
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_target = np.exp(-temp_target * dist_obj_target)  # ranges in (0, 1]

    # 3. Action smoothness / penalty to avoid erratic movements
    r_action = np.exp(-0.1 * np.sum(np.square(action))) # ranges in (0, 1]

    # Weigh the components carefully to balance reaching, turning, and smooth actions
    w_pos = 0.3
    w_target = 0.6
    w_action = 0.1

    # Compute individual weighted components ensuring they are strictly within [-1, 1]
    comp_pos = w_pos * r_pos
    comp_target = w_target * r_target
    comp_action = w_action * r_action

    # Total reward is the sum of components, naturally bounded between 0 and 1
    total_reward = comp_pos + comp_target + comp_action

    reward_components = {
        "r_pos": comp_pos,
        "r_target": comp_target,
        "r_action": comp_action
    }

    return total_reward, reward_components
