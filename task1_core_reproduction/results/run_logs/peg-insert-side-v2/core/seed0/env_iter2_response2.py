import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1], 0 means closed, 1 means fully open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Reaching component: End-effector to peg head distance
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 10.0
    # Use exponential reward strictly bounded in [0, 1]
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)
    
    # 2. Grasping condition: encourage closing gripper ONLY when close to the peg
    # When distance is small (< 0.05), close gripper (gripper_open -> 0).
    # When far, gripper state shouldn't penalize heavily, so use a gate based on distance.
    is_close = np.exp(-20.0 * dist_eef_peg)
    # If close, we want gripper_open to be 0 (closed). So reward is (1 - gripper_open).
    r_grasp = is_close * (1.0 - gripper_open)  # bounded in [0, 1]
    
    # 3. Insertion component: Peg head to hole distance
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 5.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # bounded in [0, 1]
    
    # Give primary weight to reaching and grasping initially, and hole insertion once grasped.
    # To ensure task progress and avoid sparse gradients, we combine them with proper weights summing to 1.0.
    w_eef = 0.3
    w_grasp = 0.3
    w_hole = 0.4
    
    # Unscaled sum is in [0, 1]
    raw_reward = w_eef * r_eef_peg + w_grasp * r_grasp + w_hole * r_peg_hole
    
    # Constrain total reward strictly to [-1, 1] via linear mapping of [0, 1] -> [-1, 1]
    reward = 2.0 * raw_reward - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Individual components mapped consistently such that their sum equals reward
    # Each component contributes its weighted share mapped to [-1, 1]
    comp_eef = w_eef * (2.0 * r_eef_peg - 1.0)
    comp_grasp = w_grasp * (2.0 * r_grasp - 1.0)
    comp_hole = w_hole * (2.0 * r_peg_hole - 1.0)
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_peg_to_hole": comp_hole
    }
    
    return reward, components
