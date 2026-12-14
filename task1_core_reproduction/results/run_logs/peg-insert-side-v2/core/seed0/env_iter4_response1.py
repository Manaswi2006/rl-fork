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
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # ranges in (0, 1]
    
    # 2. Grasping & Lifting component:
    # We reward closing the gripper when close to the peg, AND lifting the peg (z > initial z).
    is_near_peg = float(dist_eef_peg < 0.05)
    lift_height = max(0.0, obj_pos[2] - 0.05)  # Assuming initial z is around 0.05 or lower, reward positive z movement
    r_grasp = (1.0 - gripper_open) * is_near_peg + 2.0 * lift_height
    temp_grasp = 5.0
    r_grasp_exp = 1.0 - np.exp(-temp_grasp * r_grasp) # bounded in [0, 1)
    
    # 3. Insertion component: Peg head to hole distance
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 5.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # ranges in (0, 1]
    
    # Sequential milestone shaping to encourage progressive behavior:
    # If not near peg, focus on reaching. If near and grasped/lifted, focus on insertion.
    # We combine them smoothly with weights that adapt based on success stages.
    
    # Let's define balanced weights ensuring total reward is strictly within [-1, 1]
    # Total reward = sum of components, each scaled to a fraction of [-1, 1]
    
    w_eef = 0.2
    w_grasp = 0.3
    w_hole = 0.5
    
    # Individual normalized components in [-w_i, w_i] or similar, mapped so sum equals total in [-1, 1]
    # Let's make each component range in [0, 1], then combine and scale to [-1, 1].
    
    comp_eef_raw = w_eef * r_eef_peg
    comp_grasp_raw = w_grasp * r_grasp_exp
    comp_hole_raw = w_hole * r_peg_hole
    
    total_unscaled = comp_eef_raw + comp_grasp_raw + comp_hole_raw  # range [0, 1]
    
    # Map from [0, 1] to [-1, 1]
    reward = 2.0 * total_unscaled - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Consistent individual reward components summing exactly to total reward
    comp_eef = 2.0 * comp_eef_raw - w_eef
    comp_grasp = 2.0 * comp_grasp_raw - w_grasp
    comp_hole = 2.0 * comp_hole_raw - w_hole
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_peg_to_hole": comp_hole
    }
    
    return reward, components
