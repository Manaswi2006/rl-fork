import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1], 0 means closed, 1 means fully open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Distance from EEF to Peg Head (Reaching phase)
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 5.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # range (0, 1]
    
    # 2. Distance from Peg Head to Hole (Insertion phase)
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 5.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # range (0, 1]
    
    # 3. Gripper action shaping: encourage closing the gripper when close to the peg
    # When dist_eef_peg is small, we want gripper_open to be close to 0 (closed)
    # When dist_eef_peg is large, gripper state matters less.
    close_to_peg = np.exp(-10.0 * dist_eef_peg)
    r_grasp = close_to_peg * (1.0 - gripper_open)  # range [0, 1]
    
    # Combine components with balanced weights summing to 1.0
    w_eef = 0.3
    w_grasp = 0.2
    w_hole = 0.5
    
    raw_reward = w_eef * r_eef_peg + w_grasp * r_grasp + w_hole * r_peg_hole
    
    # Map raw_reward from [0, 1] to [-1, 1] to fully utilize the bounded range
    reward = 2.0 * raw_reward - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Individual components mapped consistently to sum to total reward
    comp_eef = w_eef * (2.0 * r_eef_peg - 1.0)
    comp_grasp = w_grasp * (2.0 * r_grasp - 1.0)
    comp_hole = w_hole * (2.0 * r_peg_hole - 1.0)
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_peg_to_hole": comp_hole
    }
    
    return reward, components
