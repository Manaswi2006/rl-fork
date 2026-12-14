import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1]
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Reached/Approached Peg (Distance from EEF to Peg)
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 5.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # range (0, 1]
    
    # 2. Peg inserted into hole (Distance from Peg Head to Target)
    dist_peg_to_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 5.0
    r_peg_to_hole = np.exp(-temp_hole * dist_peg_to_hole)  # range (0, 1]
    
    # 3. Dense shaping: once EEF is close to the peg, encourage closing the gripper
    # If dist_eef_peg is small (< 0.05), give bonus for gripper being closed (gripper_open close to 0)
    close_to_peg = float(dist_eef_peg < 0.05)
    r_grasp = close_to_peg * (1.0 - gripper_open)  # range [0, 1]
    
    # Combine components with well-balanced weights summing to 1.0
    w_eef = 0.3
    w_grasp = 0.2
    w_hole = 0.5
    
    total_raw = (w_eef * r_eef_peg) + (w_grasp * r_grasp) + (w_hole * r_peg_to_hole) # range [0, 1]
    
    # Map to [-1, 1] as required
    reward = 2.0 * total_raw - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Construct individual reward components matching the total sum
    comp_eef = w_eef * (2.0 * r_eef_peg - 1.0)
    comp_grasp = w_grasp * (2.0 * r_grasp - 1.0)
    comp_hole = w_hole * (2.0 * r_peg_to_hole - 1.0)
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_peg_to_hole": comp_hole
    }
    
    return reward, components
