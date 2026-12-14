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
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # ranges in (0, 1]
    
    # 2. Distance from Peg Head to Hole (Insertion phase)
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_peg = 3.0
    r_peg_hole = np.exp(-temp_peg * dist_peg_hole)  # ranges in (0, 1]
    
    # 3. Gripper action shaping (encourage closing when close to peg)
    # If close to peg, encourage gripper to close (gripper_open -> 0)
    # If far from peg, keep gripper open or neutral
    close_to_peg = float(dist_eef_peg < 0.05)
    r_grasp = 1.0 - gripper_open if close_to_peg else 0.5 * (1.0 - gripper_open)
    
    # Combine components with balanced weights, ensuring individual components and total reward are within [-1, 1]
    # We want total reward sum to be in [-1, 1]. Let's design components such that their sum directly yields a value in [-1, 1].
    
    # Let's map r_eef_peg, r_peg_hole from (0, 1] to [-0.5, 0.5] or similar, or directly weight them.
    # Total reward = w1 * r_eef_peg + w2 * r_peg_hole + w3 * r_grasp - offset
    # Let's use simpler bounded components:
    
    comp_eef = 0.3 * (r_eef_peg - 0.5)        # range approx [-0.15, 0.15]
    comp_peg = 0.5 * (r_peg_hole - 0.5)        # range approx [-0.25, 0.25]
    comp_grasp = 0.2 * (r_grasp - 0.5)         # range approx [-0.1, 0.1]
    
    total_reward = comp_eef + comp_peg + comp_grasp
    total_reward = np.clip(total_reward, -1.0, 1.0)
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_peg_to_hole": comp_peg,
        "reward_grasp": comp_grasp
    }
    
    return total_reward, components
