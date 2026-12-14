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
    temp_eef = 2.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # ranges in (0, 1]
    
    # 2. Grasping / Gripper component: encourage closing when near the peg
    # When close to the peg (< 0.05m), reward closing the gripper (gripper_open -> 0)
    # If far, don't heavily penalize open gripper to allow smooth exploration
    is_near_peg = float(dist_eef_peg < 0.05)
    r_grasp = is_near_peg * (1.0 - gripper_open) + (1.0 - is_near_peg) * 0.5
    
    # 3. Insertion component: Peg head to hole distance
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 2.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # ranges in (0, 1]
    
    # Use strict gating: insertion only matters once the peg is sufficiently close to the EEF and grasped
    # But to keep gradients flowing, we can use a smooth multiplicative or additive combination.
    # Let's use a simpler multiplicative staging to prevent contradictory gradients:
    # Stage 1: Reach & Grasp (r_eef_peg * r_grasp)
    # Stage 2: Insert (Stage 1 * r_peg_hole)
    
    # Let's combine them into well-scaled bounded components strictly within [-0.33, 0.33] or similar so sum is in [-1, 1]
    # Total reward = r_eef_peg_scaled + r_grasp_scaled + r_peg_hole_scaled
    
    # Let's make each component directly bounded in [-1/3, 1/3]
    comp_eef = (r_eef_peg - 0.5) * (2.0 / 3.0)       # Range: [-1/3, 1/3]
    comp_grasp = (r_grasp - 0.5) * (2.0 / 3.0)     # Range: [-1/3, 1/3]
    comp_hole = (r_peg_hole - 0.5) * (2.0 / 3.0)   # Range: [-1/3, 1/3]
    
    reward = comp_eef + comp_grasp + comp_hole
    reward = np.clip(reward, -1.0, 1.0)
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_peg_to_hole": comp_hole
    }
    
    return reward, components
