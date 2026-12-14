import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1], 0 means closed, 1 means fully open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Approach phase: Distance from EEF to Peg Head
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 5.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # ranges in (0, 1]
    
    # 2. Grasp phase: Distance from EEF to peg PLUS incentive to close gripper when close
    # Only encourage closing the gripper when the end-effector is close to the peg
    close_to_peg = float(dist_eef_peg < 0.05)
    r_grasp = close_to_peg * (1.0 - gripper_open) + (1.0 - close_to_peg) * 0.5  # smooth blending or simple heuristic
    # Let's simplify: reward closing gripper proportional to proximity
    r_grasp = (1.0 - gripper_open) * r_eef_peg  # High when close and gripper closed
    
    # 3. Insertion phase: Distance from peg head to hole (target_pos)
    dist_peg_to_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 5.0
    r_peg_to_hole = np.exp(-temp_hole * dist_peg_to_hole)  # ranges in (0, 1]
    
    # Since task score is 0, the sparse binary condition for insertion was never met and caused negative magnitude mismatch.
    # We replace the sparse indicator with a dense shaping progression:
    # Once grasped (close eef and closed gripper), reward moving peg to hole heavily.
    is_grasped = float(dist_eef_peg < 0.03 and gripper_open < 0.3)
    r_insertion = is_grasped * r_peg_to_hole
    
    # Combine components with well-balanced weights summing to 1.0
    w_eef = 0.3
    w_grasp = 0.2
    w_insertion = 0.5
    
    total_reward = (
        w_eef * r_eef_peg +
        w_grasp * r_grasp +
        w_insertion * r_insertion
    )
    
    # Map from [0, 1] to [-1, 1] to utilize full range and match bounds
    total_reward = np.clip(2.0 * total_reward - 1.0, -1.0, 1.0)
    
    # Define individual component values consistent with total reward sum
    # Each component mapped to [-w_i, w_i] and scaled similarly
    comp_eef = w_eef * (2.0 * r_eef_peg - 1.0)
    comp_grasp = w_grasp * (2.0 * r_grasp - 1.0)
    comp_insertion = w_insertion * (2.0 * r_insertion - 1.0)
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_insertion": comp_insertion
    }
    
    return total_reward, components
