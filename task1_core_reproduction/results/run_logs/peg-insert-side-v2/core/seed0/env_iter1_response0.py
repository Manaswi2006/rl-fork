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
    temp_eef = 5.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # ranges in (0, 1]
    
    # 2. Lifting/Carrying component: Peg head to hole distance (shaped smoothly)
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 2.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # ranges in (0, 1]
    
    # 3. Grasping / Gripper component: encourage closing when near the peg
    # When close to the peg, we want the gripper to close (gripper_open -> 0)
    # When far, gripper state matters less, but closing near peg is key.
    # Let's reward closing the gripper proportionally to proximity to the peg.
    close_to_peg = np.exp(-5.0 * dist_eef_peg)
    r_grasp = close_to_peg * (1.0 - gripper_open)  # ranges in [0, 1]
    
    # Combine components with balanced weights, ensuring each is strictly bounded
    # Total reward should be in [-1, 1]. Let's map [0, 1] sum to [-1, 1] or use direct weighted sum in [-1, 1].
    w_eef = 0.3
    w_grasp = 0.2
    w_hole = 0.5
    
    raw_reward = w_eef * r_eef_peg + w_grasp * r_grasp + w_hole * r_peg_hole  # in [0, 1]
    
    # Rescale to [-1, 1] to make full use of the expected range
    reward = 2.0 * raw_reward - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Individual components mapped consistently such that their sum equals reward
    comp_eef = w_eef * (2.0 * r_eef_peg - 1.0)
    comp_grasp = w_grasp * (2.0 * r_grasp - 1.0)
    comp_hole = w_hole * (2.0 * r_peg_hole - 1.0)
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_peg_to_hole": comp_hole
    }
    
    return reward, components
