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
    
    # 2. Grasping / Gripper component: 
    # Encourage the robot to close the gripper when the end-effector is close to the peg.
    # dist_eef_peg being small and (1.0 - gripper_open) being close to 1 (closed).
    grasp_progress = (1.0 - gripper_open) * np.exp(-5.0 * dist_eef_peg)
    r_grasp = np.clip(grasp_progress, 0.0, 1.0)
    
    # 3. Insertion component: Peg head to hole distance
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 1.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # ranges in (0, 1]
    
    # Re-balancing weights to ensure smooth shaping without magnitude mismatch
    w_eef = 0.2
    w_grasp = 0.3
    w_hole = 0.5
    
    # Raw combined reward in [0, 1]
    raw_reward = w_eef * r_eef_peg + w_grasp * r_grasp + w_hole * r_peg_hole
    
    # Constrain total reward strictly to [-1, 1] by mapping [0, 1] -> [-1, 1]
    reward = 2.0 * raw_reward - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Individual components precisely scaled so their sum equals total reward
    comp_eef = w_eef * (2.0 * r_eef_peg - 1.0)
    comp_grasp = w_grasp * (2.0 * r_grasp - 1.0)
    comp_hole = w_hole * (2.0 * r_peg_hole - 1.0)
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_peg_to_hole": comp_hole
    }
    
    return reward, components
