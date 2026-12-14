import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1], 0 means closed, 1 means fully open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Reaching component: encourage EEF to move close to the peg head
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_reach = 5.0
    r_reach = np.exp(-temp_reach * dist_eef_peg)  # ranges in (0, 1]
    
    # 2. Grasping / Lifting component: encourage closing gripper when near the peg
    # When close to the peg, we want the gripper to close (gripper_open close to 0)
    # Let's make a combined term for grasping: close EEF to peg AND closed gripper
    close_to_peg = float(dist_eef_peg < 0.05)
    r_grasp = (1.0 - gripper_open) * close_to_peg  # ranges in [0, 1]
    
    # 3. Insertion component: encourage moving the peg head to the target hole position
    dist_peg_to_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_insert = 3.0
    r_insert = np.exp(-temp_insert * dist_peg_to_hole)  # ranges in (0, 1]
    
    # Combine components with strict weighting inside [0, 1] range before final scaling
    # We want shaping to smoothly guide the agent from reaching -> grasping -> inserting
    w_reach = 0.2
    w_grasp = 0.3
    w_insert = 0.5
    
    raw_reward = w_reach * r_reach + w_grasp * r_grasp + w_insert * r_insert  # in [0, 1]
    
    # Map from [0, 1] to [-1, 1] to fully utilize the required reward range
    reward = 2.0 * raw_reward - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Individual components scaled consistently so that their sum equals `reward`
    components = {
        "reward_reach": 2.0 * w_reach * r_reach - w_reach,
        "reward_grasp": 2.0 * w_grasp * r_grasp - w_grasp,
        "reward_insert": 2.0 * w_insert * r_insert - w_insert
    }
    
    return reward, components
