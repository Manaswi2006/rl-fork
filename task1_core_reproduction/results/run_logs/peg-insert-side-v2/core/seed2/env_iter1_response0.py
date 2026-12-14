import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1], 0 means closed, 1 means fully open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Distance from EEF to Peg Head (Reaching Phase)
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 5.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # range (0, 1]
    
    # 2. Distance from Peg Head to Hole (Insertion Phase)
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 3.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole) # range (0, 1]
    
    # 3. Gripper closing reward (encourage closing when close to peg)
    # If eef is close to the peg, we want gripper to be closed (gripper_open -> 0)
    close_to_peg = float(dist_eef_peg < 0.05)
    r_grasp = (1.0 - gripper_open) * close_to_peg  # range [0, 1]
    
    # Weighted combination of components to keep total between [0, 1]
    w_eef = 0.3
    w_grasp = 0.2
    w_hole = 0.5
    
    raw_reward = (w_eef * r_eef_peg) + (w_grasp * r_grasp) + (w_hole * r_peg_hole)
    
    # Map raw_reward from [0, 1] to [-1, 1] to strictly fit required output range
    reward = 2.0 * raw_reward - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Construct components identically scaled to sum up to total reward
    components = {
        "reward_eef_to_peg": 2.0 * (w_eef * r_eef_peg) - w_eef,
        "reward_grasp": 2.0 * (w_grasp * r_grasp) - w_grasp,
        "reward_peg_to_hole": 2.0 * (w_hole * r_peg_hole) - w_hole
    }
    
    return reward, components
