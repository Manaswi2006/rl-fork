import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1]
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Reaching the peg with the EEF: smooth exponential distance reward
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 5.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # in (0, 1]
    
    # 2. Grasping alignment: encourage closing gripper only when EEF is close to the peg
    # When close, lower gripper_open (closer to 0) is better.
    # We combine proximity and gripper closure: close proximity AND closed gripper -> high reward
    close_to_peg = np.exp(-5.0 * dist_eef_peg)
    r_grasp = close_to_peg * (1.0 - gripper_open)  # in [0, 1]
    
    # 3. Inserting the peg into the hole: smooth exponential distance reward from peg head to hole target
    dist_peg_to_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 3.0
    r_peg_to_hole = np.exp(-temp_hole * dist_peg_to_hole)  # in (0, 1]
    
    # Combine components with balanced weights summing to 1.0
    w_eef = 0.3
    w_grasp = 0.2
    w_hole = 0.5
    
    raw_reward = (
        w_eef * r_eef_peg +
        w_grasp * r_grasp +
        w_hole * r_peg_to_hole
    )  # raw_reward is in range (0, 1]
    
    # Map raw_reward from [0, 1] to [-1, 1] to utilize the full range and keep sum consistent
    reward = 2.0 * raw_reward - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Compute individual components mapped to [-1, 1] and scaled by weights
    components = {
        "reward_eef_to_peg": w_eef * (2.0 * r_eef_peg - 1.0),
        "reward_grasp": w_grasp * (2.0 * r_grasp - 1.0),
        "reward_peg_to_hole": w_hole * (2.0 * r_peg_to_hole - 1.0)
    }
    
    return reward, components
