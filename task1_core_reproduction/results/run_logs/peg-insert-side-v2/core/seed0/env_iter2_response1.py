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
    temp_eef = 10.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # in (0, 1]
    
    # 2. Grasping & Alignment component: 
    # Reward getting close AND closing the gripper when close
    is_close = np.exp(-10.0 * dist_eef_peg)
    # We want gripper_open to be close to 0 (closed) when near the peg
    r_grasp = is_close * (1.0 - gripper_open)  # in [0, 1]
    
    # 3. Insertion component: Peg head to hole distance
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 5.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # in (0, 1]
    
    # Combine components with strict weighting such that the sum is strictly within [0, 1],
    # and then linearly map to [-1, 1] to strictly obey the total reward constraints.
    w_eef = 0.3
    w_grasp = 0.2
    w_hole = 0.5
    
    # Each component is in [0, 1], so raw_weighted sum is in [0, 1]
    raw_weighted = w_eef * r_eef_peg + w_grasp * r_grasp + w_hole * r_peg_hole
    
    # Map to [-1, 1] total reward
    reward = 2.0 * raw_weighted - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Define individual reward components such that their sum equals the total reward,
    # satisfying the exact consistency requirement.
    comp_eef = 2.0 * (w_eef * r_eef_peg) - w_eef
    comp_grasp = 2.0 * (w_grasp * r_grasp) - w_grasp
    comp_hole = 2.0 * (w_hole * r_peg_hole) - w_hole
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_peg_to_hole": comp_hole
    }
    
    return reward, components
