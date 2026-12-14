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
    r_eef = np.exp(-temp_eef * dist_eef_peg)
    
    # 2. Grasping component: Encourage closing gripper when close to the peg
    is_near_peg = float(dist_eef_peg < 0.05)
    r_grasp = (1.0 - gripper_open) * is_near_peg
    
    # 3. Insertion component: Peg head to hole distance
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 5.0
    r_hole = np.exp(-temp_hole * dist_peg_hole)
    
    # Task progression logic:
    # To get task score > 0, the agent needs a clear staged reward or a combined product 
    # that strongly highlights successful grasping and insertion.
    # Let's use a sequential shaping reward multiplied together or cleanly weighted:
    # If not near peg, reward is mostly reaching.
    # If near peg and grasped, reward transitions to peg-to-hole insertion.
    
    # Let's define weights such that total reward is strictly in [-1, 1]
    # We can use a multiplicative bottleneck: reward = r_eef * (0.2 * r_grasp + 0.8 * r_hole) or similar, 
    # but additive with clipping/scaling is often more stable. Let's do a direct weighted sum mapped to [-1, 1].
    
    w_eef = 0.2
    w_grasp = 0.3
    w_hole = 0.5
    
    comp_eef = w_eef * r_eef
    comp_grasp = w_grasp * r_grasp
    comp_hole = w_hole * r_hole
    
    total_reward = comp_eef + comp_grasp + comp_hole
    # Since r_eef, r_grasp, r_hole are all in [0, 1] and weights sum to 1.0, 
    # total_reward is naturally in [0, 1]. Let's map it to [-1, 1] to satisfy the range requirement.
    
    reward = 2.0 * total_reward - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Scale individual components correspondingly so their sum equals the total reward
    components = {
        "reward_eef_to_peg": 2.0 * comp_eef - (w_eef / 3.0), # wait, to be strictly additive:
        # 2 * (A + B + C) - 1 = 2A - w_A/3 + 2B - w_B/3 + 2C - w_C/3 if sum(w) = 1, 
        # let's just distribute -1 evenly or weight-proportional: - w_i
    }
    
    # Cleaner consistent split:
    comp_eef_final = 2.0 * comp_eef - w_eef
    comp_grasp_final = 2.0 * comp_grasp - w_grasp
    comp_hole_final = 2.0 * comp_hole - w_hole
    
    components = {
        "reward_eef_to_peg": comp_eef_final,
        "reward_grasp": comp_grasp_final,
        "reward_peg_to_hole": comp_hole_final
    }
    
    return reward, components
