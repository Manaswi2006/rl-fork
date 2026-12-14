import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1], 0 means closed, 1 means fully open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Reaching component: End-effector to peg head distance
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 10.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # ranges in (0, 1]
    
    # 2. Grasping / Gripper component: encourage closing when near the peg
    close_to_peg = np.exp(-10.0 * dist_eef_peg)
    r_grasp = close_to_peg * (1.0 - gripper_open)  # ranges in [0, 1]
    
    # 3. Insertion component: Peg head to hole distance
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 5.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # ranges in (0, 1]
    
    # Condition: only reward peg-to-hole distance significantly if the peg is actually grasped/lifted near the hole
    # To encourage sequential learning, gate insertion on proximity to peg or successful grasp, 
    # or simply sum them with well-balanced weights in [0, 1].
    
    # Let's combine them into a single raw reward in [0, 1] with balanced weights summing to 1.0
    w_eef = 0.2
    w_grasp = 0.3
    w_hole = 0.5
    
    raw_reward = w_eef * r_eef_peg + w_grasp * r_grasp + w_hole * r_peg_hole  # in [0, 1]
    
    # Strictly map raw_reward from [0, 1] to total reward in [-1, 1]
    total_reward = 2.0 * raw_reward - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)
    
    # Individual components strictly scaled so that their sum equals total_reward
    comp_eef = w_eef * (2.0 * r_eef_peg - 1.0)
    comp_grasp = w_grasp * (2.0 * r_grasp - 1.0)
    comp_hole = w_hole * (2.0 * r_peg_hole - 1.0)
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_peg_to_hole": comp_hole
    }
    
    return total_reward, components
