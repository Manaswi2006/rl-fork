import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1]
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Approach phase: Distance from EEF to peg head
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 5.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # range (0, 1]
    
    # 2. Grasp phase: Distance from peg head to hole (only rewarded/relevant if close or progressive)
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 2.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # range (0, 1]
    
    # 3. Action smoothness / control penalty to help stability
    r_action = -np.sum(np.square(action))  # negative value
    
    # Combine components with balanced weights inside [0, 1] before mapping to [-1, 1]
    # Since task score is 0, the agent never completes the task. We need smooth dense shaping.
    raw_reward = 0.4 * r_eef_peg + 0.5 * r_peg_hole + 0.1 * np.clip(r_action, -1, 0)
    
    # Map raw_reward (roughly in [0, 1]) to [-1, 1] range to satisfy constraints strictly
    reward = np.clip(2.0 * raw_reward - 1.0, -1.0, 1.0)
    
    # Construct exact component tracking matching the total reward sum
    comp_eef = 0.4 * (2.0 * r_eef_peg - 1.0)
    comp_hole = 0.5 * (2.0 * r_peg_hole - 1.0)
    comp_action = 0.1 * (2.0 * np.clip(r_action, -1, 0) + 1.0)  # normalized appropriately
    
    components = {
        "reward_eef_to_peg": float(comp_eef),
        "reward_peg_to_hole": float(comp_hole),
        "reward_action": float(comp_action)
    }
    
    # Ensure exact consistency
    total_sum = sum(components.values())
    if abs(total_sum - reward) > 1e-6 and total_sum != 0:
        scale = reward / total_sum
        for k in components:
            components[k] *= scale
            
    return reward, components
