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
    
    # 2. Grasping / Lifting component: 
    # Check if the peg has been lifted upwards from its initial position (e.g. z > initial z + threshold)
    # Since initial z of the peg is in obj_pos[2], we can reward z-height once close to the peg.
    # Also reward closing the gripper when close to the peg.
    is_near_peg = float(dist_eef_peg < 0.05)
    # If near peg, reward closing gripper (gripper_open -> 0). If far, don't penalize open gripper too harshly.
    r_grasp = (1.0 - gripper_open) * is_near_peg + 0.5 * (1.0 - min(dist_eef_peg, 1.0))
    
    # 3. Insertion component: Peg head to hole distance
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 2.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # ranges in (0, 1]
    
    # Re-balancing weights to give a smooth, well-scaled shaping reward directly in [-1, 1] range:
    # Instead of linear mapping from [0,1] to [-1,1] which created large sums across timesteps,
    # let's construct total reward to be directly within [-1, 1] per step, or properly bounded.
    # Let's use a multiplicative or carefully weighted structure.
    
    # Stage reward: Once peg is close to hole, insertion dominates. 
    # Let's use simple bounded weights summing to 1.0 for the per-step reward, 
    # ensuring total reward is strictly within [-1, 1].
    
    w_eef = 0.3
    w_grasp = 0.2
    w_hole = 0.5
    
    # Total reward in [0, 1]
    total_unscaled = w_eef * r_eef_peg + w_grasp * r_grasp + w_hole * r_peg_hole
    
    # Map to [-1, 1] cleanly
    reward = 2.0 * total_unscaled - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Individual components strictly summing to reward
    comp_eef = 2.0 * (w_eef * r_eef_peg) - w_eef
    comp_grasp = 2.0 * (w_grasp * r_grasp) - w_grasp
    comp_hole = 2.0 * (w_hole * r_peg_hole) - w_hole
    
    components = {
        "reward_eef_to_peg": comp_eef,
        "reward_grasp": comp_grasp,
        "reward_peg_to_hole": comp_hole
    }
    
    return reward, components
