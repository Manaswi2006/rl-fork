import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1], 0 means closed, 1 means fully open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # Task analysis:
    # 1. The previous score was constantly 0.0, indicating the agent never completed the insertion task.
    # 2. The previous reward components were accumulated over episode steps without proper per-step bounding,
    #    resulting in large values (~100+) per component rather than staying in [-1, 1].
    # 3. We need a dense shaping reward that guides the policy step-by-step:
    #    Phase 1: Reach the peg head with the end-effector.
    #    Phase 2: Grasp the peg (close gripper when close to peg).
    #    Phase 3: Insert the peg head into the hole (target_pos).
    
    # Distance metrics
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    
    # Temperature parameters for exponential shaping
    temp_reach = 5.0
    temp_insert = 3.0
    
    # 1. Reaching reward: [0, 1]
    r_reach = np.exp(-temp_reach * dist_eef_peg)
    
    # 2. Grasping reward: encourages closing gripper when close to the peg
    is_close = float(dist_eef_peg < 0.05)
    r_grasp = (1.0 - gripper_open) * is_close
    
    # 3. Insertion reward: [0, 1]
    r_insert = np.exp(-temp_insert * dist_peg_hole)
    
    # Combine rewards into a strictly bounded per-step reward in [-1, 1]
    # Let's weight them so reaching/grasping enables insertion
    # When far from peg: r_reach dominates
    # When close and grasped: r_insert dominates
    
    # We can design a composite per-step reward in [-1, 1] directly:
    # Total unscaled in [0, 1]
    # Let's use a conditional stage reward or smooth blend:
    # If not grasped, reward is based on reaching + grasping.
    # Once grasped (or close), reward shifts to insertion.
    
    # Simple weighted sum scaled to [-1, 1]:
    # Let's make individual components sum up to the total reward exactly, 
    # and keep total reward strictly within [-1, 1].
    
    w1 = 0.3
    w2 = 0.2
    w3 = 0.5
    
    # Individual normalized components in [-w_i, w_i] or similar, mapped to sum to total in [-1, 1]
    # Let's define:
    comp_reach = w1 * (2.0 * r_reach - 1.0)
    comp_grasp = w2 * (2.0 * r_grasp - 1.0)
    comp_insert = w3 * (2.0 * r_insert - 1.0)
    
    total_reward = comp_reach + comp_grasp + comp_insert
    total_reward = np.clip(total_reward, -1.0, 1.0)
    
    components = {
        "reward_reach": comp_reach,
        "reward_grasp": comp_grasp,
        "reward_insert": comp_insert
    }
    
    return total_reward, components
