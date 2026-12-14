import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation
    # observation = [eef_x, eef_y, eef_z, gripper_open_norm, hammer_x, hammer_y, hammer_z, hammer_quat_w, hammer_quat_x, hammer_quat_y, hammer_quat_z]
    eef_pos = observation[0:3]
    gripper_open = observation[3]  # normalized gripper opening distance
    hammer_pos = observation[4:7]

    # Hammer head position offset
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # --- Analysis & Fixes ---
    # 1. Task scores are 0.0 because the agent never successfully hammers the nail, and sparse success is not rewarded.
    # 2. r_grasp had very large values (up to 75.25 summed over episode steps) while r_hammer was extremely small and flat (mean 3.26).
    #    This caused the agent to focus entirely on hovering near the hammer without ever actually hammering the nail.
    # 3. We need a progressive reward structure (potential-based or staged) that guides the agent:
    #    Stage 1: Reach the hammer.
    #    Stage 2: Grasp the hammer (close gripper when near).
    #    Stage 3: Move the hammer head to the nail target position.
    
    # Distance components
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)

    # Temperature parameters (named variables inside the function)
    temp_reach = 0.5
    temp_hammer = 0.5

    # Normalized components in [0, 1] using exponential shaping
    r_reach_val = np.exp(-dist_eef_hammer / temp_reach)
    
    # Gripper closing bonus only when close to the hammer
    gripper_closed = 1.0 - gripper_open  # 1 when closed, 0 when open
    r_grasp_val = r_reach_val * gripper_closed

    # Hammering component: getting hammer head to target
    r_hammer_val = np.exp(-dist_hammer_target / temp_hammer)

    # To ensure task progress is strongly incentivized, we combine them with balanced weights
    # If the hammer is lifted/moved closer to the target, r_hammer dominates.
    w_reach = 0.2
    w_grasp = 0.3
    w_hammer = 0.5

    # Unscaled combined reward in [0, 1]
    raw_reward = w_reach * r_reach_val + w_grasp * r_grasp_val + w_hammer * r_hammer_val

    # Constrain total reward to [-1, 1] via linear scaling: 2 * raw_reward - 1
    total_reward = 2.0 * raw_reward - 1.0

    # Scale components consistently so their sum equals total_reward
    # total_reward = sum(2 * w_i * r_i) - 1 => distribute the -1 or scale components directly
    # Let's define individual components such that their sum equals total_reward exactly.
    comp_reach = 2.0 * (w_reach * r_reach_val) - (w_reach)
    comp_grasp = 2.0 * (w_grasp * r_grasp_val) - (w_grasp)
    comp_hammer = 2.0 * (w_hammer * r_hammer_val) - (w_hammer)

    components = {
        "r_reach": comp_reach,
        "r_grasp": comp_grasp,
        "r_hammer": comp_hammer
    }

    return total_reward, components
