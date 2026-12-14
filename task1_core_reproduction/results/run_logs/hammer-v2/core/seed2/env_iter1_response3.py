import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation
    # observation = [eef_x, eef_y, eef_z, gripper_open_norm, hammer_x, hammer_y, hammer_z, hammer_quat_w, hammer_quat_x, hammer_quat_y, hammer_quat_z]
    eef_pos = observation[0:3]
    gripper_open = observation[3]  # normalized gripper opening distance
    hammer_pos = observation[4:7]

    # Hammer head position offset relative to hammer base position
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # --- Analysis & Fixes from feedback ---
    # 1. Task score is 0.0, indicating the agent never achieves success or transitions smoothly from grasping to hammering.
    # 2. r_grasp had much larger magnitude than r_hammer in the previous run, causing the policy to focus solely on the grasp component and ignore hammering.
    # 3. We need a staged or better-balanced reward structure. Let's use a step-wise progression (or conditional gating) so that once the hammer is grasped, the hammering objective dominates.

    # Compute distances
    dist_eef_to_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammer_to_target = np.linalg.norm(hammer_head_pos - target_pos)

    # Temperature parameters
    temp_grasp = 0.5
    temp_hammer = 0.5

    # Smooth exponential shaping for grasping
    r_grasp = np.exp(-dist_eef_to_hammer / temp_grasp)

    # Smooth exponential shaping for hammering (distance from hammer head to nail target)
    r_hammer = np.exp(-dist_hammer_to_target / temp_hammer)

    # Stage the rewards: if the end-effector is close to the hammer (grasp achieved), reward hammering more heavily.
    # This prevents the agent from getting stuck just hovering over the hammer.
    grasp_threshold = 0.05
    is_grasped = float(dist_eef_to_hammer < grasp_threshold)

    # Balanced weights constrained to sum to 1.0 (or total reward scaled strictly within [-1, 1])
    # Let's map raw combined components into [-1, 1] directly to strictly obey the bounds.
    # Total reward = r_grasp * 0.3 + r_hammer * 0.7 (if grasped, else just r_grasp * 0.5)
    
    if dist_eef_to_hammer < 0.1:
        # Near/holding hammer: focus heavily on moving hammer to target
        raw_reward = 0.2 * r_grasp + 0.8 * r_hammer
    else:
        # Reaching for hammer
        raw_reward = 1.0 * r_grasp + 0.0 * r_hammer

    # Since raw_reward is in [0, 1] (due to exp components weighted to sum to 1),
    # transform to [-1, 1] via linear mapping: 2 * raw_reward - 1
    total_reward = 2.0 * raw_reward - 1.0

    # Individual components consistent with total reward (sum equals total_reward)
    if dist_eef_to_hammer < 0.1:
        comp_grasp = 2.0 * (0.2 * r_grasp) - 0.2
        comp_hammer = 2.0 * (0.8 * r_hammer) - 0.8
    else:
        comp_grasp = 2.0 * (1.0 * r_grasp) - 1.0
        comp_hammer = 2.0 * (0.0 * r_hammer) - 0.0

    components = {
        "r_grasp": comp_grasp,
        "r_hammer": comp_hammer,
    }

    return total_reward, components
