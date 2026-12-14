import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation
    # observation = [eef_x, eef_y, eef_z, gripper_open_norm, hammer_x, hammer_y, hammer_z, hammer_quat_w, hammer_quat_x, hammer_quat_y, hammer_quat_z]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Hammer head position 
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # Policy Feedback Analysis:
    # 1. Task scores hit 1.0 occasionally (e.g., episodes 5 and 6), meaning the task CAN be solved, 
    #    but it's inconsistent (Mean: 0.22). The policy achieves success sometimes, so the core geometry works.
    # 2. Previous component values violated the [-1, 1] constraint (comp_grasp reached 87, comp_strike reached 207). 
    #    This massive scale imbalance caused unstable training and policy collapse in later episodes.
    # 3. We need strictly bounded components in [-1, 1] whose sum equals the total reward, also constrained to [-1, 1].

    # Distance metrics
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)

    # Temperature parameters for exponential shaping
    temp_reach = 0.2
    temp_strike = 0.3

    # Smooth, bounded components in [0, 1]
    # Reaching the hammer
    r_reach = np.exp(-dist_eef_hammer / temp_reach)
    # Gripper closure bonus (encourage closing when close)
    gripper_closed = 1.0 - gripper_open
    r_grasp = r_reach * (1.0 - 0.5 * np.abs(gripper_open - 0.0)) # reward closer to closed gripper when near

    # Striking the nail with the hammer head
    r_strike = np.exp(-dist_hammer_target / temp_strike)

    # Stage weighting to form hierarchical progression
    # If hammer is far from target, focus on grasping. Once grasped/close, focus on striking.
    # Let's combine them into a single well-behaved reward in [0, 1].
    # Using a blended reward: reach/grasp gives up to 0.4, striking gives up to 0.6.
    
    comp1 = 0.4 * r_grasp
    comp2 = 0.6 * r_strike

    # Total unscaled reward in [0, 1]
    total_unscaled = comp1 + comp2

    # Map to [-1, 1] strictly
    # Total reward = 2 * total_unscaled - 1
    total_reward = 2.0 * total_unscaled - 1.0

    # Ensure individual components sum exactly to total_reward and stay in [-1, 1]
    # comp1 ranges [0, 0.4] -> scaled to [-0.4, 0.4] (or relative sharing)
    # Let's scale each component linearly: new_comp = 2 * comp - weight
    component_1 = 2.0 * comp1 - 0.4
    component_2 = 2.0 * comp2 - 0.6

    components = {
        "comp_grasp": component_1,
        "comp_strike": component_2
    }

    return total_reward, components
