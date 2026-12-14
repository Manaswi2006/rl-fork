import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation
    # observation = [eef_x, eef_y, eef_z, gripper_open_norm, hammer_x, hammer_y, hammer_z, hammer_quat_w, ...]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Hammer head position
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # Policy Feedback Analysis:
    # 1. Task scores successfully reached 1.0 occasionally! This means the agent *can* solve the task, 
    #    but it's inconsistent (mean score 0.22).
    # 2. Component magnitudes were previously unconstrained (e.g., comp_strike up to 200, comp_grasp up to 87), 
    #    violating the strict [-1, 1] constraint rule required by the environment.
    # 3. We need to strictly bound the total reward and all individual components to [-1, 1], 
    #    while ensuring sum(components) == total_reward.

    # Distances
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)

    # Temperature parameters for smooth shaping
    temp_reach = 0.2
    temp_strike = 0.5

    # Normalized reach and grasp components in [0, 1]
    r_reach = np.exp(-dist_eef_hammer / temp_reach)
    gripper_closed = 1.0 - gripper_open
    r_grasp = r_reach * (0.5 + 0.5 * gripper_closed)

    # Normalized strike component in [0, 1]
    r_strike = np.exp(-dist_hammer_target / temp_strike)

    # Combine into a [0, 1] range: e.g., 40% grasping, 60% hammering
    # To encourage sequential progression: once grasped, strike reward matters more.
    # Let's use a direct weighted sum in [0, 1]:
    unscaled_grasp = 0.4 * r_grasp
    unscaled_strike = 0.6 * r_strike
    unscaled_total = unscaled_grasp + unscaled_strike  # in [0, 1]

    # Map from [0, 1] to [-1, 1] for total reward
    total_reward = 2.0 * unscaled_total - 1.0

    # Ensure individual components also map to range such that sum(components) == total_reward
    # comp_grasp in [-0.4, 0.4], comp_strike in [-0.6, 0.6] -> sum in [-1, 1]
    comp_grasp = 2.0 * unscaled_grasp - 0.4
    comp_strike = 2.0 * unscaled_strike - 0.6

    components = {
        "comp_grasp": comp_grasp,
        "comp_strike": comp_strike
    }

    return total_reward, components
