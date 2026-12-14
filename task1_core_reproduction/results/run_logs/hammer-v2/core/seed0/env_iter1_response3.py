import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observations
    # observation = [eef_x, eef_y, eef_z, gripper_open_norm, hammer_x, hammer_y, hammer_z, hammer_quat_w, hammer_quat_x, hammer_quat_y, hammer_quat_z]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Hammer head position
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # Distances
    dist_eef_to_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammerhead_to_target = np.linalg.norm(hammer_head_pos - target_pos)

    # 1. Reaching/Grasping component: use a smoother and wider exponential function
    # A larger temperature (e.g., 0.5) ensures a smooth gradient from far away.
    temp_reaching = 0.5
    r_reaching = np.exp(-dist_eef_to_hammer / temp_reaching)

    # 2. Lift/Hammering component: encourage moving the hammer head to the target nail position
    temp_hammer = 0.5
    r_hammer = np.exp(-dist_hammerhead_to_target / temp_hammer)

    # 3. Action penalty to prevent erratic movements and help stabilization
    action_penalty = np.sum(np.square(action))
    r_action = -0.01 * action_penalty

    # Combine components with strict weighting such that the raw sum is between 0 and 1,
    # then map to [-1, 1] to strictly obey the total reward bounds.
    # Weights: reaching (0.3), hammering (0.7)
    raw_reward = 0.3 * r_reaching + 0.7 * r_hammer + r_action
    
    # Clip raw_reward to [0, 1] just in case action penalty drops it below 0
    raw_reward = np.clip(raw_reward, 0.0, 1.0)

    # Scale total reward to [-1, 1]
    total_reward = 2.0 * raw_reward - 1.0

    # Scale components consistently so their sum equals total_reward
    # total_reward = sum(2 * component_weighted - weight_sum_offset) -> Let's cleanly define component values that sum to total_reward
    comp_reaching = 2.0 * (0.3 * r_reaching) - 0.3
    comp_hammer = 2.0 * (0.7 * r_hammer) - 0.7
    comp_action = 2.0 * r_action  # Note: r_action is already centered around 0 if unscaled, but let's balance precisely

    # Let's simplify: define individual components directly in [-0.5, 0.5] or similar, summing to total_reward.
    # Total reward = 0.6 * r_reaching + 1.4 * r_hammer + 2 * r_action - 1.0
    # Let's verify sum:
    # 0.6 * r_reaching - 0.3 + 1.4 * r_hammer - 0.7 + 2 * r_action = 0.6*r_reaching + 1.4*r_hammer + 2*r_action - 1.0
    # When r_reaching=1, r_hammer=1, action=0 -> 0.6 + 1.4 - 1.0 = 1.0 (Correct)
    # When r_reaching=0, r_hammer=0, action=0 -> 0 + 0 - 1.0 = -1.0 (Correct)

    r_reaching_component = 0.6 * r_reaching - 0.3
    r_hammer_component = 1.4 * r_hammer - 0.7
    r_action_component = 2.0 * r_action

    total_reward = r_reaching_component + r_hammer_component + r_action_component
    total_reward = np.clip(total_reward, -1.0, 1.0)

    components = {
        "r_reaching": r_reaching_component,
        "r_hammer": r_hammer_component,
        "r_action": r_action_component
    }

    return total_reward, components
