import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Hammer head position
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # Policy Feedback Analysis:
    # 1. The score reached 1.0 in some episodes, which means the policy HAS successfully solved the task at times! 
    #    However, it's inconsistent (mean score 0.22).
    # 2. Component values (`comp_grasp` and `comp_strike`) ranged far outside [-1, 1], indicating that 
    #    while the sum logic was intended, the returned components did not strictly sum to a [-1, 1] total reward 
    #    due to improper scaling and inconsistent linear transformations.
    # 3. We need strictly bounded components that sum to a total reward strictly in [-1, 1].

    # Distances
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)

    # Temperature parameters for exponential shaping
    temp_reach = 0.2
    temp_strike = 0.3

    # Normalized exponential rewards in [0, 1]
    r_reach = np.exp(-dist_eef_hammer / temp_reach)
    
    # Gripper closure reward when close to hammer
    gripper_closed = 1.0 - np.clip(gripper_open, 0.0, 1.0)
    r_grasp = r_reach * (0.3 + 0.7 * gripper_closed)

    r_strike = np.exp(-dist_hammer_target / temp_strike)

    # Combine into two distinct components that sum to [0, 1]
    # Component 1: Reaching & Grasping the hammer (weight 0.4)
    # Component 2: Hitting the nail with the hammer (weight 0.6)
    c1 = 0.4 * r_grasp
    c2 = 0.6 * r_strike

    total_unscaled = c1 + c2  # in [0, 1]

    # Map total reward strictly to [-1, 1] via linear scaling: total = 2 * total_unscaled - 1
    total_reward = 2.0 * total_unscaled - 1.0

    # Ensure individual components sum exactly to total_reward:
    # total_reward = (2*c1 - 0.4) + (2*c2 - 0.6) = 2*(c1 + c2) - 1.0
    comp_grasp_val = 2.0 * c1 - 0.4
    comp_strike_val = 2.0 * c2 - 0.6

    components = {
        "comp_grasp": comp_grasp_val,
        "comp_strike": comp_strike_val
    }

    return total_reward, components
