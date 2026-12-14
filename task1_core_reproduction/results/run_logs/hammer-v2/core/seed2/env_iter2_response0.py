import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for grasping a hammer and using it to hit a nail to a target position.
    
    Feedback analysis:
    - Score reached 1.0 occasionally! This means the task is learnable, but sparse or unstable.
    - Component magnitudes (`comp_grasp` up to 87, `comp_strike` up to 207) wildly violated the [-1, 1] constraint.
    - We must strictly ensure that every component and the total reward are bounded within [-1, 1],
      and that the sum of the components equals the total reward.
    """

    # Unpack observation
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Hammer head position
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # Distances
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)

    # Temperature parameters (named variables, not input variables)
    temp_reach = 0.2
    temp_strike = 0.3

    # Stage 1: Reach & Grasp the hammer
    # Exponential decay mapped to [0, 1]
    r_reach = np.exp(-dist_eef_hammer / temp_reach)
    gripper_closed = 1.0 - np.clip(gripper_open, 0.0, 1.0)
    # Reward high when close to hammer AND gripper is closed
    r_grasp_val = r_reach * gripper_closed

    # Stage 2: Hammer the nail to target position
    r_strike_val = np.exp(-dist_hammer_target / temp_strike)

    # Combine into a [0, 1] range total reward using a weighted sum
    # Give high priority to striking once the hammer is reached/grasped
    weight_grasp = 0.4
    weight_strike = 0.6
    
    unscaled_total = weight_grasp * r_grasp_val + weight_strike * r_strike_val

    # Map unscaled_total from [0, 1] to [-1, 1]
    total_reward = 2.0 * unscaled_total - 1.0

    # Ensure individual components also map linearly and sum up exactly to total_reward
    comp_grasp = 2.0 * (weight_grasp * r_grasp_val) - weight_grasp
    comp_strike = 2.0 * (weight_strike * r_strike_val) - weight_strike

    components = {
        "comp_grasp": comp_grasp,
        "comp_strike": comp_strike
    }

    return total_reward, components
