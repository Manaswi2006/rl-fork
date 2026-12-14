import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function based on policy feedback.
    Feedback analysis:
    - Task score is stuck at 0.0 (Max 1.0 indicates episodic success is reached sometimes, but mean is very low).
    - The previous reward components `r_grasp` and `r_hammer` were unscaled cumulative episode sums / raw values, and the total reward constraint [-1, 1] was violated by scaling only the end result.
    - We need to strictly bound the total reward and individual components between [-1, 1] at every step, making sure the components sum up to the total reward exactly.
    - To help the agent progress from grasping to hammering, we use staged rewards or a more robust potential-based shaping, while keeping the scale tight.
    """

    # Unpack observation
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Hammer head position
    hammer_head_pos = hammer_pos + np.array([0.16, 0.06, 0.0])

    # 1. Grasping Phase Component: Distance from EEF to hammer + gripper closing
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    temp_grasp_dist = 0.5
    r_grasp_dist = np.exp(-dist_eef_hammer / temp_grasp_dist)
    
    # Reward for closing gripper when close to the hammer
    gripper_closed = 1.0 - gripper_open  # 1 when closed, 0 when open
    # Only reward closing gripper if close to hammer
    r_grasp = r_grasp_dist * (0.5 + 0.5 * gripper_closed)

    # 2. Hammering Phase Component: Distance from hammer head to target nail position
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)
    temp_hammer = 0.3
    r_hammer = np.exp(-dist_hammer_target / temp_hammer)

    # Combine phases: Encourage grasping first, then hammering once grasp is strong or smoothly blended.
    # We can define a success-gated or additive reward that stays strictly in [-1, 1].
    # Let's map r_grasp and r_hammer into sub-ranges that sum up to a total reward in [-1, 1].
    
    # Normalize components to [-0.5, 0.5] each, so their sum is in [-1, 1]
    # r_grasp ranges from [0, 1] -> map to [-0.5, 0.5] via (r_grasp - 0.5)
    # r_hammer ranges from [0, 1] -> map to [-0.5, 0.5] via (r_hammer - 0.5)
    
    comp_grasp = 0.5 * r_grasp - 0.25
    comp_hammer = 0.5 * r_hammer - 0.25

    # Total reward is the sum of components, strictly in [-1, 1]
    total_reward = comp_grasp + comp_hammer

    components = {
        "r_grasp": comp_grasp,
        "r_hammer": comp_hammer
    }

    return total_reward, components
