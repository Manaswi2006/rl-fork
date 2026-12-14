import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for grasping a hammer and hammering a nail to the target position.
    
    Analysis of previous feedback:
    - Task scores remain 0.0, meaning the agent is not successfully completing the full sequence.
    - r_grasp and r_hammer magnitudes were unscaled / summed across timesteps in logging, but the absolute rewards need strict bounds and better shaping.
    - Specifically, exponential rewards with very small temperatures (e.g., 0.1, 0.05) create extremely steep gradients that are hard to optimize from scratch, or zones of zero gradient where the agent gets stuck.
    - We need staged rewards (progressive milestones):
        1. Reach the hammer handle with the end-effector.
        2. Grasp the hammer (close gripper when close to hammer).
        3. Move the hammer head toward the nail target position.
    - Total reward must be strictly bounded in [-1, 1] at every timestep, and components must sum exactly to the total reward.
    """

    # Unpack observation
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Hammer head position
    hammer_head_pos = hammer_pos + np.array([0.16, 0.06, 0.0])

    # 1. Stage 1: Reaching the hammer handle
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    temp_reach = 0.5
    r_reach = np.exp(-dist_eef_hammer / temp_reach)

    # 2. Stage 2: Grasping the hammer (close gripper when near hammer)
    # Gripper open is usually in [0, 1] or similar; let's reward closing the gripper when close to the hammer
    gripper_closed = 1.0 - np.clip(gripper_open, 0.0, 1.0)
    r_grasp = r_reach * gripper_closed

    # 3. Stage 3: Hammering (move hammer head to target nail position)
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)
    temp_hammer = 1.0
    r_hammer = np.exp(-dist_hammer_target / temp_hammer)

    # To ensure sequential dependency, we can condition hammering progress on having grasped the hammer, 
    # or simply sum them with appropriate weights so total reward is within [-1, 1].
    # Let's design a combined reward in [0, 1] and then map to [-1, 1].
    # Weights: reaching/grasping (0.4), hammering (0.6)
    w_reach = 0.2
    w_grasp = 0.2
    w_hammer = 0.6

    comp_reach = w_reach * r_reach
    comp_grasp = w_grasp * r_grasp
    comp_hammer = w_hammer * r_hammer

    total_unscaled = comp_reach + comp_grasp + comp_hammer  # range roughly [0, 1]

    # Map total from [0, 1] to [-1, 1]
    total_reward = 2.0 * total_unscaled - 1.0

    # Scale components so they sum exactly to total_reward
    # total_reward = sum(2 * comp_i) - 1 -> distribute the -1 or scale components directly.
    # A cleaner way to satisfy component sum == total_reward in [-1, 1]:
    # Let each component be scaled such that sum equals 2 * total_unscaled - 1.
    # For instance, allocate the bias (-1) across components proportionally or put it all in one, 
    # or simply define components directly on a [-1, 1] scale.

    # Let's redefine components directly on [-1, 1] sub-ranges or proportional scaling:
    # component_i_scaled = 2 * comp_i - weight_i (since sum of weights = 1.0)
    r_reach_scaled = 2.0 * comp_reach - w_reach
    r_grasp_scaled = 2.0 * comp_grasp - w_grasp
    r_hammer_scaled = 2.0 * comp_hammer - w_hammer

    total_reward = r_reach_scaled + r_grasp_scaled + r_hammer_scaled

    components = {
        "r_reach": r_reach_scaled,
        "r_grasp": r_grasp_scaled,
        "r_hammer": r_hammer_scaled,
    }

    return total_reward, components
