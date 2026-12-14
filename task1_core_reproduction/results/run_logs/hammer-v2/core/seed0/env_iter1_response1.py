import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Compute hammer head position
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # Distances
    dist_eef_to_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammerhead_to_target = np.linalg.norm(hammer_head_pos - target_pos)

    # Stage-based reward design:
    # Stage 1: Reach and grasp the hammer. 
    # Use a wider temperature so gradients are present from a distance.
    temp_reach = 0.5
    r_reach = np.exp(-dist_eef_to_hammer / temp_reach)

    # Gripper closing bonus when close to the hammer
    gripper_closed = 1.0 - gripper_open
    r_grasp = r_reach * (0.5 + 0.5 * gripper_closed)

    # Stage 2: Hammering the nail (only incentivized when gripper is somewhat closed or close to hammer)
    # Use a wider temperature for early exploration of hammering
    temp_hammer = 1.0
    r_hammer = np.exp(-dist_hammerhead_to_target / temp_hammer)

    # Combine stages: once the hammer is close to the end-effector or grasped, hammer reward activates more
    # But to keep things simple and continuous, we use a weighted combination where grasping leads to hammering.
    # We also normalize each component to [0, 1] and then combine them into a tight [-1, 1] range.

    # Total unscaled reward between 0 and 1
    # If not grasping, r_hammer is multiplied by r_reach to prevent hammering without holding the hammer.
    combined_reward = 0.3 * r_grasp + 0.7 * (r_reach * r_hammer)

    # Constrain total reward strictly to [-1, 1] via linear mapping from [0, 1]
    total_reward = 2.0 * combined_reward - 1.0

    # Ensure individual components sum exactly to total_reward
    # We split the scaling of total_reward proportionally between components
    comp_grasp = 0.3 * r_grasp
    comp_hammer = 0.7 * (r_reach * r_hammer)
    
    # Scale components to match the [-1, 1] shift (each gets half of the offset or proportional)
    # To satisfy sum(components) == total_reward:
    # total_reward = 2 * (comp_grasp + comp_hammer) - 1 = (2 * comp_grasp - 0.5) + (2 * comp_hammer - 0.5)
    # Let's define components directly such that their sum equals total_reward.
    
    scale_factor = 2.0
    scaled_r_grasp = scale_factor * comp_grasp - 0.3
    scaled_r_hammer = scale_factor * comp_hammer - 0.7
    
    # Check: scaled_r_grasp + scaled_r_hammer = 2*(comp_grasp + comp_hammer) - 1.0 = total_reward. Perfect.

    components = {
        "r_grasp": scaled_r_grasp,
        "r_hammer": scaled_r_hammer,
    }

    return total_reward, components
