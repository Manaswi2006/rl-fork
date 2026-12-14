import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for sweeping the green cube into the hole with the robot end-effector.
    Task scores are mostly 0, and the previous reward components were unscaled sums per episode (too large),
    causing poor learning signals. We need a well-shaped, bounded reward function.
    """
    # Unpack observations
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Distances
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    
    # Temperature parameters
    temp_hand = 0.2
    temp_target = 0.5
    
    # 1. Reaching/Sweeping Phase: Encourage hand to get close to the cube
    r_hand = np.exp(-dist_hand_to_obj / temp_hand)
    
    # 2. Goal Phase: Encourage cube to get close to the target hole
    r_target = np.exp(-dist_obj_to_target / temp_target)
    
    # Combine rewards into a well-balanced total reward within [-1, 1]
    # We weight r_hand (0.3) and r_target (0.7) so that the agent first learns to reach/push the cube,
    # and then learns to push it towards the target.
    total_reward = 0.3 * r_hand + 0.7 * r_target - 0.5  # shifted roughly into [-0.5, 0.5] range, or let's use direct scaling:
    
    # Let's map it cleanly to [0, 1] then subtract 0.5 to be centered, or directly sum weighted bounded components:
    # r_hand is in (0, 1], r_target is in (0, 1]
    # Total reward = 0.3 * r_hand + 0.7 * r_target
    # This naturally bounds total_reward in (0, 1]. Let's scale to [-0.5, 0.5] or keep in [0, 1].
    # The prompt requires total reward constrained to [-1, 1]. [0, 1] is valid.
    
    total_reward = 0.3 * r_hand + 0.7 * r_target
    total_reward = np.clip(total_reward, 0.0, 1.0)
    
    reward_components = {
        "r_hand": 0.3 * r_hand,
        "r_target": 0.7 * r_target,
    }
    
    return total_reward, reward_components
