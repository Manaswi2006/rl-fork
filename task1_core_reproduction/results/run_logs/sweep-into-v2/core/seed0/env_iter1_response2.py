import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for sweeping a green cube into a hole with the robot end-effector.
    Task scores are 0, indicating the previous reward formulation failed to guide the policy effectively.
    The previous components had large magnitudes (~100) and didn't correlate with success.
    
    We will redesign the reward:
    1. Distance from hand to cube (encouraging the hand to approach and contact the cube).
    2. Distance from cube to target (encouraging the cube to move towards the hole).
    3. Alignment reward: encouraging the hand to be positioned *behind* the cube relative to the target, 
       which is essential for sweeping/pushing the cube towards the target rather than pushing it away.
    """
    
    # Unpack observation components
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # 1. Distance from hand to object
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    
    # 2. Distance from object to target (hole)
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    
    # 3. Sweeping alignment: vector from target to obj (direction we want the object to move)
    # We want the hand to be on the opposite side of the target relative to the cube, 
    # meaning vector(hand -> obj) should align with vector(obj -> target)
    target_to_obj = obj_pos - target_pos
    target_to_obj_norm = np.linalg.norm(target_to_obj) + 1e-6
    dir_to_target = target_to_obj / target_to_obj_norm
    
    hand_to_obj = obj_pos - hand_pos
    hand_to_obj_norm = np.linalg.norm(hand_to_obj) + 1e-6
    dir_hand_to_obj = hand_to_obj / hand_to_obj_norm
    
    # Dot product: 1 if hand is directly behind the cube pushing towards the target, -1 otherwise
    alignment = np.dot(dir_hand_to_obj, dir_to_target)
    # Map alignment from [-1, 1] to [0, 1]
    r_alignment = (alignment + 1.0) / 2.0  # Range [0, 1]
    
    # Temperature parameters for exponential scaling
    temp_hand_obj = 0.3
    temp_obj_target = 0.5
    
    # Exponential shaping for distances (bounded in [0, 1])
    r_hand_to_obj = np.exp(-dist_hand_to_obj / temp_hand_obj)
    r_obj_to_target = np.exp(-dist_obj_to_target / temp_obj_target)
    
    # Task success bonus if cube is very close to the target
    success_bonus = 1.0 if dist_obj_to_target < 0.05 else 0.0
    
    # Combine components to form total reward strictly within [-1, 1]
    # Weights sum to 1.0
    w_hand = 0.2
    w_obj = 0.4
    w_align = 0.2
    w_success = 0.2
    
    total_raw = (
        w_hand * r_hand_to_obj +
        w_obj * r_obj_to_target +
        w_align * r_alignment +
        w_success * success_bonus
    )
    
    # Ensure total reward is strictly bounded in [-1, 1]
    reward = np.clip(total_raw, 0.0, 1.0)
    
    # Individual reward components summing up to the total reward
    reward_components = {
        "r_hand_to_obj": w_hand * r_hand_to_obj,
        "r_obj_to_target": w_obj * r_obj_to_target,
        "r_alignment": w_align * r_alignment,
        "success_bonus": w_success * success_bonus,
    }
    
    return reward, reward_components
