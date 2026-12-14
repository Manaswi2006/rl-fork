import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observations
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Distances
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    
    # Temperature parameters
    temp_hand = 0.2
    temp_target = 0.5
    
    # Bounded reward components mapped strictly between 0 and 1 using exp
    # 1. Encourage hand to approach the cube
    r_hand = np.exp(-dist_hand_to_obj / temp_hand)
    
    # 2. Encourage cube to approach the target hole
    r_target = np.exp(-dist_obj_to_target / temp_target)
    
    # We want to shape the total reward so that the agent prioritizes 
    # moving the hand to the cube first, and then moving the cube to the target.
    # Total reward scaled to be strictly within [-1, 1].
    # Let's weight r_hand (0.3) and r_target (0.7), and subtract 0.5 to balance or scale.
    # Actually, to make total reward precisely range within [-1, 1] and be a direct sum:
    # Let's define individual components such that they sum directly to the total reward and stay within bounds.
    
    # Let's scale components directly:
    # r_hand_comp ranges [0, 0.3]
    # r_target_comp ranges [0, 0.7]
    # Total sum will be in [0, 1]. We can shift and scale to [-1, 1] or keep in [0, 1].
    # The prompt requires total reward constrained to [-1, 1] and sum of components equal to total reward.
    
    r_hand_comp = 0.3 * r_hand
    r_target_comp = 0.7 * r_target
    
    # Total reward in [0, 1]
    reward = r_hand_comp + r_target_comp
    
    # To use the full [-1, 1] range effectively:
    # Let's center components around 0: 
    # component = weight * (exp(...) - 0.5)
    r_hand_comp = 0.4 * (np.exp(-dist_hand_to_obj / temp_hand) - 0.5)     # range roughly [-0.2, 0.2]
    r_target_comp = 0.6 * (np.exp(-dist_obj_to_target / temp_target) - 0.5) # range roughly [-0.3, 0.3]
    
    reward = r_hand_comp + r_target_comp
    reward = np.clip(reward, -1.0, 1.0)
    
    reward_components = {
        "r_hand_to_obj": r_hand_comp,
        "r_obj_to_target": r_target_comp,
    }
    
    return reward, reward_components
