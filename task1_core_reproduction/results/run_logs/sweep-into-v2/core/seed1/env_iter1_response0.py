import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for sweeping the green cube into the hole.
    Task analysis:
    - Task scores are 0.0, indicating the agent is failing to solve the task or the reward doesn't guide it effectively.
    - Previous component values were large because they were summed over all timesteps or unscaled properly.
    - We need a dense, step-wise shaping reward bounded between [-1, 1] per step that directly encourages:
      1. Reaching the cube with the end-effector (hand_to_cube).
      2. Pushing the cube towards the target hole (cube_to_target).
    """
    
    # Unpack observation components
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Compute distances
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    
    # Temperature parameters
    temp_hand = 0.2
    temp_target = 0.5
    
    # Shape components to be strictly in [0, 1] per step
    # When hand is on the object, r_hand = 1. Far away, r_hand -> 0.
    r_hand = np.exp(-dist_hand_to_obj / temp_hand)
    
    # When object is at the target, r_target = 1. Far away, r_target -> 0.
    r_target = np.exp(-dist_obj_to_target / temp_target)
    
    # Combine components: 
    # If the hand is not near the object, we primarily reward getting to the object.
    # Once near the object, or to guide the whole process smoothly, we blend them or weight them.
    # Let's use a multiplicative approach or a weighted sum bounded in [0, 1].
    # For a sweeping task, the hand needs to be behind/touching the cube pushing towards the target.
    # A simple weighted sum that totals to a maximum of 1.0:
    
    w_hand = 0.3
    w_target = 0.7
    
    reward = w_hand * r_hand + w_target * r_target
    
    # Since r_hand and r_target are in [0, 1], reward is naturally in [0, 1].
    # To map to [-1, 1] or keep in [0, 1] (both satisfy constrained to [-1, 1]), 
    # let's keep it in [0, 1] by scaling or shift if needed, but [0, 1] is valid.
    # Let's ensure sum matches total exactly:
    comp_hand = w_hand * r_hand
    comp_target = w_target * r_target
    
    total_reward = comp_hand + comp_target
    
    reward_components = {
        "hand_to_cube": comp_hand,
        "cube_to_target": comp_target,
    }
    
    return total_reward, reward_components
