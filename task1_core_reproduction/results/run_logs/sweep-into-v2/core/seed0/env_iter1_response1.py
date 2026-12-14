import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components
    # observation = [x_hand, y_hand, z_hand, gripper_open, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Task analysis:
    # 1. The previous task score was 0.0, indicating the agent never succeeded or received sparse success feedback.
    # 2. The previous reward components were dominating the range (magnitudes of 80-200), severely overpowering any proper signal and violating [-1, 1].
    # 3. We need a well-scaled, strictly bounded reward function in [-1, 1] that guides the agent from:
    #    - Phase 1: Moving the hand to the object to sweep it.
    #    - Phase 2: Moving the object toward the target position (hole).

    # Compute distances
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)

    # Temperature parameters
    temp_hand = 0.3
    temp_target = 0.5

    # Normalized exponential rewards in range (0, 1]
    r_hand_to_obj = np.exp(-dist_hand_to_obj / temp_hand)
    r_obj_to_target = np.exp(-dist_obj_to_target / temp_target)

    # Combine the components such that total reward is strictly within [-1, 1]
    # We weight progress towards moving the object to target higher than just hand positioning,
    # while ensuring sum is bounded correctly.
    # Let's allocate weights: 0.3 for approaching with hand, 0.7 for pushing/sweeping to target.
    w_hand = 0.3
    w_target = 0.7

    component_hand = w_hand * r_hand_to_obj
    component_target = w_target * r_obj_to_target

    # Total reward is the sum of components, naturally bounded in [0, 1] (thus inside [-1, 1])
    reward = component_hand + component_target
    
    # Ensure strict clipping just in case
    reward = np.clip(reward, -1.0, 1.0)

    reward_components = {
        "component_hand": component_hand,
        "component_target": component_target,
    }

    return reward, reward_components
