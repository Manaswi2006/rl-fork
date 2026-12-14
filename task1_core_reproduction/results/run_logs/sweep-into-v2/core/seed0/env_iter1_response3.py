import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components
    # observation = [x_hand, y_hand, z_hand, gripper_open, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    hand_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Task feedback analysis:
    # 1. The task score is 0.0 throughout, meaning the task is not being solved, 
    #    and the previous components (which summed to ~280) completely drowned out any useful gradient.
    # 2. We need the total reward strictly bounded between -1 and 1, and the individual 
    #    components must sum exactly to the total reward.
    # 3. Let's define two bounded, well-scaled components:
    #    - r_approach: encourages the hand to be close to the object. Range [0, 0.5]
    #    - r_sweep: encourages the object to move towards the target (hole). Range [0, 0.5]
    
    dist_hand_to_obj = np.linalg.norm(hand_pos - obj_pos)
    dist_obj_to_target = np.linalg.norm(obj_pos - target_pos)
    
    # Temperature parameters for exponential scaling
    temp_hand = 0.3
    temp_target = 0.5
    
    # Component 1: Hand approaching the cube
    r_approach = 0.5 * np.exp(-dist_hand_to_obj / temp_hand)
    
    # Component 2: Cube approaching the target
    r_sweep = 0.5 * np.exp(-dist_obj_to_target / temp_target)
    
    # Total reward is the sum of components, strictly in range [0, 1] (which is within [-1, 1])
    reward = r_approach + r_sweep
    
    # Ensure numerical safety and strict bounds
    reward = np.clip(reward, 0.0, 1.0)
    
    reward_components = {
        "r_approach": r_approach,
        "r_sweep": r_sweep,
    }
    
    return reward, reward_components
