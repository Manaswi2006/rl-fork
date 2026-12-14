import numpy as np
def reward_function(observation, action, target_pos):
    # Extract relevant components from observation
    # observation = [pos_hand_xyz(3), gripper_open_norm(1), first_obj_pos_xyz(3), first_obj_quat(4)]
    pos_hand = observation[0:3]         # End-effector position (x,y,z)
    gripper_open = observation[3]       # Gripper opening, normalized (0 closed, 1 open)
    first_obj_pos = observation[4:7]    # Drawer handle position (x,y,z)

    # Compute distance from end-effector to drawer handle
    dist_hand_to_handle = np.linalg.norm(pos_hand - first_obj_pos)
    # Compute distance from drawer handle to target position
    dist_handle_to_target = np.linalg.norm(first_obj_pos - target_pos)

    # Simplified shaping to provide a dense, continuous gradient towards solving the task:
    # 1. Approach phase: Get hand close to handle
    # 2. Opening phase: Move handle to target
    
    # We use simpler negative distance penalties that naturally stay bounded in [-1, 0] or similar range,
    # or exponential components with clearly separated scales.
    
    # Temperature parameters
    temp_hand = 0.2
    temp_target = 0.5

    # Bounded components in [0, 1]
    r_hand = np.exp(-dist_hand_to_handle / temp_hand)
    r_target = np.exp(-dist_handle_to_target / temp_target)

    # Combine components so that reaching the handle is a prerequisite for moving the drawer, 
    # or just sum them with weights ensuring the total reward fits strictly in [-1, 1].
    # Let's map total reward to [-1, 1] using a simple convex combination:
    # If hand is far, r_hand is small. If handle reaches target, r_target is 1.
    
    # Total reward calculation in [0, 1]
    raw_reward = 0.3 * r_hand + 0.7 * r_target
    
    # Scale to [-1, 1]: since raw_reward is in [0, 1], (2 * raw_reward - 1) is in [-1, 1].
    total_reward = 2.0 * raw_reward - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Break down the individual reward components such that their sum equals total_reward
    # total_reward = 2 * (0.3 * r_hand + 0.7 * r_target) - 1
    #              = (0.6 * r_hand - 0.5) + (1.4 * r_target - 0.5)
    comp_hand = 0.6 * r_hand - 0.5
    comp_target = 1.4 * r_target - 0.5

    reward_components = {
        "hand_to_handle": comp_hand,
        "handle_to_target": comp_target
    }

    return total_reward, reward_components
