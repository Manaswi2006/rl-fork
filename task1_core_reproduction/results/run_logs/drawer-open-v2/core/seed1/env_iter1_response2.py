import numpy as np
def reward_function(observation, action, target_pos):
    # Extract relevant components from observation
    # observation = [pos_hand_xyz(3), gripper_open_norm(1), first_obj_pos_xyz(3), first_obj_quat(4)]
    pos_hand = observation[0:3]         # End-effector position (x,y,z)
    gripper_open = observation[3]       # Gripper opening, normalized (0 closed, 1 open)
    first_obj_pos = observation[4:7]    # Drawer handle position (x,y,z)

    # Compute distances
    dist_hand_to_handle = np.linalg.norm(pos_hand - first_obj_pos)
    dist_handle_to_target = np.linalg.norm(first_obj_pos - target_pos)

    # Temperature parameters for exponential scaling
    temp_hand_dist = 0.2
    temp_handle_target = 0.5

    # Individual reward components mapped strictly to [0, 1] range via exponential functions
    # 1. Reaching the handle: higher when end-effector is close to the handle
    r_hand_close = np.exp(-dist_hand_to_handle / temp_hand_dist)
    
    # 2. Opening the drawer: higher when handle is close to target position
    r_handle_target = np.exp(-dist_handle_to_target / temp_handle_target)

    # 3. Gripper action bonus: encourage keeping gripper closed (or small value) to hold handle
    r_gripper = 1.0 / (1.0 + np.abs(gripper_open))

    # Combine components with weights summing to 1.0, ensuring individual components 
    # directly sum to the final reward without messy scaling hacks that caused negative values.
    w_target = 0.6
    w_hand = 0.3
    w_gripper = 0.1

    comp_target = w_target * r_handle_target
    comp_hand = w_hand * r_hand_close
    comp_gripper = w_gripper * r_gripper

    # Total reward naturally falls within [0, 1]
    total_reward = comp_target + comp_hand + comp_gripper

    # Scale and shift from [0, 1] to [-1, 1] to strictly meet environment constraints
    total_reward = 2.0 * total_reward - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Scale the individual components so their sum precisely equals total_reward [-1, 1]
    # We can apply the same affine transformation (2 * x - w_i) to each component
    scaled_comp_target = 2.0 * comp_target - w_target
    scaled_comp_hand = 2.0 * comp_hand - w_hand
    scaled_comp_gripper = 2.0 * comp_gripper - w_gripper

    reward_components = {
        "handle_to_target": scaled_comp_target,
        "hand_to_handle": scaled_comp_hand,
        "gripper_action": scaled_comp_gripper,
    }

    return total_reward, reward_components
