import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function to open a drawer with the robot end-effector.
    - observation: [pos_hand(3), gripper_open(1), first_obj_pos(3), first_obj_quat(4)]
    - action: [delta_x, delta_y, delta_z, gripper_torque]
    - target_pos: target position of the drawer handle
    """
    # Extract states
    pos_hand = observation[0:3]
    gripper_open = observation[3]
    first_obj_pos = observation[4:7]

    # Distances
    dist_hand_to_handle = np.linalg.norm(pos_hand - first_obj_pos)
    dist_handle_target = np.linalg.norm(first_obj_pos - target_pos)

    # Temperature parameters for shaping
    temp_hand = 0.2
    temp_target = 0.5

    # Component 1: Reaching the handle (bounded in [0, 1])
    r_hand = np.exp(-dist_hand_to_handle / temp_hand)

    # Component 2: Moving the handle towards the target (bounded in [0, 1])
    r_target = np.exp(-dist_handle_target / temp_target)

    # Component 3: Action penalty to ensure smooth movements and stable gripping
    r_action = -np.mean(np.square(action))  # negative value, but small

    # Combine components cleanly so the sum matches total reward and is strictly in [-1, 1]
    # We weight r_hand and r_target positively, and give a tiny weight to action penalty.
    # Let's define raw reward in [0, 1] then map to [-1, 1].
    # To keep components directly summing to the total, we can weight them to sum to 1.0 (before mapping).
    
    w_hand = 0.4
    w_target = 0.6
    
    # Base reward in [0, 1]
    base_reward = w_hand * r_hand + w_target * r_target
    
    # Map from [0, 1] to [-1, 1]
    total_reward = 2.0 * base_reward - 1.0
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Individual components scaled correspondingly so their sum equals total_reward
    r_hand_component = (2.0 * w_hand * r_hand) - (w_hand)
    r_target_component = (2.0 * w_target * r_target) - (w_target)

    reward_components = {
        "hand_to_handle": float(r_hand_component),
        "handle_to_target": float(r_target_component)
    }

    return float(total_reward), reward_components
