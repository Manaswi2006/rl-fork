import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation
    # observation = [eef_x, eef_y, eef_z, gripper_open_norm, hammer_x, hammer_y, hammer_z, hammer_quat_w, ...]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Compute hammer head position
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # --- Analysis & Fixes ---
    # 1. The task score is 0.0 across all episodes, meaning the agent never successfully completes the task.
    #    The previous reward was heavily sparse or poorly shaped regarding the sequence (grasp -> lift/move -> hammer).
    # 2. We need a progressive, staged reward structure:
    #    - Stage 1: Reach the hammer and close the gripper.
    #    - Stage 2: Lift the hammer (z-position of hammer increases).
    #    - Stage 3: Move the hammer head toward the target nail position.
    
    # Distance from EEF to hammer
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    temp_reach = 0.2
    r_reach = np.exp(-dist_eef_hammer / temp_reach)

    # Gripper closure when close to hammer
    gripper_closed = 1.0 - gripper_open
    r_grasp = r_reach * gripper_closed

    # Hammer lifting reward: encourage hammer z to increase once close to EEF
    hammer_lift = np.clip(hammer_pos[2] - 0.05, 0.0, 0.5) # assuming table is around z=0.05
    temp_lift = 0.1
    r_lift = 1.0 - np.exp(-hammer_lift / temp_lift)

    # Hammering reward: distance from hammer head to target nail position
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)
    temp_hammer = 0.3
    r_hammer = np.exp(-dist_hammer_target / temp_hammer)

    # Conditional staging / shaping: only reward hammering significantly if the hammer is lifted or being grasped
    # To keep total reward strictly within [-1, 1], we can normalize each component to sum up to a max of 1.0 or average them out.
    # Let's use a weighted sum where weights sum to 1.0, then map to [-1, 1] or construct directly in [-1, 1].
    
    w_reach = 0.2
    w_lift = 0.3
    w_hammer = 0.5

    # Raw combined reward in [0, 1]
    raw_reward = w_reach * r_grasp + w_lift * r_lift + w_hammer * r_hammer

    # Map [0, 1] to [-1, 1]
    total_reward = 2.0 * raw_reward - 1.0

    # Individual components mapped to [-1, 1] to satisfy sum condition
    # total_reward = sum(components)
    comp_reach = 2.0 * (w_reach * r_grasp) - (w_reach)
    comp_lift = 2.0 * (w_lift * r_lift) - (w_lift)
    comp_hammer = 2.0 * (w_hammer * r_hammer) - (w_hammer)

    components = {
        "r_grasp": comp_reach,
        "r_lift": comp_lift,
        "r_hammer": comp_hammer
    }

    return total_reward, components
