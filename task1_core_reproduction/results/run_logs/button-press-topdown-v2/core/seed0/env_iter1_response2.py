import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for pressing a red button down completely.
    
    Observation layout:
    - pos_eef[:3]: eef_pos (0:3)
    - gripper_distance_apart[0]: gripper_open (3)
    - first_obj_pos[:3]: obj_pos (4:7)
    - first_obj_quat[:4]: obj_quat (7:11)
    
    Action layout:
    - [delta_x, delta_y, delta_z, gripper_torque]
    """
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]
    
    # Analysis of previous run:
    # - Task scores were 0.0, meaning the agent never successfully triggered the sparse task success.
    # - distance_reward and gripper_reward had magnitudes in the hundreds (badly scaled/unbounded sum).
    # - We need to strictly bound individual components and sum them to a total reward within [-1, 1].

    # 1. Reaching reward: Encourage end-effector to get close to the button
    dist = np.linalg.norm(eef_pos - obj_pos)
    temp_reach = 5.0
    r_reach = np.exp(-temp_reach * dist)  # Ranges in (0, 1]

    # 2. Alignment above the button: Encourage end-effector x, y to match button x, y before pressing
    xy_dist = np.linalg.norm(eef_pos[:2] - obj_pos[:2])
    temp_align = 10.0
    r_align = np.exp(-temp_align * xy_dist)  # Ranges in (0, 1]

    # 3. Pressing reward: Encourage the button to move downward towards target_pos[2]
    # Assuming initial button z is higher than target_pos[2]
    # As the button is pressed down, obj_pos[2] decreases towards target_pos[2].
    press_progress = np.clip((obj_pos[2] - target_pos[2]) / 0.05, -1.0, 1.0)
    # When unpressed, obj_pos[2] ~ target_pos[2] + 0.04 (say), progress goes from 0 to 1 as it moves down.
    # Let's define press reward based on height reduction:
    initial_button_z_approx = target_pos[2] + 0.04  # standard button travel
    current_travel = np.clip(initial_button_z_approx - obj_pos[2], 0.0, 0.04)
    r_press = current_travel / 0.04  # Ranges in [0, 1]

    # Combine components with weights summing to 1.0, ensuring total reward is within [-1, 1]
    w_reach = 0.3
    w_align = 0.2
    w_press = 0.5

    total_reward = w_reach * r_reach + w_align * r_align + w_press * r_press
    
    # Scale down total reward to strictly stay within [-1, 1] (though max here is 1.0)
    total_reward = np.clip(total_reward, 0.0, 1.0)
    
    # Scale individual components so their sum equals total_reward exactly
    r_reach_comp = w_reach * r_reach
    r_align_comp = w_align * r_align
    r_press_comp = w_press * r_press

    return total_reward, {
        "reach_reward": r_reach_comp,
        "align_reward": r_align_comp,
        "press_reward": r_press_comp,
    }
