import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Analysis of previous run:
    # - Task score is constantly 0.0, meaning the agent fails to press the button.
    # - distance_reward and gripper_reward were completely unscaled in magnitude (reaching hundreds),
    #   completely drowning out the press_reward.
    # - We must strictly bound all components and weights so that their sum is strictly within [-1, 1].

    # Temperature parameters for smooth exponential transforms
    temp_dist = 2.0
    temp_press = 5.0

    # 1. Reaching reward: Encourage end-effector to get close to the button top surface (slightly above obj_pos initially)
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    r_dist = np.exp(-temp_dist * dist_eef_obj)  # ranges in (0, 1]

    # 2. Pressing reward: Encourage the button position to move downward towards target_pos
    # target_pos[2] is the pressed down z-coordinate
    press_depth = np.clip(obj_pos[2] - target_pos[2], -0.05, 0.0) # negative as it moves down, or 0 to max depth
    # Let's measure progress from initial/current obj_pos towards target_pos[2]. 
    # Assuming standard button travel is ~0.03m.
    button_travel = np.clip((obj_pos[2] - target_pos[2]) / 0.03, -1.0, 0.0) # -1 when fully pressed, 0 at start
    press_progress = -button_travel # 0 at start, 1 when fully pressed
    r_press = 1.0 - np.exp(-temp_press * press_progress) # ranges in [0, 1 - 1/e] roughly

    # 3. Alignment reward: Ensure EEF is directly above/aligned with the button in XY plane before pressing down
    xy_dist = np.linalg.norm(eef_pos[:2] - obj_pos[:2])
    r_align = np.exp(-5.0 * xy_dist)

    # Weights for each component, ensuring sum of weights <= 1.0 so total reward is in [-1, 1]
    w_dist = 0.2
    w_align = 0.3
    w_press = 0.5

    # Scale components
    comp_dist = w_dist * r_dist
    comp_align = w_align * r_align
    comp_press = w_press * r_press

    total_reward = comp_dist + comp_align + comp_press
    total_reward = np.clip(total_reward, -1.0, 1.0)

    return total_reward, {
        "distance_reward": comp_dist,
        "alignment_reward": comp_align,
        "press_reward": comp_press,
    }
