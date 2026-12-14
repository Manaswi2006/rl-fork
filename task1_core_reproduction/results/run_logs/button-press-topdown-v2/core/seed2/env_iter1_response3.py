import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Analysis from previous training feedback:
    # 1. press_reward was always 0.0: The button position (obj_pos[2]) probably doesn't change easily or target_pos[2] 
    #    doesn't match the coordinate frame where pressing happens. Instead, we should reward moving the end-effector 
    #    directly *to* the button and then *downward* through the button's position.
    # 2. distance_reward and gripper_reward were completely unscaled (magnitudes in hundreds), dominating the reward and 
    #    causing unstable optimization. We need properly bounded and scaled components whose sum equals total reward in [-1, 1].

    # Component 1: End-effector to button distance reward
    # Encourage the end-effector to get close to the top of the button
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    temp_dist = 5.0
    r_dist = np.exp(-temp_dist * dist_eef_obj)  # ranges in (0, 1]

    # Component 2: Pressing reward (Vertical alignment & downward movement)
    # When close to the button, encourage the end-effector to be at or slightly below the button surface
    # target_pos is the button target position. Let's reward eef z-coordinate getting closer to target_pos[2].
    z_diff = np.abs(eef_pos[2] - target_pos[2])
    temp_press = 10.0
    r_press = np.exp(-temp_press * z_diff)  # ranges in (0, 1]

    # Component 3: Action smoothness / penalty for erratic actions or keep gripper neutral
    # Instead of punishing open/close heavily which led to massive negative sums, use action magnitude penalty.
    temp_act = 1.0
    r_action = -np.mean(np.square(action))  # ranges in [-1, 0]

    # Combine components cleanly with strict weights summing to 1 for the positive parts, 
    # or structure total reward to strictly stay within [-1, 1].
    # Let's formulate a strictly bounded total reward:
    # Primary objective: be close to button AND press down.
    
    # Stage-based shaping: if close to button, reward pressing down more heavily.
    approach_success = r_dist  # [0, 1]
    press_success = r_press    # [0, 1]

    # Total reward combination
    # We want total_reward in [-1, 1].
    # Let's weight them so sum <= 1.
    w_dist = 0.4
    w_press = 0.5
    w_act = 0.1

    total_reward = (w_dist * approach_success) + (w_press * press_success) + (w_act * r_action)
    
    # Final clip just in case
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Individual components must sum to total_reward
    comp_dist = w_dist * approach_success
    comp_press = w_press * press_success
    comp_action = w_act * r_action

    return total_reward, {
        "approach_reward": comp_dist,
        "press_reward": comp_press,
        "action_penalty": comp_action,
    }
