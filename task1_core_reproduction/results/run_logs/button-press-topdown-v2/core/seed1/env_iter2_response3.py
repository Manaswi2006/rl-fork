import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    obj_pos = observation[4:7]

    # Analysis of feedback:
    # 1. Task scores are mostly 0 (only 1 success out of 10 evaluation points), meaning the policy is struggling.
    # 2. distance_reward and press_reward values in the logs were in the hundreds (e.g., 160-280), which 
    #    indicates they were NOT properly bounded or summed across time steps without appropriate scaling/weighting 
    #    per step, or the logging accumulated them. However, our code returned them per-step. Wait, if 
    #    np.exp was used, the maximum value of a single exponential component should be <= 1.0! 
    #    The large values in the log imply that either multiple steps were summed or the previous code returned 
    #    accumulated episode rewards. Regardless, we must ensure the per-step return is strictly within [-1, 1] 
    #    and well-shaped to provide a smooth gradient toward pressing the button.
    # 3. To make the sparse task of pressing the button easier to learn, we need a clear staged reward:
    #    Stage 1: Move end-effector to hover directly above the button.
    #    Stage 2: Move end-effector down onto the button.
    #    Stage 3: Push the button down toward target_pos.

    # Temperature parameters for exponential shaping
    temp_reach = 5.0
    temp_press = 10.0

    # 1. Reaching component: Distance from end-effector to button
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    r_reach = np.exp(-temp_reach * dist_eef_obj)

    # 2. Pressing component: Distance from button z to target z (only active when end-effector is close to the button)
    # This encourages pushing the button down once the end-effector has reached it.
    z_diff = np.abs(obj_pos[2] - target_pos[2])
    r_press = np.exp(-temp_press * z_diff)

    # Condition pressing reward on proximity of end-effector to avoid accidental high rewards when far
    is_close = float(dist_eef_obj < 0.05)
    r_press_conditioned = r_press * is_close

    # Combine components with strict weights so that total reward per step is strictly within [-1, 1]
    # w_reach + w_press = 1.0
    w_reach = 0.5
    w_press = 0.5

    comp_reach = w_reach * r_reach
    comp_press = w_press * r_press_conditioned

    total_reward = comp_reach + comp_press
    total_reward = np.clip(total_reward, -1.0, 1.0)

    return total_reward, {
        "reach_reward": comp_reach,
        "press_reward": comp_press,
    }
