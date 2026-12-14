import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Analysis of previous feedback:
    # 1. Task scores are frequently 0, but occasionally 1.0. The task is learnable, but sparse.
    # 2. press_reward was always 0.0 because obj_pos[2] never reached below target_pos[2] or the definition was flawed.
    #    We need a continuous shaping reward that guides the end-effector *to* the button, and *then* pushes the button down.
    # 3. distance_reward had huge magnitudes (summing over episode steps without scaling per step).
    # 4. gripper_reward was extremely negative and dominated the entire return. We should discard or fix it.
    
    # Temperature parameters
    temp_reach = 10.0
    temp_press = 10.0

    # Component 1: Reaching reward (End-effector to button position)
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    # Use an exponential negative distance to give a smooth, well-scaled reward in (0, 1]
    r_reach = np.exp(-temp_reach * dist_eef_obj)

    # Component 2: Pressing reward (Button position moving down towards target_pos)
    # The button starts at some initial z and moves down. target_pos[2] is the pressed-down z.
    # Let's measure how close the button's z is to target_pos[2].
    # Or simply reward the vertical displacement of the button downwards.
    press_error = np.abs(obj_pos[2] - target_pos[2])
    r_press = np.exp(-temp_press * press_error)

    # Component 3: Alignment reward / bonus for being directly above/at the button and moving down
    # To encourage the end-effector to actively push down onto the button, 
    # we can reward when the end-effector is close to the button AND the button is lower than its initial or target z.
    # Let's combine reach and press smoothly, ensuring each component is bounded and well-scaled.
    
    # Re-weight components to be strictly bounded and sum to a total reward in [-1, 1]
    # Let's make r_reach and r_press scale between 0 and 0.5 each, so total reward is in [0, 1].
    
    reward_reach = 0.5 * r_reach
    reward_press = 0.5 * r_press

    total_reward = reward_reach + reward_press
    total_reward = np.clip(total_reward, -1, 1)

    return total_reward, {
        "reward_reach": reward_reach,
        "reward_press": reward_press,
    }
