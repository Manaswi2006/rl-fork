import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1], 0 means closed, 1 means fully open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Reaching the peg (End-effector to Peg Distance)
    # Using a smooth exponential potential with a well-scaled temperature
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 5.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # ranges in (0, 1]
    
    # 2. Grasping the peg (Combining approach and gripper closure when close to peg)
    # When close to the peg, we want the gripper to close.
    # If far, gripper state shouldn't dominate. Let's make it conditional or a simple product.
    # r_grasp is higher when eef is close to the peg AND gripper is closed (gripper_open close to 0)
    r_close_grip = (1.0 - gripper_open) * r_eef_peg  # ranges in [0, 1]
    
    # 3. Inserting the peg into the hole (Peg-head to Target/Hole Distance)
    dist_peg_to_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_peg = 3.0
    r_peg_to_hole = np.exp(-temp_peg * dist_peg_to_hole)  # ranges in (0, 1]
    
    # Define weights summing to 1.0 to keep total reward natively within [0, 1], then map to [-1, 1]
    w_eef_peg = 0.3
    w_grasp = 0.2
    w_peg_to_hole = 0.5
    
    # Combined positive reward in [0, 1]
    raw_reward = (
        w_eef_peg * r_eef_peg +
        w_grasp * r_close_grip +
        w_peg_to_hole * r_peg_to_hole
    )
    
    # Scale and shift to strict [-1, 1] range: 2 * raw_reward - 1
    reward = 2.0 * raw_reward - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Individual components mapped consistently to match the sum to `reward`
    components = {
        "reward_eef_to_peg": w_eef_peg * (2.0 * r_eef_peg - 1.0),
        "reward_grasp": w_grasp * (2.0 * r_close_grip - 1.0),
        "reward_peg_to_hole": w_peg_to_hole * (2.0 * r_peg_to_hole - 1.0)
    }
    
    return reward, components
