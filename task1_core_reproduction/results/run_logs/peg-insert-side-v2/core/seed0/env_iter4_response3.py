import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function based on policy feedback analysis.
    
    Feedback Analysis:
    - Task scores remain 0.0, indicating the agent fails to learn the full end-to-end task (grasping + insertion).
    - Previous reward components were accumulated/summed over episode steps externally or improperly scaled, resulting in large values (e.g., 120-160 range per component/episode sum).
    - We must ensure the total reward per step is strictly bounded in [-1, 1] and provides a clear, progressive shaping signal.
    - We will structure the task hierarchically:
        1. Reach the peg head with the end-effector.
        2. Once close to the peg head, encourage closing the gripper and lifting/moving the peg toward the target hole.
        3. Once the peg is grasped and close to the hole, reward precise insertion.
    """
    
    # Unpack observation components
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # [0, 1], 0 is closed, 1 is open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg head position
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Reaching Component: Distance from EEF to Peg Head
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_reach = 5.0
    r_reach = np.exp(-temp_reach * dist_eef_peg)  # in (0, 1]
    
    # 2. Grasping Component: Encourages closing gripper when near the peg head, and lifting the peg object
    is_near_peg = float(dist_eef_peg < 0.04)
    # Reward closing the gripper (1 - gripper_open) when close to the peg
    # Also reward lifting the peg (higher z position compared to initial or target z)
    peg_lift = max(0.0, obj_pos[2] - 0.05)  # assuming initial z is around 0.05 or lower
    temp_lift = 10.0
    r_lift = 1.0 - np.exp(-temp_lift * peg_lift)
    
    # Combined grasp & lift reward active mostly when near or holding
    r_grasp = is_near_peg * (1.0 - gripper_open) + 0.5 * r_lift
    r_grasp = np.clip(r_grasp, 0.0, 1.0)
    
    # 3. Insertion Component: Distance from Peg Head to Target Hole
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_insertion = 3.0
    r_insertion = np.exp(-temp_insertion * dist_peg_hole)  # in (0, 1]
    
    # Hierarchical / Sequential weighting:
    # If far from peg, focus on reaching. If close to peg, focus on grasping & lifting and then inserting.
    # We can combine them smoothly:
    # Let's assign weights that sum to 1.0
    w_reach = 0.3
    w_grasp = 0.3
    w_insertion = 0.4
    
    # Total combined unscaled reward in [0, 1]
    # To encourage progression, reward insertion more when peg is successfully lifted/grasped
    grasp_success = 1.0 - gripper_open * is_near_peg
    total_unscaled = w_reach * r_reach + w_grasp * r_grasp + w_insertion * r_insertion * (0.2 + 0.8 * r_lift)
    
    # Map total reward strictly to [-1, 1]
    total_reward = 2.0 * total_unscaled - 1.0
    total_reward = float(np.clip(total_reward, -1.0, 1.0))
    
    # Consistent individual reward components summing to total_reward
    comp_reach = 2.0 * (w_reach * r_reach) - w_reach
    comp_grasp = 2.0 * (w_grasp * r_grasp) - w_grasp
    comp_insertion = 2.0 * (w_insertion * r_insertion * (0.2 + 0.8 * r_lift)) - w_insertion
    
    components = {
        "reward_reach": comp_reach,
        "reward_grasp_lift": comp_grasp,
        "reward_insertion": comp_insertion
    }
    
    return total_reward, components
