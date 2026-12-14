import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation components based on given structure
    # observation: [x_eef, y_eef, z_eef, gripper_open_norm, x_obj, y_obj, z_obj, qx_obj, qy_obj, qz_obj, qw_obj]
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1], 0 means closed, 1 means fully open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to first_obj_pos (peg)
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # Feedback analysis:
    # 1. Task scores are all 0.0, meaning the insertion condition is never triggered. We should provide a smooth, dense reward guiding the agent from reaching -> grasping -> inserting rather than a sparse binary success flag.
    # 2. Distances need milder shaping so gradients are smoother and don't saturate. 
    # 3. Scale total reward strictly to [-1, 1] and keep component magnitudes balanced and summing precisely to total reward.

    # Component 1: Distance from EEF to Peg Head (Encourage reaching & grasping)
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 2.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # in (0, 1]

    # Component 2: Distance from Peg Head to Hole/Target (Encourage insertion after grasping)
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 2.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # in (0, 1]

    # Component 3: Gripper action conditioning (encourage closing gripper when close to peg)
    # If eef is close to the peg, we want gripper to be closed (gripper_open close to 0)
    # When far, gripper state matters less, but let's encourage closing when close.
    close_to_peg = float(dist_eef_peg < 0.05)
    r_grasp = 1.0 - gripper_open if close_to_peg else 0.5

    # Combine components with balanced weights summing to 1.0
    w_eef = 0.3
    w_hole = 0.5
    w_grasp = 0.2

    # Raw combined reward in [0, 1]
    raw_reward = w_eef * r_eef_peg + w_hole * r_peg_hole + w_grasp * r_grasp

    # Map from [0, 1] to [-1, 1] to fully utilize range
    reward = 2.0 * raw_reward - 1.0
    reward = np.clip(reward, -1.0, 1.0)

    # Define individual components such that their sum equals the total reward
    components = {
        "reward_eef_to_peg": (2.0 * w_eef * r_eef_peg) - w_eef,
        "reward_peg_to_hole": (2.0 * w_hole * r_peg_hole) - w_hole,
        "reward_grasp": (2.0 * w_grasp * r_grasp) - w_grasp
    }

    return reward, components
