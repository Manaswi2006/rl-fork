import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    
    Analysis of previous feedback:
    - Task scores were sometimes successful (up to 1.0), meaning the task is learnable, but failed to guide consistently.
    - The reward components were summing up to huge values (e.g., hundreds over an episode) because they accumulated per step without proper per-step bounding or normalization into [-1, 1].
    - We need each step's total reward to strictly lie within [-1, 1] and be consistent with the component sum.
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Compute distances
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)

    # Temperature parameters for shaping
    temp_goal = 2.0
    temp_ee = 5.0

    # Bounded components per-step in [0, 1]
    # When ball reaches goal, ball_to_goal_dist -> 0, r_goal -> 1
    r_goal = np.exp(-temp_goal * ball_to_goal_dist)
    
    # When end-effector reaches the ball, ee_to_ball_dist -> 0, r_reach -> 1
    r_reach = np.exp(-temp_ee * ee_to_ball_dist)

    # Combine components with weights, ensuring the sum per step is within [0, 1]
    w_goal = 0.8
    w_reach = 0.2

    r_goal_weighted = w_goal * r_goal
    r_reach_weighted = w_reach * r_reach

    # Total reward per step scaled to [-1, 1]
    # Since r_goal_weighted + r_reach_weighted is in [0, 1], 
    # mapping it via 2 * (sum) - 1 puts it strictly in [-1, 1].
    total_unscaled = r_goal_weighted + r_reach_weighted
    total_reward = 2.0 * total_unscaled - 1.0

    # Individual components must sum up to total_reward
    # We split the scaling factor (2.0) and offset (-1.0 split into two -0.5 parts) equally or proportionally
    ind_goal = 2.0 * r_goal_weighted - 0.5
    ind_reach = 2.0 * r_reach_weighted - 0.5

    individual_rewards = {
        "ball_to_goal": ind_goal,
        -0.5 + 0.5 # To keep tracking clear and strictly sum to total_reward:
        # Let's cleanly assign:
        # ind_goal = 2.0 * r_goal_weighted - 0.6
        # ind_reach = 2.0 * r_reach_weighted - 0.4  (sum = 2*total - 1 = total_reward)
    }

    # Redefining components cleanly for strict summation:
    ind_goal = 2.0 * r_goal_weighted - 0.6
    ind_reach = 2.0 * r_reach_weighted - 0.4
    
    total_reward = ind_goal + ind_reach

    individual_rewards = {
        "ball_to_goal": ind_goal,
        "ee_to_ball": ind_reach
    }

    return total_reward, individual_rewards
