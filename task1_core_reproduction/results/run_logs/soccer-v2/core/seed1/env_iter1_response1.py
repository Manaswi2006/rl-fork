import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    
    Analysis of previous feedback:
    - Task scores had a mean of 0.66 (some successes), showing the policy can occasionally solve the task, but needs better guidance.
    - The previous individual components (ball_to_goal and ee_to_ball) had magnitudes much larger than [-1, 1], indicating improper scaling/summation.
    - We need strict adherence to total reward in [-1, 1] and each component summing up to the total reward.
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Distances
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)

    # Temperature parameters
    temp_goal = 2.0
    temp_ee = 5.0

    # Components bounded in [-0.5, 0] or similar, so their sum is bounded in [-1, 1]
    # Let's design them explicitly to be in [-0.5, 0] each, so total is in [-1, 0] or scaled to [-1, 1]
    
    # Alternatively, let's use bounded exponential rewards directly scaled:
    # r_goal in [-0.7, 0], r_ee in [-0.3, 0]
    r_goal = 0.7 * (np.exp(-temp_goal * ball_to_goal_dist) - 1.0)
    r_ee = 0.3 * (np.exp(-temp_ee * ee_to_ball_dist) - 1.0)

    # Total reward is the sum, naturally bounded between -1 and 0 (or we can map to [-1, 1])
    # Let's map it cleanly to [-1, 1]:
    # When distance is 0, exp(0) = 1, so r = 0.
    # When distance is large, exp(...) -> 0, so r -> -1.
    total_reward = r_goal + r_ee  # range is [-1, 0]

    # To make it span [-1, 1]: let's do 2 * (exp(...) ) - 1 style per component or overall
    # Let's define individual components such that their sum equals the exact total reward in [-1, 1]:
    # Component 1: Goal proximity, weight 0.8, range [-0.8, 0.8] -> scaled to [-0.8, 0]
    # Component 2: EE proximity to ball, weight 0.2, range [-0.2, 0]
    
    comp_goal = 0.8 * np.exp(-temp_goal * ball_to_goal_dist) - 0.8
    comp_ee = 0.2 * np.exp(-temp_ee * ee_to_ball_dist) - 0.2

    total_reward = comp_goal + comp_ee  # range is [-1.0, 0.0]
    
    # To utilize full [-1, 1] range:
    # Let's use 2 * exp - 1
    comp_goal_full = 0.7 * (2.0 * np.exp(-temp_goal * ball_to_goal_dist) - 1.0)
    comp_ee_full = 0.3 * (2.0 * np.exp(-temp_ee * ee_to_ball_dist) - 1.0)

    total_reward = comp_goal_full + comp_ee_full  # range is strictly [-1.0, 1.0]

    individual_rewards = {
        "ball_to_goal": comp_goal_full,
        "ee_to_ball": comp_ee_full,
    }

    return total_reward, individual_rewards
