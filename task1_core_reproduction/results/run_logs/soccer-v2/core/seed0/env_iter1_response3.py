import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    
    Analysis of previous feedback:
    - Task scores reached 1.0 at times, meaning the task is solvable, but intermittent success indicates 
      the agent lacks a stable shaping gradient to consistently guide the ball to the goal.
    - The previous individual components were summed over entire episodes (hence large values like 283),
      so making the components strictly bounded per-step to a clear range will improve gradient feedback.
    - We need a reward that combines guiding the end-effector to the ball, and then guiding the ball to the goal.
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Distances
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)

    # Temperature parameters for exponential shaping
    temp_ee = 2.0
    temp_goal = 2.0

    # Per-step bounded components in [0, 1]
    # When ee is close to ball, r_ee -> 1. When far, r_ee -> 0.
    r_ee = np.exp(-temp_ee * ee_to_ball_dist)
    
    # When ball is close to goal, r_goal -> 1. When far, r_goal -> 0.
    r_goal = np.exp(-temp_goal * ball_to_goal_dist)

    # To encourage sequential behavior: EE should approach the ball, and ball should approach the goal.
    # We weight r_goal higher, but r_ee is essential to establish initial contact.
    w_ee = 0.3
    w_goal = 0.7

    # Combined per-step reward in [0, 1]
    combined_per_step = w_ee * r_ee + w_goal * r_goal

    # Map from [0, 1] to [-1, 1] to satisfy the exact requirement: total reward in [-1, 1]
    total_reward = 2.0 * combined_per_step - 1.0

    # Individual components must sum up to total_reward.
    # Let's scale each component proportionally and map them to [-0.3, 0.3] and [-0.7, 0.7] respectively,
    # such that their sum equals total_reward.
    ind_ee = 2.0 * (w_ee * r_ee) - w_ee
    ind_goal = 2.0 * (w_goal * r_goal) - w_goal

    individual_rewards = {
        "ee_to_ball": ind_ee,
        "ball_to_goal": ind_goal,
    }

    return total_reward, individual_rewards
