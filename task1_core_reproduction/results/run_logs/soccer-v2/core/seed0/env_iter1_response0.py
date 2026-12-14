import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    
    Analysis of previous feedback:
    1. The previous reward components (`ball_to_goal` and `ee_to_ball`) had values in the hundreds, 
       whereas the total reward output was strictly clipped or mis-scaled relative to the individual parts.
    2. The task scores show some success (1.0 achieved), meaning the agent can solve the task, but 
       the dense reward shaping needs to be properly bounded to the [-1, 1] range per step so that 
       the total reward strictly satisfies the required range and consistency checks.
    3. We will simplify and combine the distances into a bounded [-1, 1] reward per step, ensuring 
       individual components sum directly to the final total reward.
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Distances
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)

    # Temperature parameters for exponential shaping
    temp_ball = 2.0
    temp_ee = 5.0

    # Bounded components in [0, 1] using exponential negative distance
    r_ball_goal_comp = np.exp(-temp_ball * ball_to_goal_dist)
    r_ee_ball_comp = np.exp(-temp_ee * ee_to_ball_dist)

    # Combine into a single normalized reward in [-1, 1]
    # When ball is at goal and ee is at ball, reward approaches 1.0.
    # When far away, reward approaches -1.0.
    raw_combined = 0.7 * r_ball_goal_comp + 0.3 * r_ee_ball_comp  # Range [0, 1]
    total_reward = 2.0 * raw_combined - 1.0  # Range [-1, 1]

    # Decompose strictly such that sum(individual_rewards) == total_reward
    # We split the raw_combined scaling: 
    # total_reward = (1.4 * r_ball_goal_comp - 0.7) + (0.6 * r_ee_ball_comp - 0.3)
    # Check sum: 1.4 + 0.6 = 2.0, -0.7 - 0.3 = -1.0. Perfect.
    
    r_ball_part = 1.4 * r_ball_comp_val if 'r_ball_comp_val' in locals() else 1.4 * r_ball_goal_comp - 0.7
    r_ee_part = 0.6 * r_ee_ball_comp - 0.3

    # Let's write them cleanly:
    r_ball_goal_component = 1.4 * r_ball_goal_comp - 0.7
    r_ee_ball_component = 0.6 * r_ee_ball_comp - 0.3

    individual_rewards = {
        "ball_to_goal": r_ball_goal_component,
        "ee_to_ball": r_ee_ball_component,
    }

    return total_reward, individual_rewards
