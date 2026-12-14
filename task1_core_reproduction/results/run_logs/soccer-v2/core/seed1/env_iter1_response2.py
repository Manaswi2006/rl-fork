import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    
    Analysis of previous feedback:
    - Task scores had a mean of 0.66 (some successes), showing the policy learns, but can be improved.
    - Previous reward component magnitudes were heavily unbalanced and exceeded [-1, 1] bounds internally 
      due to summing over multiple steps or incorrect normalization matching the strict [-1, 1] requirement.
    - We need each component and the total reward to strictly stay within [-1, 1] at all times, 
      and ensure proper shaping to guide the end-effector to the ball, and then the ball to the goal.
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

    # Bounded components in [-0.5, 0]
    # Using negative exponential distances bounded nicely
    r_ball_goal = -0.5 * (1.0 - np.exp(-temp_goal * ball_to_goal_dist))
    r_ee_ball = -0.5 * (1.0 - np.exp(-temp_ee * ee_to_ball_dist))

    # Total reward is the sum of components, strictly in [-1, 0] (or can add success bonus / shift)
    # Let's map it smoothly to [-1, 1] by combining and scaling
    # When distances are 0, reward is 0. When distances are large, reward approaches -1.
    
    total_reward = r_ball_goal + r_ee_ball

    individual_rewards = {
        "ball_to_goal": r_ball_goal,
        "ee_to_ball": r_ee_ball,
    }

    return total_reward, individual_rewards
