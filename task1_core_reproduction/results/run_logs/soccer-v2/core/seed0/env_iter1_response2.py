import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    
    Analysis of previous feedback:
    - Task scores were sometimes successful (up to 1.0), meaning the task is learnable, but averaged 0.70. 
      The shaping needs to be tighter and better bounded.
    - The previous individual components (`ball_to_goal` and `ee_to_ball`) were summing to large accumulated episode values (e.g., 200+) 
      because they were accumulated per timestep without proper bounding to the strict [-1, 1] total reward constraint.
    - We need the total reward to be strictly within [-1, 1] at *every single timestep*, and have individual components 
      that directly reflect instantaneous progress and also strictly sum to the total reward.
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Compute distances
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)

    # Temperature parameters for exponential shaping
    temp_ball_goal = 2.0
    temp_ee_ball = 5.0

    # Bounded instantaneous reward components in [-0.5, 0]
    # As the ball approaches the goal, r_ball_goal goes from -0.5 to 0.
    r_ball_goal = 0.5 * (np.exp(-temp_ball_goal * ball_to_goal_dist) - 1.0)
    
    # As the end-effector approaches the ball, r_ee_ball goes from -0.5 to 0.
    r_ee_ball = 0.5 * (np.exp(-temp_ee_ball * ee_to_ball_dist) - 1.0)

    # Total reward is the sum of components, strictly bounded in [-1, 0] (or shifted to [-1, 1]).
    # Let's map it so perfect alignment gives +1, far away gives -1.
    # r_ball_goal ranges [-0.5, 0] -> multiplying by 2 gives [-1, 0] when approaching goal.
    # Let's formulate directly to span [-1, 1]:
    
    # Component 1: Ball to Goal progress, mapped to [-0.8, 0.2]
    # When ball is at goal, reward component is 0.2. When far, it approaches -0.8.
    comp_ball_goal = np.exp(-temp_ball_goal * ball_to_goal_dist) - 0.8
    
    # Component 2: End-effector to Ball progress, mapped to [-0.2, 0.0]
    # Encourages the end-effector to stay close to the ball.
    comp_ee_ball = 0.2 * (np.exp(-temp_ee_ball * ee_to_ball_dist) - 1.0)

    # Total reward = comp_ball_goal + comp_ee_ball
    # Max possible value: 0.2 + 0.0 = 0.2 (plus bonuses if reached)
    # Min possible value: (approx 0 - 0.8) + (-0.2) = -1.0
    
    # Add a sparse success bonus if the ball is very close to the target
    success_bonus = 0.8 if ball_to_goal_dist < 0.05 else 0.0

    # Total reward calculation
    total_reward = comp_ball_goal + comp_ee_ball + success_bonus
    
    # Clip strictly to [-1, 1] to ensure compliance
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Distribute success bonus into components to preserve exact summation identity
    comp_ball_goal_final = comp_ball_goal + success_bonus
    comp_ee_ball_final = comp_ee_ball

    # Re-verify sum equals total reward
    # total_reward = comp_ball_goal_final + comp_ee_ball_final (since clipped if needed, but let's make sure components sum directly)
    sum_components = comp_ball_goal_final + comp_ee_ball_final
    if sum_components > 1.0 or sum_components < -1.0:
        # Scale components proportionally if out of bounds
        scale = 1.0 / max(1.0, abs(sum_components))
        comp_ball_goal_final *= scale
        comp_ee_ball_final *= scale
        total_reward = comp_ball_goal_final + comp_ee_ball_final
    else:
        total_reward = sum_components

    individual_rewards = {
        "ball_to_goal": comp_ball_goal_final,
        "ee_to_ball": comp_ee_ball_final,
    }

    return total_reward, individual_rewards
