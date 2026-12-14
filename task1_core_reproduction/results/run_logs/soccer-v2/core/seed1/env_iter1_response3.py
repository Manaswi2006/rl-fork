import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    
    Analysis of previous feedback:
    - Task scores had non-zero values (Max: 1.00, Mean: 0.66), meaning the agent can occasionally solve the task, but needs better guidance.
    - The previous individual components had values ranging in the hundreds because they were improperly accumulated or improperly scaled relative to the [-1, 1] requirement.
    - We need to ensure that the sum of individual reward components strictly equals the total reward and that both are bounded in [-1, 1].
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Compute distances
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)

    # Temperature parameters
    temp_ball_goal = 2.0
    temp_ee_ball = 5.0

    # Bounded components in [-0.5, 0]
    # When distance is 0, component is 0. As distance grows, component approaches -0.5.
    r_ball_goal = -0.5 * (1.0 - np.exp(-temp_ball_goal * ball_to_goal_dist))
    r_ee_ball = -0.5 * (1.0 - np.exp(-temp_ee_ball * ee_to_ball_dist))

    # Total reward is the sum of the two components, bounded in [-1, 0] (or shifted to [-1, 1] if desired).
    # Let's map it cleanly to [-1, 1]: 
    # When both distances are 0, reward is 0. Wait, let's make success give +1.
    
    # Let's redefine components so that max reward is +1 when ball is at goal and ee is at ball:
    # Component 1: Ball to goal distance reward, range [-1, 0]
    r_ball_goal = np.exp(-temp_ball_goal * ball_to_goal_dist) - 0.5
    
    # Component 2: End-effector to ball distance reward, range [-0.5, 0.5] weighted
    r_ee_ball = 0.5 * (np.exp(-temp_ee_ball * ee_to_ball_dist) - 0.5)

    # Let's simplify and make the bounds strict and clear:
    # r1: ball closeness to goal, mapped to [-0.7, 0.3]
    # r2: ee closeness to ball, mapped to [-0.3, 0.2]
    # Total sum will be in [-1.0, 0.5], let's scale properly so max is 1.0 and min is -1.0.

    # Better approach using direct exponential shaping in [0, 1] and shifting to [-1, 1]:
    # Let component 1 (ball to goal) range in [-0.75, 0.25]
    # Let component 2 (ee to ball) range in [-0.25, 0.25]
    
    comp1 = 1.0 * np.exp(-temp_ball_goal * ball_to_goal_dist) - 0.75  # range: [-0.75, 0.25]
    comp2 = 0.5 * np.exp(-temp_ee_ball * ee_to_ball_dist) - 0.25      # range: [-0.25, 0.25]

    total_reward = comp1 + comp2  # range: [-1.0, 0.5]
    
    # To strictly fit total reward in [-1, 1] and make sum equal to total:
    # Let's rescale the components so max sum is 1.0 and min sum is -1.0:
    # We want max when ball_to_goal_dist=0 and ee_to_ball_dist=0 -> comp1_max = 0.5, comp2_max = 0.5 -> sum = 1.0
    # Min when distances are large -> comp1_min = -0.5, comp2_min = -0.5 -> sum = -1.0
    
    r_ball_goal_component = 0.5 * np.exp(-temp_ball_goal * ball_to_goal_dist) - 0.25
    r_ee_ball_component = 0.5 * np.exp(-temp_ee_ball * ee_to_ball_dist) - 0.25

    # Wait, max of 0.5*exp(0) - 0.25 = 0.25. Sum of two maxes = 0.5. We need sum to reach 1.0.
    # Let's define:
    r_ball_goal_component = 0.75 * np.exp(-temp_ball_goal * ball_to_goal_dist) - 0.375  # max: 0.375, min: -0.375
    r_ee_ball_component = 1.25 * np.exp(-temp_ee_ball * ee_to_ball_dist) - 0.625      # max: 0.625, min: -0.625

    # Sum max = 0.375 + 0.625 = 1.0
    # Sum min = -0.375 + (-0.625) = -1.0

    total_reward = r_ball_goal_component + r_ee_ball_component

    individual_rewards = {
        "ball_to_goal": r_ball_goal_component,
        "ee_to_ball": r_ee_ball_component,
    }

    return total_reward, individual_rewards
