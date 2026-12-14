import numpy as np
import numpy as np


def policy(observation, target_pos):
    eef_pos = observation[:3]
    gripper_open = observation[3]
    peg_pos = observation[4:7]
    peg_head = peg_pos + np.array([-0.12, 0.0, 0.0])

    xy_dist = np.linalg.norm(eef_pos[:2] - peg_pos[:2])
    z_diff = eef_pos[2] - peg_pos[2]

    # Stateless latch: once closing has been initiated at the peg, maintain grasp permanently
    at_grasp_site = xy_dist < 0.025 and z_diff <= 0.035
    is_grasped = (gripper_open < 0.85) or at_grasp_site

    action = np.zeros(4)

    if not is_grasped:
        # Phase 1: Move above the peg and descend with gripper open
        if xy_dist > 0.025:
            target_eef = np.array(
                [peg_pos[0], peg_pos[1], max(eef_pos[2], peg_pos[2] + 0.08)]
            )
        else:
            target_eef = np.array([peg_pos[0], peg_pos[1], peg_pos[2]])

        error = target_eef - eef_pos
        action[:3] = np.clip(25.0 * error, -1.0, 1.0)
        action[3] = -1.0

    elif gripper_open > 0.65 and peg_pos[2] < 0.04:
        # Phase 2: Squeeze fingers firmly onto the peg before lifting
        target_eef = np.array([peg_pos[0], peg_pos[1], peg_pos[2]])
        error = target_eef - eef_pos
        action[:3] = np.clip(25.0 * error, -1.0, 1.0)
        action[3] = 1.0

    else:
        # Phase 3: Lift and insert into the hole
        action[3] = 1.0

        # Step 3a: Lift vertically to clear the table
        if peg_pos[2] < target_pos[2] - 0.02:
            desired_peg_head = np.array([peg_head[0], peg_head[1], target_pos[2]])
        else:
            # Step 3b: Align at standoff in front of the hole (+X), then push into the hole (-X)
            standoff_x = target_pos[0] + 0.06
            y_err = abs(peg_head[1] - target_pos[1])
            z_err = abs(peg_head[2] - target_pos[2])

            if peg_head[0] > target_pos[0] + 0.02 and (
                y_err > 0.008 or z_err > 0.008
            ):
                desired_peg_head = np.array(
                    [standoff_x, target_pos[1], target_pos[2]]
                )
            else:
                desired_peg_head = np.array(
                    [target_pos[0] - 0.06, target_pos[1], target_pos[2]]
                )

        error = desired_peg_head - peg_head
        action[:3] = np.clip(25.0 * error, -1.0, 1.0)

    return action
