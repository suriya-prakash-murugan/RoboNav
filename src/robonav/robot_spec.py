"""Robot limits shared by the simulator and the real robot."""
DT = 0.1             # seconds per control step (10 Hz)
ROBOT_RADIUS = 0.13  # metres

MAX_LINEAR = 0.22   # m/s
MAX_ANGULAR = 1.5   # rad/s
RANGE_MAX = 3.5     # LiDAR range, metres
LIDAR_OFFSET_X = -0.032  # metres; the sensor sits behind the robot's centre
MAX_LINEAR_ACCEL = 0.5   # m/s^2
MAX_ANGULAR_ACCEL = 3.0  # rad/s^2


def action_to_command(action) -> tuple[float, float]:
    """Policy action in [-1, 1] -> (v in m/s, omega in rad/s)."""
    v = MAX_LINEAR * (float(action[0]) + 1) / 2
    omega = MAX_ANGULAR * float(action[1])
    return v, omega