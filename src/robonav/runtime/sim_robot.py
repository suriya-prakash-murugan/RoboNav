"""A simulated robot behind the same interface as a real one."""
from robonav.envs.navigation_env import DT
from robonav.robot_spec import MAX_ANGULAR_ACCEL, MAX_LINEAR_ACCEL
from robonav.runtime.robot import RobotInterface, SensorData
from robonav.kinematics import limit_change, step_pose
from robonav.sim.lidar import scan, sensor_pose
from robonav.sim.scenario import Scenario

TICKS_PER_SCAN = 2       # 10 Hz movement, 5 Hz LiDAR
COMMAND_TIMEOUT = 0.5    # seconds without a command before the robot stops itself


class SimRobot(RobotInterface):
    def __init__(self, scenario: Scenario):
        self.world = scenario.world
        self.pose = scenario.start
        self.v = 0.0
        self.omega = 0.0
        self.target = (0.0, 0.0)
        self.ticks = 0
        self.command_time = 0.0
        self._measure()

    def now(self) -> float:
        return self.ticks * DT

    def read(self) -> SensorData:
        return SensorData(self.scan, self.scan_time, self.pose, self.v, self.omega, self.now())

    def send(self, v: float, omega: float) -> None:
        self.target = (v, omega)
        self.command_time = self.now()

    def wait(self, seconds: float) -> None:
        for _ in range(round(seconds / DT)):
            self._tick()

    @property
    def clearance(self) -> float:
        """The simulator's perfect knowledge: for tests only, never for control."""
        return self.world.clearance(self.pose.x, self.pose.y)

    def _tick(self) -> None:
        if self.now() - self.command_time > COMMAND_TIMEOUT + 1e-9:
            self.target = (0.0, 0.0)  # watchdog: our software has gone silent
        self.v = limit_change(self.v, self.target[0], MAX_LINEAR_ACCEL * DT)
        self.omega = limit_change(self.omega, self.target[1], MAX_ANGULAR_ACCEL * DT)
        self.pose = step_pose(self.pose, self.v, self.omega, DT)
        self.ticks += 1
        if self.ticks % TICKS_PER_SCAN == 0:
            self._measure()

    def _measure(self) -> None:
        self.scan = scan(sensor_pose(self.pose), self.world)
        self.scan_time = self.now()