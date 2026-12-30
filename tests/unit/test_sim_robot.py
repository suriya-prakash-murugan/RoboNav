import pytest

from robonav.envs.navigation_env import STOP_ACTION, NavigationEnv
from robonav.evaluation.splits import load_split
from robonav.geometry import Pose, goal_in_robot_frame
from robonav.perception.observation import build_observation
from robonav.policies.reactive import ReactivePolicy
from robonav.robot_spec import DT, action_to_command
from robonav.runtime.robot import RobotInterface
from robonav.runtime.sim_robot import SimRobot
from robonav.sim.scenario import Scenario
from robonav.sim.world import World

EMPTY_ROOM = Scenario(World(), Pose(1, 2.5, 0), 4, 2.5)


def test_interface_cannot_be_used_directly():
    with pytest.raises(TypeError):
        RobotInterface()


def test_scan_gets_old_between_measurements():
    robot = SimRobot(EMPTY_ROOM)
    robot.wait(0.1)
    assert robot.now() - robot.read().scan_time == pytest.approx(0.1)
    robot.wait(0.1)
    assert robot.now() - robot.read().scan_time == pytest.approx(0.0)


def test_robot_stops_itself_when_commands_stop_arriving():
    robot = SimRobot(EMPTY_ROOM)
    robot.send(0.2, 0.0)
    robot.wait(0.5)
    assert robot.v == pytest.approx(0.2)
    robot.wait(1.0)
    assert robot.v == 0.0


def test_drives_exactly_like_the_training_env():
    scenario = load_split("validation")[0]
    policy = ReactivePolicy()
    env, robot = NavigationEnv(), SimRobot(scenario)
    env_obs, _ = env.reset(options={"scenario": scenario})
    prev_action = STOP_ACTION

    for _ in range(80):
        data = robot.read()
        goal = goal_in_robot_frame(data.pose, scenario.goal_x, scenario.goal_y)
        obs = build_observation(data.scan, goal, data.v, data.omega, prev_action)
        assert obs == pytest.approx(env_obs)

        prev_action = policy.predict(obs)
        robot.send(*action_to_command(prev_action))
        robot.wait(DT)
        env_obs, *_ = env.step(prev_action)

    assert (robot.pose.x, robot.pose.y) == pytest.approx((env.pose.x, env.pose.y))