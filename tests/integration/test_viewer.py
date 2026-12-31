from PIL import Image

from robonav.geometry import Pose
from robonav.policies.reactive import ReactivePolicy
from robonav.runtime.control_loop import ControlLoop
from robonav.runtime.recorder import Recorder, load_drive
from robonav.runtime.sim_robot import SimRobot
from robonav.safety.supervisor import SafetySupervisor
from robonav.sim.scenario import Scenario
from robonav.sim.world import World
from robonav.telemetry.viewer import DriveViewer


def test_a_recorded_drive_becomes_a_picture_and_an_animation(tmp_path):
    room = Scenario(World(), Pose(1, 2.5, 0), 2, 2.5)
    recorder = Recorder(tmp_path / "drive.jsonl")
    ControlLoop(SimRobot(room), ReactivePolicy(), SafetySupervisor(), recorder).drive_to(2, 2.5)
    recorder.close()

    viewer = DriveViewer(room, load_drive(tmp_path / "drive.jsonl"))
    viewer.save(tmp_path / "drive.png")
    viewer.save(tmp_path / "drive.gif")

    assert Image.open(tmp_path / "drive.png").width == 1200
    assert Image.open(tmp_path / "drive.gif").n_frames > 5