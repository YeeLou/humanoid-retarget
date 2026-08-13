import numpy as np
import pytest
from pydantic import ValidationError
from scipy.spatial.transform import Rotation
from types import SimpleNamespace

from humanoid_retargeting.retargeter import Retargeter
from humanoid_retargeting.utils.retarget_config import RetargetConfig, TrackerConfig


def test_transform_human_target_matches_gmr_offset_order():
    human_position = np.array([0.2, -0.4, 1.1])
    human_rotation = Rotation.from_euler("xyz", [20.0, -15.0, 35.0], degrees=True)
    position_offset = np.array([0.1, 0.0, -0.2])
    rotation_offset_wxyz = np.array([-0.5, 0.5, 0.5, 0.5])

    target_position, target_rotation = Retargeter.transform_human_target(
        human_position,
        human_rotation.as_matrix(),
        position_offset,
        rotation_offset_wxyz,
    )

    offset_rotation = Rotation.from_quat(rotation_offset_wxyz[[1, 2, 3, 0]])
    expected_rotation = human_rotation * offset_rotation
    expected_position = human_position + expected_rotation.apply(position_offset)

    np.testing.assert_allclose(target_rotation, expected_rotation.as_matrix(), atol=1e-7)
    np.testing.assert_allclose(target_position, expected_position, atol=1e-7)


def test_transform_human_target_normalizes_config_quaternion():
    target_position, target_rotation = Retargeter.transform_human_target(
        np.zeros(3),
        np.eye(3),
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 2.0],
    )

    np.testing.assert_allclose(target_position, np.zeros(3), atol=1e-7)
    np.testing.assert_allclose(
        target_rotation,
        Rotation.from_euler("z", 180.0, degrees=True).as_matrix(),
        atol=1e-7,
    )


def test_legacy_tracker_config_keeps_automatic_site_mode():
    retargeter = object.__new__(Retargeter)
    retargeter.retarget_config = RetargetConfig(
        tracker_dict={
            "hands": TrackerConfig(
                human=["LeftWrist"],
                robot=["left_wrist_yaw_link"],
                position_cost=10.0,
                orientation_cost=5.0,
            )
        }
    )

    spec = next(retargeter.iter_target_specs())
    assert spec[-1] is False


def test_explicit_pose_offset_enables_robot_body_mode():
    retargeter = object.__new__(Retargeter)
    retargeter.retarget_config = RetargetConfig(
        tracker_dict={
            "hands": TrackerConfig(
                human=["LeftWrist"],
                robot=["left_wrist_yaw_link"],
                position_cost=10.0,
                orientation_cost=5.0,
                position_offset=[[0.0, 0.0, 0.0]],
                rotation_offset=[[1.0, 0.0, 0.0, 0.0]],
            )
        }
    )

    spec = next(retargeter.iter_target_specs())
    assert spec[-1] is True


def test_human_scale_table_uses_root_relative_gmr_scaling():
    positions = {
        "Hips": SimpleNamespace(xpos=np.array([1.0, 2.0, 3.0])),
        "LeftWrist": SimpleNamespace(xpos=np.array([2.0, 4.0, 5.0])),
    }
    retargeter = object.__new__(Retargeter)
    retargeter.retarget_config = RetargetConfig(
        human_root_name="Hips",
        human_scale_table={"Hips": 0.9, "LeftWrist": [0.5, 0.75, 1.0]},
    )
    retargeter.player = SimpleNamespace(
        data=SimpleNamespace(body=lambda name: positions[name])
    )

    scaled = retargeter.scale_human_target_position("LeftWrist", positions["LeftWrist"].xpos)
    expected = np.array([0.9, 1.8, 2.7]) + np.array([1.0, 2.0, 2.0]) * np.array([0.5, 0.75, 1.0])
    np.testing.assert_allclose(scaled, expected, atol=1e-7)


def test_human_scale_table_requires_root_entry():
    with pytest.raises(ValidationError, match="must contain human_root_name"):
        RetargetConfig(
            human_root_name="Hips",
            human_scale_table={"LeftWrist": 0.75},
        )
