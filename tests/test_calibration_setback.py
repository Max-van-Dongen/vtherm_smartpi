"""Calibration must respect new comfort settings without chasing a night setback."""

import time
from unittest.mock import MagicMock, patch

import pytest

from custom_components.vtherm_smartpi.hvac_mode import VThermHvacMode_COOL, VThermHvacMode_HEAT
from custom_components.vtherm_smartpi.smartpi.calibration import CalibrationManager
from custom_components.vtherm_smartpi.smartpi.const import (
    HYST_LOWER_C,
    HYST_UPPER_C,
    SmartPICalibrationPhase as Phase,
    SmartPICalibrationResult as Result,
)
from test_smartpi_calibration import create_smartpi


def _tick(manager, room, target=20.5, mode=VThermHvacMode_HEAT, outdoor=10.0):
    return manager.calculate(target, room, mode, MagicMock(), 1.0, ext_temp=outdoor)


def test_setback_during_passive_cooldown_uses_original_threshold_after_restart():
    mgr = CalibrationManager("Living room")
    mgr.start_calibration(time.monotonic())
    assert _tick(mgr, 20.0).phase == Phase.HEAT_UP
    assert _tick(mgr, 21.1).phase == Phase.COOL_DOWN_FINAL
    # 18°C outside can reach the original 20.5°C but not 17°C.
    result = _tick(mgr, 22.0, target=17.0, outdoor=18.0)
    assert result.phase == Phase.COOL_DOWN_FINAL
    assert result.on_percent == 0.0

    restored = CalibrationManager("Living room")
    restored.load_state(mgr.save_state())
    assert restored.start_target_temp == 20.5
    assert _tick(restored, 20.6, target=17.0, outdoor=18.0).phase == Phase.COOL_DOWN_FINAL
    result = _tick(restored, 20.5, target=17.0, outdoor=18.0)
    assert result.phase == Phase.IDLE
    assert result.on_percent == 0.0
    assert restored.take_completed_result() == Result.SUCCESS
    assert restored.take_completed_result() is None
    assert restored.start_target_temp is None


@pytest.mark.parametrize(
    "readings, target, mode, next_mode",
    [
        ([20.5], 17.0, VThermHvacMode_HEAT, VThermHvacMode_HEAT),
        ([20.0], 17.0, VThermHvacMode_HEAT, VThermHvacMode_HEAT),
        ([20.0, 21.1], 22.0, VThermHvacMode_HEAT, VThermHvacMode_HEAT),
        ([20.0, 21.1], 20.5, VThermHvacMode_HEAT, VThermHvacMode_COOL),
        ([20.0, 21.1], 22.0, VThermHvacMode_COOL, VThermHvacMode_COOL),
    ],
)
def test_incompatible_target_or_mode_change_releases_control(readings, target, mode, next_mode):
    mgr = CalibrationManager("Bedroom")
    mgr.start_calibration(time.monotonic())
    for temp in readings:
        _tick(mgr, temp, mode=mode, outdoor=None)
    assert mgr.is_calibrating
    result = _tick(mgr, 21.0, target=target, mode=next_mode, outdoor=None)
    assert result.phase == Phase.IDLE
    assert result.on_percent == 0.0
    assert mgr.take_completed_result() == Result.CANCELLED
    assert mgr.last_calibration_time is None
    assert mgr.calibration_start_time is None
    assert mgr.start_target_temp is None


@pytest.mark.parametrize("phase", [Phase.COOL_DOWN, Phase.HEAT_UP, Phase.COOL_DOWN_FINAL])
def test_pre_upgrade_run_without_saved_target_is_cancelled_once(phase):
    mgr = CalibrationManager("Bedroom")
    mgr.load_state({
        "calibration_state": phase.value,
        "calibration_start_time": time.time() - 300,
        "last_calibration_time": 123.0,
    })
    assert mgr.state == Phase.IDLE
    assert mgr.last_calibration_time == 123.0
    assert mgr.take_completed_result() == Result.CANCELLED
    assert mgr.take_completed_result() is None


def test_published_progress_follows_each_phase_and_clears_after_completion():
    algo = create_smartpi()
    algo.force_calibration()

    def control(room, target=20.5):
        algo.calculate(target, room, ext_current_temp=12.1, slope=0, hvac_mode=VThermHvacMode_HEAT)
        return algo.get_published_diagnostics()["calibration"]

    initial = control(20.5)
    assert initial["target_temp"] == 20.5 - HYST_LOWER_C
    assert initial["remaining_delta_c"] == HYST_LOWER_C
    assert algo.get_published_diagnostics()["autocalib"]["triggered_params"] == ["manual_request"]
    warmup = control(20.0)
    assert warmup["target_temp"] == 20.5 + HYST_UPPER_C
    assert warmup["remaining_delta_c"] == 0.5 + HYST_UPPER_C
    control(21.1)
    final = control(22.0, target=17.0)
    assert final["target_temp"] == final["start_target_temp"] == 20.5
    assert final["remaining_delta_c"] == 1.5
    assert algo.on_percent == 0.0
    started = algo.calibration_mgr.calibration_start_time
    with patch("time.monotonic", return_value=started + 615):
        assert algo.get_published_diagnostics()["calibration"]["elapsed_minutes"] == 10
    done = control(20.5, target=17.0)
    assert done["state"] == Phase.IDLE
    assert done["target_temp"] is done["remaining_delta_c"] is done["elapsed_minutes"] is None
