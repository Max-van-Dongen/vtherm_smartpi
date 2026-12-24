"""Automatic calibrations share one slot and never hold a waiting valve."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from custom_components.vtherm_smartpi.smartpi.const import (
    AUTOCALIB_SNAPSHOT_PERIOD_H,
    SMARTPI_RECALC_INTERVAL_SEC,
    AutoCalibState,
    SmartPICalibrationPhase,
)
from fakes.fake_thermostat_runtime import FakeHass, FakeThermostatRuntime
from test_boiler_flow import context
from test_smartpi_handler_safety import _make_handler


def _room(hass, name):
    """Make a stable room whose model has stopped progressing."""
    room = FakeThermostatRuntime()
    room.name = room.unique_id = name
    room.entity_id = f"climate.{name}"
    room.current_temperature = room.target_temperature = 20.0
    room.hass = hass
    hass.data.setdefault("climate", SimpleNamespace(entities=[])).entities.append(room)
    handler, algo = _make_handler(room, valve_mode=True)
    handler.update_attributes = Mock()
    algo.calibration_mgr.last_calibration_time = time.time() - 7 * 86400
    ac = algo.autocalib
    ac._state = AutoCalibState.MONITORING
    ac._snapshot_ts = time.time() - (AUTOCALIB_SNAPSHOT_PERIOD_H + 1) * 3600
    ac._evaluate_stagnation = Mock(return_value=["a"])
    return room, handler, algo


def _assert_waiting(algo, reason):
    assert algo.autocalib.state == AutoCalibState.MONITORING
    assert algo.autocalib.retry_count == 0
    assert not algo.calibration_mgr.calibration_requested
    assert not algo.calibration_mgr.is_calibrating
    request = algo.boiler_heat_request(1)
    assert not request["reference_required"]
    assert request["pulse_eligible"] and request["capacity_helper_eligible"]
    assert algo.get_published_diagnostics()["calibration"]["wait_reason"] == reason


@pytest.mark.asyncio
async def test_two_rooms_due_together_then_recheck_after_night_cooldown():
    hass = FakeHass()
    living, first, a = _room(hass, "living")
    _, second, b = _room(hass, "bedroom")
    await asyncio.gather(first.control_heating(), second.control_heating())
    assert a.calibration_mgr.is_calibrating
    assert a.boiler_heat_request(1)["reference_required"]
    _assert_waiting(b, "other_room")
    assert b.autocalib.last_trigger_ts_iso is None
    assert hass.bus.async_fire.call_count == 1

    living.current_temperature = 19.0
    await first.control_heating()
    assert a.calibration_mgr.state == SmartPICalibrationPhase.HEAT_UP
    living.current_temperature = 21.0
    await first.control_heating()
    living.target_temperature = 17.0
    await first.control_heating()
    assert a.calibration_mgr.state == SmartPICalibrationPhase.COOL_DOWN_FINAL
    assert living.cycle_scheduler.start_cycle.await_args.args[1] == 0
    living.current_temperature = 20.0
    await first.control_heating()
    assert not a.calibration_mgr.is_calibrating

    await second.control_heating()
    _assert_waiting(b, "other_room")
    b.autocalib._last_hourly_check_ts -= SMARTPI_RECALC_INTERVAL_SEC
    await second.control_heating()
    assert b.calibration_mgr.is_calibrating
    assert b.autocalib.wait_reason is None


@pytest.mark.asyncio
async def test_setback_is_checked_on_the_first_learning_tick_and_after_the_reduction():
    room, handler, algo = _room(FakeHass(), "living")
    room.has_scheduled_setback = Mock(return_value=True)
    room.boiler_flow_context = context(allowed=False)
    await handler.control_heating()
    room.has_scheduled_setback.assert_not_called()
    assert not algo.calibration_mgr.calibration_requested

    room.boiler_flow_context = None
    await handler.control_heating()
    _assert_waiting(algo, "scheduled_setback")
    room.has_scheduled_setback.return_value = False
    room.target_temperature = 17.0
    algo.autocalib._last_hourly_check_ts -= SMARTPI_RECALC_INTERVAL_SEC
    await handler.control_heating()
    _assert_waiting(algo, "above_target")
    room.current_temperature = 17.1
    algo.autocalib._last_hourly_check_ts -= SMARTPI_RECALC_INTERVAL_SEC
    await handler.control_heating()
    assert algo.calibration_mgr.start_target_temp == 17.0


@pytest.mark.asyncio
async def test_manual_request_bypasses_schedule_and_blocks_auto_until_off():
    hass = FakeHass()
    office, first, a = _room(hass, "office")
    office.has_scheduled_setback = Mock(return_value=True)
    _, second, b = _room(hass, "bedroom")
    a.force_calibration()
    await second.control_heating()
    _assert_waiting(b, "other_room")
    await first.control_heating()
    assert a.calibration_mgr.is_calibrating
    office.turn_off()
    await first.on_state_changed(True)
    assert not a.calibration_mgr.is_calibrating
    b.autocalib._last_hourly_check_ts -= SMARTPI_RECALC_INTERVAL_SEC
    await second.control_heating()
    assert b.calibration_mgr.is_calibrating


@pytest.mark.asyncio
@pytest.mark.parametrize("manual", [False, True])
async def test_upgrade_rechecks_pending_automatic_requests_only(manual):
    room, handler, algo = _room(FakeHass(), "kitchen")
    room.has_scheduled_setback = Mock(return_value=True)
    if manual:
        algo.force_calibration()
    else:
        algo.autocalib._do_trigger(time.time(), algo, ["a"])
        algo.calibration_mgr.request_calibration(algo.phase)
    saved = algo.save_state()
    handler._store = Mock(async_load=AsyncMock(return_value=saved))
    await handler.async_added_to_hass()
    assert algo.calibration_mgr.calibration_requested is manual
    await handler.control_heating()
    if manual:
        assert algo.calibration_mgr.is_calibrating
    else:
        _assert_waiting(algo, "scheduled_setback")


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_restart_reconciles_simultaneous_and_legacy_calibrations(legacy):
    _, original, running = _room(FakeHass(), "original")
    await original.control_heating()
    saved = running.save_state()
    if legacy:
        saved["cal_state"].pop("calibration_target_temp")
        saved["cal_state"].pop("calibration_is_cool")
    hass = FakeHass()
    _, first, a = _room(hass, "living")
    _, second, b = _room(hass, "bedroom")
    for handler in (first, second):
        handler._store = Mock(async_load=AsyncMock(return_value=saved))
        await handler.async_added_to_hass()
    assert a.calibration_mgr.is_calibrating is (not legacy)
    assert (a.autocalib.state == AutoCalibState.TRIGGERED) is (not legacy)
    assert not b.calibration_mgr.is_calibrating
    assert b.autocalib.state != AutoCalibState.TRIGGERED
    assert b.autocalib.retry_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("recalculate_first", [False, True])
async def test_setback_ends_full_power_switch_cycle_immediately(recalculate_first):
    room = FakeThermostatRuntime()
    handler, algo = _make_handler(room, valve_mode=False)
    algo.force_calibration()
    await handler.control_heating()
    assert algo.calibration_mgr.state == SmartPICalibrationPhase.HEAT_UP
    assert algo.committed_on_percent == 1
    room.target_temperature = 17.0
    if recalculate_first:
        algo.calculate(17, 19, 10, 0, room.vtherm_hvac_mode)
    await handler.control_heating()
    assert not algo.calibration_mgr.is_calibrating
    assert room.cycle_scheduler.start_cycle.await_args.args[2] is True
    assert algo.committed_on_percent == 0


@pytest.mark.asyncio
async def test_deferred_room_can_deliver_a_helper_pulse_and_rechecks_afterward():
    room, handler, algo = _room(FakeHass(), "living")
    room.has_scheduled_setback = Mock(return_value=True)
    await handler.control_heating()
    _assert_waiting(algo, "scheduled_setback")
    room.has_scheduled_setback.return_value = False
    algo.autocalib._last_hourly_check_ts -= SMARTPI_RECALC_INTERVAL_SEC
    room.boiler_flow_context = {
        **context(flow=55, reference=55),
        "pulse_opening": 1,
        "pulse_helper_limit": 20.5,
        "pulse_valve_feedback": 1,
        "boiler_active": True,
    }
    await handler.control_heating()
    assert room.cycle_scheduler.start_cycle.await_args.args[1] == 1
    assert not algo.calibration_mgr.is_calibrating
    assert not algo.boiler_heat_request(1)["reference_required"]
    room.boiler_flow_context = None
    await handler.control_heating()
    assert algo.calibration_mgr.is_calibrating
