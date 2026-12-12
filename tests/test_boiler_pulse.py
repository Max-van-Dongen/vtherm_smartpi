"""Coordinated pulses must preserve a room's SmartPI demand and learned model."""

import time
from unittest.mock import patch

import pytest

from custom_components.vtherm_smartpi.handler import SmartPIHandler
from custom_components.vtherm_smartpi.hvac_mode import VThermHvacMode_HEAT
from custom_components.vtherm_smartpi.smartpi.const import AB_MIN_SAMPLES_B
from custom_components.vtherm_smartpi.smartpi.guards import GuardAction
from custom_components.vtherm_smartpi.smartpi.valve_curve import ValveCurveParams
from fakes.fake_cycle_scheduler import FakeReceiptCycleScheduler

from .test_boiler_flow import algorithm, context


@pytest.fixture
def stable_room(hass):
    room = algorithm(hass)
    room.est.learn_ok_count_a = 2
    room.est.b_meas_hist.extend([room.est.b] * AB_MIN_SAMPLES_B)
    room._set_linear_output(0.1)
    return room


def pulse(opening, feedback, *, active=True, **overrides):
    return {
        **context(flow=35, reference=55, allowed=True),
        "pulse_opening": opening,
        "pulse_valve_feedback": feedback,
        "boiler_active": active,
        **overrides,
    }


def test_raw_demand_survives_charge_coast_and_release(stable_room):
    room = stable_room
    assert room.boiler_heat_request(0.9)["pulse_eligible"]
    baseline = room.est.save_state()
    for opening in (1, 0):
        room.set_boiler_context(pulse(opening, opening, active=bool(opening)), 20, VThermHvacMode_HEAT)
        assert room.on_percent == opening
        assert room.boiler_heat_request(0.9)["demand"] == pytest.approx(0.1)
        with patch.object(room.learn_win, "update") as observe:
            room.update_learning(5, 20, 7, 0.5, hvac_mode=VThermHvacMode_HEAT)
        observe.assert_not_called()
    room.set_boiler_context(context(flow=55, reference=55, allowed=True), 20, VThermHvacMode_HEAT)
    assert room.on_percent == pytest.approx(0.1)
    assert room.est.save_state() == baseline
    assert not room._flow_learning_blocked


@pytest.fixture
async def heating_valve(stable_room, fake_handler_runtime):
    """Start a confirmed full-open pulse just inside the lower band."""
    thermostat = fake_handler_runtime
    thermostat.prop_algorithm = stable_room
    thermostat.target_temperature = 20.5
    thermostat.current_temperature = 20.1
    thermostat.valve_open_percent = 100
    thermostat.boiler_flow_context = pulse(1, 1, flow_temperature=72.8, reference_temperature=75)
    scheduler = thermostat.cycle_scheduler = FakeReceiptCycleScheduler()
    scheduler.is_valve_mode = True
    handler = SmartPIHandler(thermostat)
    handler.on_scheduler_ready(scheduler)
    # A learned cooling rate enables near-band detection.
    stable_room.est.learn_ok_count_b = 20
    stable_room.est._b_hat_hist.extend([stable_room.est.b] * 10)
    stable_room.est.a = 0.1
    await handler.control_heating()
    assert stable_room.in_near_band
    assert stable_room.calculated_on_percent < 0.99
    assert scheduler.start_cycle.await_args.args[1] == 1.0
    return handler, thermostat


@pytest.mark.asyncio
async def test_cold_edge_keeps_confirmed_heating_valve_fully_open(heating_valve, stable_room):
    handler, thermostat = heating_valve
    thermostat.current_temperature = 20.0
    await handler.control_heating()
    assert not stable_room.guards.guard_kick_active
    assert stable_room.boiler_heat_request(0.9)["pulse_eligible"]
    assert stable_room.calculated_on_percent < 0.99
    assert thermostat.cycle_scheduler.start_cycle.await_args.args == (VThermHvacMode_HEAT, 1.0, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "changes"),
    [
        (100, {"pulse_valve_feedback": None}),
        (100, {"pulse_valve_feedback": 0.99}),
        (100, {"pulse_valve_feedback": True}),
        (100, {"pulse_opening": 0}),
        (100, {"boiler_active": False}),
        (100, {"pulse_helper_limit": 21.0}),
        (100, {"pulse_parked": True}),
        (100, {"pulse_overrun": True}),
        (100, {"observed_at": time.monotonic() - 240}),
        (99, {}),
    ],
)
async def test_cold_edge_still_kicks_without_confirmed_active_caller(heating_valve, stable_room, command, changes):
    handler, thermostat = heating_valve
    thermostat.valve_open_percent = command
    thermostat.boiler_flow_context.update(changes)
    thermostat.current_temperature = 20.0
    await handler.control_heating()
    assert stable_room.guards.guard_kick_active
    assert stable_room.pulse_opening is None


@pytest.mark.asyncio
async def test_guard_uses_feedback_after_cycle_cancellation(heating_valve, stable_room):
    handler, thermostat = heating_valve

    async def lose_confirmation():
        thermostat.cycle_scheduler.is_cycle_running = False
        thermostat.boiler_flow_context = pulse(1, None)

    thermostat.cycle_scheduler.cancel_cycle.side_effect = lose_confirmation
    thermostat.current_temperature = 20.0
    await handler.control_heating(force=True)
    assert stable_room.guards.guard_kick_active
    assert stable_room.pulse_opening is None


@pytest.mark.asyncio
async def test_target_jump_recovery_opens_valve_during_guard_kick(stable_room, fake_handler_runtime):
    thermostat = fake_handler_runtime
    thermostat.prop_algorithm = stable_room
    thermostat.current_temperature = thermostat.target_temperature = 20.5
    thermostat.cycle_scheduler = FakeReceiptCycleScheduler()
    thermostat.cycle_scheduler.is_valve_mode = True
    handler = SmartPIHandler(thermostat)
    handler.on_scheduler_ready(thermostat.cycle_scheduler)
    await handler.control_heating()

    # The previous tick was near the old target when the user raised it.
    stable_room.deadband_mgr.in_near_band = True
    thermostat.target_temperature = 30.0
    await handler.control_heating(force=True)
    request = stable_room.boiler_heat_request(0.9)
    assert stable_room.guards.guard_kick_active
    assert request["recovery_eligible"] is True
    assert request["pulse_eligible"] is False
    assert request["reference_required"] is False

    thermostat.boiler_flow_context = pulse(1, 0, active=False, pulse_recovery=True)
    await handler.control_heating()
    start = thermostat.cycle_scheduler.start_cycle.await_args
    assert start.args == (VThermHvacMode_HEAT, 1.0, True)
    assert "request_id" not in start.kwargs
    assert stable_room.pulse_opening == 1.0
    assert stable_room.linear_committed_on_percent == 0.0

    # An existing kick must still reset when confirmed recovery reaches the band.
    thermostat.valve_open_percent = 100
    thermostat.boiler_flow_context = pulse(1, 1, pulse_recovery=True)
    thermostat.current_temperature = thermostat.target_temperature
    await handler.control_heating()
    assert not stable_room.guards.guard_kick_active


@pytest.mark.parametrize(
    "next_directive",
    [
        {"opening": 0, "pulse_recovery": True},
        {"opening": 1},
        {"opening": 1, "pulse_recovery": False},
        {"opening": 1, "pulse_recovery": 1},
        {"opening": True, "pulse_recovery": True},
        None,
    ],
)
def test_only_explicit_full_recovery_overrides_guard_kick(stable_room, next_directive):
    room = stable_room
    room.guards._guard_kick_active = True
    room.set_boiler_context(pulse(1, 0, pulse_recovery=True), 20, VThermHvacMode_HEAT)
    assert room.pulse_opening == 1.0
    assert room.on_percent == 1.0
    assert room.boiler_heat_request(0.9)["demand"] == pytest.approx(0.1)

    message = pulse(feedback=0, **next_directive) if next_directive is not None else None
    room.set_boiler_context(message, 20, VThermHvacMode_HEAT)
    assert room.pulse_opening is None
    assert room.on_percent == room.calculated_on_percent
    assert 0 < room.on_percent < 1
    assert room.boiler_heat_request(0.9)["demand"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("feedback", "active", "expected"),
    [(1.0, True, 1.0), (0.5, True, 0.5), (0.0, True, 0), (None, True, 0), (1.0, False, 0)],
)
def test_twin_uses_reported_delivery_during_pulses(stable_room, feedback, active, expected):
    room = stable_room
    room.set_boiler_context(pulse(1, feedback, active=active), 20, VThermHvacMode_HEAT)
    # A scheduler receipt only means that it applied the command. Delivery must
    # wait for valve feedback, water temperature, and the boiler heat request.
    room._set_committed_actuator_output(1.0)
    with patch.object(room.twin, "update_with_eta", return_value={}) as update:
        room._update_twin_diagnostics(20, 7, 20.5, VThermHvacMode_HEAT)
    assert update.call_args.kwargs["on_percent"] == pytest.approx(expected * (15 / 35) ** 1.3)


def test_feedback_refresh_updates_committed_heat_without_a_new_receipt(stable_room):
    room = stable_room
    room.set_boiler_context(pulse(1, None), 20, VThermHvacMode_HEAT)
    room._set_committed_actuator_output(1.0)
    diag = room.get_published_diagnostics()["power"]["boiler_flow"]
    assert diag["pulse_opening_percent"] == 100
    assert diag["reference_demand_percent"] == 10
    assert diag["estimated_pulse_heat_percent"] is None
    assert room.linear_committed_on_percent == 0

    room.set_boiler_context(pulse(1, 0.5), 20, VThermHvacMode_HEAT)
    delivered = 0.5 * (15 / 35) ** 1.3
    assert room.committed_on_percent == 1.0
    assert room.linear_committed_on_percent == pytest.approx(delivered)
    assert room.u_prev == pytest.approx(delivered)
    diag = room.get_published_diagnostics()["power"]
    assert diag["boiler_flow"]["estimated_pulse_heat_percent"] == round(100 * delivered, 1)
    assert diag["linear_current_cycle_percent"] == round(100 * delivered, 1)

    room.set_boiler_context(pulse(1, 0.5, active=False), 20, VThermHvacMode_HEAT)
    assert room.linear_committed_on_percent == 0
    assert room.committed_on_percent == 1


@pytest.mark.parametrize("temperature", [20, 18])
def test_open_valve_with_cold_water_delivers_zero(stable_room, temperature):
    room = stable_room
    room.set_boiler_context(pulse(1, 1, flow_temperature=temperature), 20, VThermHvacMode_HEAT)
    room._set_committed_actuator_output(1)
    assert room.pulse_opening == 1
    assert room.pulse_estimated_delivery == 0
    assert room.linear_committed_on_percent == 0


@pytest.mark.parametrize("invalid", [{"pulse_opening": 2}, {"pulse_opening": True}, {"boiler_active": None}])
def test_malformed_directive_releases_valve(stable_room, invalid):
    room = stable_room
    message = pulse(1, 1)
    room.set_boiler_context(message, 20, VThermHvacMode_HEAT)
    assert room.pulse_opening == 1
    if invalid.get("boiler_active", True) is None:
        del message["boiler_active"]
    else:
        message.update(invalid)
    room.set_boiler_context(message, 20, VThermHvacMode_HEAT)
    assert room.pulse_opening is None
    assert room.on_percent < 1


@pytest.mark.parametrize(
    "fault",
    ["stale", "bootstrap", "safety", "calibration", "limited_valve", "guard_cut", "guard_kick", "valve_curve", "non_valve"],
)
def test_lost_eligibility_releases_full_valve_command(stable_room, fault):
    room = stable_room
    message = pulse(1, 1)
    room.set_boiler_context(message, 20, VThermHvacMode_HEAT)
    assert room.on_percent == 1
    if fault == "stale":
        message["observed_at"] = time.monotonic() - 240
    elif fault == "bootstrap":
        room.est.b_meas_hist.clear()
    elif fault == "safety":
        room.vt_safety_override = True
    elif fault == "calibration":
        room.force_calibration()
    elif fault == "guard_cut":
        room.guards._guard_cut_active = True
    elif fault == "guard_kick":
        room.guards._guard_kick_active = True
    elif fault == "valve_curve":
        room.configure_valve_linearization(True, ValveCurveParams(7, 80, 15, 70), valve_mode=True)
    elif fault == "non_valve":
        room.configure_valve_linearization(False, valve_mode=False)
    else:
        room._max_on_percent = 0.5
    room.set_boiler_context(message, 20, VThermHvacMode_HEAT)
    assert room.on_percent < 1
    if fault != "stale":
        assert not room.boiler_heat_request(0.9)["pulse_eligible"]

    message["pulse_recovery"] = True
    room.set_boiler_context(message, 20, VThermHvacMode_HEAT)
    assert room.pulse_opening == (1.0 if fault == "guard_kick" else None)
    if fault != "stale":
        assert room.boiler_heat_request(0.9)["recovery_eligible"] is (fault == "guard_kick")


@pytest.mark.parametrize("recovery", [False, True])
def test_guard_changes_between_equal_full_open_commands(stable_room, recovery):
    room = stable_room
    room.set_boiler_context(pulse(1, 1, pulse_recovery=not recovery), 20, VThermHvacMode_HEAT)
    room.set_boiler_context(pulse(1, 1, pulse_recovery=recovery), 20, VThermHvacMode_HEAT)
    room.guards._guard_kick_active = True
    assert room.pulse_opening == (1.0 if recovery else None)
    room.guards._guard_cut_active = True
    assert room.pulse_opening is None
    assert room.on_percent < 1


def test_deliberate_coast_holds_integral_across_ticks(stable_room):
    room = stable_room
    room.est.a, room.est.b = 0.015, 0.0002
    with patch("custom_components.vtherm_smartpi.algo.time.monotonic") as clock:
        clock.return_value = 1200
        room.calculate(20.5, 20.1, 7, hvac_mode=VThermHvacMode_HEAT)
        room.ctl.integral = 0.5
        room.set_boiler_context(pulse(0, 0, active=False), 20.1, VThermHvacMode_HEAT)
        for now in (1260, 1320):
            clock.return_value = now
            room.calculate(20.5, 20.1, 7, hvac_mode=VThermHvacMode_HEAT)
            assert room.on_percent == 0
            assert room.ctl.integral == pytest.approx(0.5)
            assert room.boiler_heat_request(0.9)["demand"] > 0


def test_bounded_assistance_preserves_native_demand_and_comfort_cut(stable_room):
    room = stable_room
    with patch("custom_components.vtherm_smartpi.algo.time.monotonic") as clock:
        clock.return_value = 1200
        room.guards._guard_cut_active = True
        room.ctl.integral = 75.0
        room.calculate(17, 17.4, 7, hvac_mode=VThermHvacMode_HEAT)
        request = room.boiler_heat_request(0.9)
        assert request["demand"] == 0 and not request["pulse_eligible"] and request["capacity_helper_eligible"]
        integral = room.ctl.integral
        model = room.est.save_state()
        directive = pulse(1, 1, pulse_helper_limit=18.0)
        room.set_boiler_context(directive, 17.4, VThermHvacMode_HEAT)
        clock.return_value += 60
        room.calculate(17, 17.6, 7, hvac_mode=VThermHvacMode_HEAT)
        assert room.on_percent == 1 and room.boiler_heat_request(0.9)["demand"] == 0
        assert room.ctl.integral == integral
        assert room.est.save_state() == model
        room.set_boiler_context(directive, 18.0, VThermHvacMode_HEAT)
        assert room.on_percent == 0
        room.set_boiler_context(directive, 17.6, VThermHvacMode_HEAT)
        clock.return_value = 1381
        assert room.pulse_opening is None


@pytest.mark.parametrize("limit", [True, float("inf"), float("nan"), "18", 17.0])
def test_invalid_or_reached_helper_ceiling_closes_valve(stable_room, limit):
    stable_room.set_boiler_context(pulse(1, 1, pulse_helper_limit=limit), 17.0, VThermHvacMode_HEAT)
    assert stable_room.on_percent == 0


def test_capacity_assistance_obeys_safety_and_valve_cap(stable_room):
    directive = pulse(1, 1, pulse_helper_limit=18.0)
    stable_room.set_boiler_context(directive, 17.4, VThermHvacMode_HEAT)
    assert stable_room.pulse_opening == 1
    stable_room.vt_safety_override = True
    assert stable_room.pulse_opening is None
    stable_room.vt_safety_override = False
    stable_room._max_on_percent = 0.6
    assert stable_room.pulse_opening is None


def test_new_temperature_stops_assistance_before_next_boiler_update(stable_room):
    stable_room.set_boiler_context(pulse(1, 1, pulse_helper_limit=18.0), 17.4, VThermHvacMode_HEAT)
    stable_room.calculate(17, 18.0, 7, hvac_mode=VThermHvacMode_HEAT)
    assert stable_room.on_percent == 0


def test_passive_pump_overrun_can_keep_a_comfort_cut_valve_open(stable_room):
    stable_room.guards._guard_cut_active = True
    with patch("custom_components.vtherm_smartpi.algo.time.monotonic") as clock:
        clock.return_value = 1200
        message = pulse(1, 1, active=False, pulse_overrun=True)
        stable_room.set_boiler_context(message, 19.5, VThermHvacMode_HEAT)
        assert stable_room.pulse_opening == 1
        assert stable_room.pulse_estimated_delivery == 0
        assert not stable_room.boiler_heat_request(0.9)["pulse_eligible"]
        clock.return_value += 181
        assert stable_room.pulse_opening is None
    stable_room.set_boiler_context(pulse(1, 1, pulse_overrun=True), 19.5, VThermHvacMode_HEAT)
    assert stable_room.pulse_opening is None


@pytest.mark.parametrize("role", [{"pulse_helper_limit": 18.0}, {"pulse_overrun": True, "active": False}])
def test_mixed_roles_cannot_bypass_kick_guard(stable_room, role):
    stable_room.guards._guard_kick_active = True
    stable_room.set_boiler_context(pulse(1, 1, pulse_recovery=True, **role), 17.4, VThermHvacMode_HEAT)
    assert stable_room.pulse_opening is None


@pytest.mark.asyncio
async def test_last_caller_keeps_valve_during_local_comfort_cut_and_parking(stable_room, fake_handler_runtime):
    thermostat = fake_handler_runtime
    thermostat.prop_algorithm = stable_room
    thermostat.current_temperature = thermostat.target_temperature = 20.0
    scheduler = thermostat.cycle_scheduler = FakeReceiptCycleScheduler()
    scheduler.is_valve_mode = True
    handler = SmartPIHandler(thermostat)
    handler.on_scheduler_ready(scheduler)

    with patch("custom_components.vtherm_smartpi.algo.time.monotonic") as clock:
        clock.return_value = 1200
        thermostat.boiler_flow_context = pulse(1, 1, pulse_last_open=True)
        await handler.control_heating()
        thermostat.current_temperature = 21.0
        # A local update arrives before the boiler has processed its OFF call.
        await handler.control_heating()
        assert stable_room.guards.guard_cut_active
        assert stable_room.boiler_heat_request(0.9)["demand"] == 0
        assert not stable_room.boiler_heat_request(0.9)["pulse_eligible"]
        for elapsed, in_overrun in ((1, True), (61, False), (7200, False)):
            clock.return_value = 1200 + elapsed
            thermostat.boiler_flow_context = pulse(1, None, active=False, pulse_parked=True, pulse_overrun=in_overrun)
            await handler.control_heating()
            assert stable_room.pulse_estimated_delivery == 0
        assert all(call.args[1] == 1 for call in scheduler.start_cycle.await_args_list)

        thermostat.boiler_flow_context = pulse(0, 1, active=False)
        await handler.control_heating()
        assert scheduler.start_cycle.await_args.args[1] == 0
        assert stable_room.pulse_opening == 0


@pytest.mark.parametrize("feedback", [None, 0, 0.99, True])
def test_last_open_flag_needs_full_valve_confirmation(stable_room, feedback):
    stable_room.guards._guard_cut_active = True
    stable_room.set_boiler_context(pulse(1, feedback, pulse_last_open=True), 20.5, VThermHvacMode_HEAT)
    assert stable_room.pulse_opening is None


@pytest.mark.parametrize("role", [{"pulse_last_open": True}, {"pulse_parked": True, "active": False}])
def test_last_valve_roles_expire_and_obey_safety(stable_room, role):
    stable_room.guards._guard_cut_active = True
    with patch("custom_components.vtherm_smartpi.algo.time.monotonic") as clock:
        clock.return_value = 1200
        stable_room.set_boiler_context(pulse(1, 1, **role), 20.5, VThermHvacMode_HEAT)
        assert stable_room.pulse_opening == 1
        stable_room.vt_safety_override = True
        assert stable_room.pulse_opening is None
        stable_room.vt_safety_override = False
        clock.return_value += 181
        assert stable_room.pulse_opening is None


@pytest.mark.parametrize("role", [{"pulse_last_open": True, "active": False}, {"pulse_parked": True}])
def test_last_valve_role_requires_its_matching_boiler_state(stable_room, role):
    stable_room.guards._guard_cut_active = True
    stable_room.set_boiler_context(pulse(1, 1, **role), 20.5, VThermHvacMode_HEAT)
    assert stable_room.pulse_opening is None


@pytest.mark.parametrize("step,below,first,reset", [(0.10, 0.44, 20.1, 20.3), (0.05, 0.425, 20.1, 20.2)])
def test_guard_rearm_and_release_after_recovery(stable_room, step, below, first, reset):
    """Quantized readings keep the same recovery request until the room warms up."""
    guards = stable_room.guards
    guards.sensor_step_c = step

    def read(temp):
        return guards.check_guard_kick(
            current_temp=temp,
            target_temp=20.5,
            near_band_below=below,
            in_near_band=True,
            on_percent=0.27,
            hvac_mode=VThermHvacMode_HEAT,
            is_calibration=False,
        )

    assert read(first - step) == GuardAction.KICK_TRIGGER
    for temp in (first, first - step, first, first - step):
        assert read(temp) == GuardAction.KICK_MAINTAIN
        assert stable_room.boiler_heat_request(0.9)["recovery_eligible"]
    assert guards.guard_kick_count == 1

    assert read(reset) == GuardAction.KICK_RESET
    assert stable_room.boiler_heat_request(0.9)["pulse_eligible"]
    assert read(first - step) == GuardAction.KICK_TRIGGER
    assert guards.guard_kick_count == 2
