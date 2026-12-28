"""Regression tests for the v2.3.0 security, reliability and analytics audit fixes."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest
import voluptuous as vol
import yaml
from homeassistant.components.sensor import SensorStateClass
from homeassistant.core import HomeAssistant, State
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.energy_hub import settings_yaml
from custom_components.energy_hub.analytics.clearsky import default_azimuth, solar_position
from custom_components.energy_hub.analytics.shading import MIN_CLEAR_DAYS, recurring_shading
from custom_components.energy_hub.analytics.surplus import READINGS, Device, Sharing
from custom_components.energy_hub.analytics.usages import DrawDetector
from custom_components.energy_hub.config import POSITIVE, YAML_SCHEMA, UnitConfig, parse
from custom_components.energy_hub.const import DOMAIN
from custom_components.energy_hub.coordinator import EnergyHubCoordinator, _number
from custom_components.energy_hub.engine import build_snapshot
from custom_components.energy_hub.history import History, Reading
from custom_components.energy_hub.sensor import SENSORS, HubSensor
from custom_components.energy_hub.sources import BatterySource, Installation, load_profiles
from custom_components.energy_hub.weather_ahead import wind_and_sun

PARIS = ZoneInfo("Europe/Paris")


def test_number_rejects_nan_and_inf():
    assert _number(State("sensor.x", "nan")) is None
    assert _number(State("sensor.x", "inf")) is None
    assert _number(State("sensor.x", "-inf")) is None
    assert _number(State("sensor.x", "12.5")) == 12.5


def test_config_rejects_inf_and_invalid_notify():
    with pytest.raises(vol.Invalid):
        POSITIVE("inf")
    with pytest.raises(vol.Invalid):
        YAML_SCHEMA({"notify": "script.arbitrary"})
    assert YAML_SCHEMA({"notify": "notify.notify_hub"})["notify"] == "notify.notify_hub"


def test_settings_yaml_escapes_special_chars_and_filters_roles():
    cfg = parse(
        {"strings": [{"name": 'West"\nInjected: true', "power": "sensor.pv_w"}]},
        {},
    )
    inst = Installation(
        roles={"pv_power": "sensor.pv_w", "inverter_max_power": "sensor.rated"},
        batteries=[BatterySource(key="b1", name='Bat "Main"\nfoo: bar', platform="demo", soc="sensor.soc")],
    )
    rendered = settings_yaml(cfg, inst)
    loaded = yaml.safe_load(rendered)["energy_hub"]
    assert loaded["strings"][0]["name"] == 'West"\nInjected: true'
    assert loaded["batteries"]["b1"]["name"] == 'Bat "Main"\nfoo: bar'
    assert "inverter_max_power" not in loaded["entities"]


def test_clearsky_azimuth_wraps_solar_time_and_southern_hemisphere():
    # Los Angeles afternoon: 2026-06-21 17:00 PDT == 2026-06-22 00:00 UTC -> must be west (> 240 deg)
    _z, az_la = solar_position(datetime(2026, 6, 22, 0, 0, tzinfo=UTC), 34.05, -118.24)
    assert az_la > 240
    # Sydney morning: 2026-12-21 09:00 AEST == 2026-12-20 22:00 UTC -> must be east (< 120 deg)
    _z, az_syd = solar_position(datetime(2026, 12, 20, 22, 0, tzinfo=UTC), -33.86, 151.21)
    assert az_syd < 120
    assert default_azimuth(-33.86) == 0.0
    assert default_azimuth(48.11) == 180.0


def test_surplus_never_starts_while_meter_is_offline():
    sharing = Sharing([Device("switch.heater", "Heater", 1.8)])
    on = {"switch.heater": False}
    # Feed READINGS - 1 surplus samples, then go offline.
    for i in range(READINGS - 1):
        assert sharing.decide(i * 30, -3.0, on) is None
    assert sharing.decide(READINGS * 30, None, on) is None
    # Now fill READINGS while held, then go offline: stale _seen must never trigger turn_on.
    sharing.held["switch.heater"] = 1000.0
    for i in range(READINGS):
        assert sharing.decide(200 + i * 30, -3.0, on) is None
    assert sharing.decide(1200, None, on) is None


def test_history_midnight_rollover_writes_slot_47_to_yesterday():
    history = History()
    before = datetime(2026, 12, 27, 23, 59, 45, tzinfo=PARIS)
    after = datetime(2026, 12, 28, 0, 0, 15, tzinfo=PARIS)
    history.add(Reading(t=before.timestamp(), grid_kw=2.0), before)
    history.add(Reading(t=after.timestamp(), grid_kw=2.0), after)
    assert history.days["2026-12-27"]["imp48"][47] > 0
    assert "imp48" not in history.days["2026-12-28"] or history.days["2026-12-28"]["imp48"][47] == 0.0


def test_shading_real_depth_and_clear_day_learning_count():
    # 12 clear days with a 70% dip between 15:30 and 16:15 -> depth must be ~0.70, not capped at 0.20.
    days = []
    for _ in range(12):
        day = {}
        for m in range(8 * 60, 18 * 60, 15):
            day[m] = (0.15, 0.5) if 930 <= m < 975 else (0.5, 0.5)
        days.append(day)
    windows = recurring_shading(days)
    assert windows is not None and len(windows) == 1
    assert windows[0].depth == pytest.approx(0.70, abs=0.02)

    # 19 bin days with only 3 clear days -> learning.days must be 3, not 19.
    history = History()
    base_day = datetime(2026, 12, 1, 12, tzinfo=PARIS)
    for i in range(19):
        key = (base_day + timedelta(days=i)).date().isoformat()
        ratio = 0.95 if i < 3 else 0.1
        history.bins[key] = {"720": [ratio, 1.0]}
    now = base_day + timedelta(days=19)
    snap = build_snapshot(history, Installation(), parse({"planes": [{"kwp": 3.0}]}), Reading(t=now.timestamp()), now)
    assert snap["trends"]["shading"] == {"learning": True, "days": 3, "needed": MIN_CLEAR_DAYS}


def test_draw_detector_keeps_large_draw_after_idle_ticks():
    det = DrawDetector()
    det.feed(0, 100.0)
    # 15 minutes of zero flow polled every 30s
    for t in range(30, 930, 30):
        assert det.feed(t, 100.0) is None
    # Sudden 25 L step (bath/garden tap) must open a draw instead of being dropped.
    det.feed(960, 125.0)
    assert det.flowing(960) is not None


def test_weather_wind_unknown_unit_does_not_crash():
    state = State("weather.home", "sunny", {"wind_speed": 10, "wind_speed_unit": "bogus_unit"})
    wind, sun = wind_and_sun(state)
    assert wind is None
    assert sun is not None


def test_sensor_state_classes_and_last_reset():
    by_key = {d.key: d for d in SENSORS}
    for key in ("month_forecast", "water_month_forecast", "gas_month_forecast", "total_month_forecast"):
        assert by_key[key].state_class is None
    for key in ("pv_energy_today", "clipping_today", "water_today", "gas_today"):
        assert by_key[key].state_class is SensorStateClass.TOTAL_INCREASING

    # Minimal coordinator stub for last_reset property check.
    class _Stub:
        def __init__(self) -> None:
            self.cfg = parse({})
            self.demo = False
            self.data = {"generated": "2026-12-28T10:15:00+01:00", "billing": {"first": "2026-12-15"}}

    sensor_day = HubSensor(_Stub(), by_key["cost_today"])  # type: ignore[arg-type]
    sensor_month = HubSensor(_Stub(), by_key["month_cost"])  # type: ignore[arg-type]
    assert sensor_day.last_reset == datetime(2026, 12, 28, 0, 0, tzinfo=PARIS) or sensor_day.last_reset.day == 28
    assert sensor_month.last_reset.day == 15


async def test_coordinator_clamps_pv_converts_cells_and_handles_notify_errors(hass: HomeAssistant) -> None:
    hass.states.async_set("sensor.pv", "-0.02", {"unit_of_measurement": "kW"})
    hass.states.async_set("sensor.grid", "0.5", {"unit_of_measurement": "kW"})
    hass.states.async_set("sensor.bms_cells", "ok", {"voltages": [3320, 3325, True, "bad", float("nan")]})
    entry = MockConfigEntry(domain=DOMAIN, unique_id=DOMAIN, options={"demo": False, "show_panel": False})
    entry.add_to_hass(hass)
    cfg = parse({"entities": {"pv_power": "sensor.pv", "grid_power": "sensor.grid"}}, {})
    coord = EnergyHubCoordinator(hass, entry, cfg)
    coord.installation = Installation(
        roles={"pv_power": "sensor.pv", "grid_power": "sensor.grid"},
        batteries=[
            BatterySource(
                key="b1",
                name="BMS",
                platform="demo",
                cells=["sensor.bms_cells"],
                cells_attribute="voltages",
            )
        ],
    )
    reading, _ages = coord._read(datetime(2026, 12, 28, 1, 0, tzinfo=PARIS))
    assert reading.pv_kw == 0.0
    assert reading.batteries[0].cells == [3.32, 3.325]

    # _async_notify omits title when NotifyEntityFeature.TITLE is absent and swallows HomeAssistantError.
    seen = []

    async def fake_notify(call):
        seen.append(dict(call.data))

    hass.states.async_set("notify.no_title", "unknown", {"supported_features": 0})
    hass.services.async_register("notify", "send_message", fake_notify)
    await coord._async_notify("notify.no_title", "Test alert")
    await hass.async_block_till_done()
    assert len(seen) == 1 and "title" not in seen[0]

    async def failing_legacy(call):
        raise HomeAssistantError("boom")

    hass.services.async_register("notify", "broken", failing_legacy)
    await coord._async_notify("notify.broken", "Test alert")
    await hass.async_block_till_done()


async def test_sources_prefer_live_over_restored_and_clear_alternatives(hass: HomeAssistant) -> None:
    reg = er.async_get(hass)
    reg.async_get_or_create("sensor", "forecast_solar", "tomorrow", suggested_object_id="energy_production_tomorrow")
    reg.async_get_or_create(
        "sensor", "solcast_solar", "tomorrow", suggested_object_id="solcast_pv_forecast_tomorrow"
    )
    hass.states.async_set("sensor.energy_production_tomorrow", "unavailable", {"restored": True})
    hass.states.async_set("sensor.solcast_pv_forecast_tomorrow", "12.4", {"unit_of_measurement": "kWh"})

    from custom_components.energy_hub.sources import discover

    inst = discover(hass, parse({}), None, load_profiles())
    assert inst.roles.get("forecast_energy_tomorrow") == "sensor.solcast_pv_forecast_tomorrow"

    # Overriding pv_power with one entity clears auto-detected alternatives.
    inst2 = Installation(roles={"pv_power": "sensor.a"}, alternatives={"pv_power": ["sensor.b"]})
    from custom_components.energy_hub.sources import _apply_yaml

    _apply_yaml(parse({"entities": {"pv_power": "sensor.c"}}, {}), inst2, ["sensor.c"])
    assert inst2.roles["pv_power"] == "sensor.c"
    assert "pv_power" not in inst2.alternatives


async def test_simulate_rejects_concurrent_calls(hass: HomeAssistant, hass_ws_client) -> None:
    assert await async_setup_component(hass, DOMAIN, {DOMAIN: {"demo": True, "show_panel": False}})
    await hass.async_block_till_done()
    entry = hass.config_entries.async_entries(DOMAIN)[0]
    coord = entry.runtime_data
    client = await hass_ws_client(hass)
    async with coord._simulate_lock:
        await client.send_json_auto_id({"type": "energy_hub/simulate", "kwp": 3, "battery_kwh": 5})
        reply = await client.receive_json()
        assert reply["success"] is False
        assert reply["error"]["code"] == "in_progress"
    assert isinstance(coord._simulate_lock, asyncio.Lock)


async def test_ws_settings_redacts_admin_fields_for_non_admin(
    hass: HomeAssistant, hass_ws_client, hass_admin_user
) -> None:
    assert await async_setup_component(hass, DOMAIN, {DOMAIN: {"demo": True, "show_panel": False}})
    await hass.async_block_till_done()
    client = await hass_ws_client(hass)
    hass_admin_user.groups = []
    hass_admin_user.mock_policy({"entities": True})
    await client.send_json_auto_id({"type": "energy_hub/settings"})
    reply = await client.receive_json()
    assert reply["success"] is True
    for key in ("yaml", "notify", "budget", "budgets", "contracts", "installation", "excluded"):
        assert key not in reply["result"]


async def test_follow_gas_unit_on_recorder_statistics(hass: HomeAssistant) -> None:
    entry = MockConfigEntry(domain=DOMAIN, unique_id=DOMAIN, options={"demo": False, "show_panel": False})
    entry.add_to_hass(hass)
    cfg = parse({"tariff": {"gas": {"price_kwh": 0.10, "kwh_per_m3": 11.2}}}, {})
    assert cfg.meter_prices["gas"] == pytest.approx(1.12)
    coord = EnergyHubCoordinator(hass, entry, cfg)
    coord.installation = Installation(meter_statistics={"gas": ["gazpar:meter"]})
    with patch(
        "custom_components.energy_hub.coordinator.recorder_history.async_read_meter_statistics",
        return_value={"gas": "kWh"},
    ):
        await coord._async_read_meters()
    assert cfg.meter_prices["gas"] == pytest.approx(0.10)
    # Silence unused import warning for UnitConfig check
    assert UnitConfig(name="x").name == "x"
