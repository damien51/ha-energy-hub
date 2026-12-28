"""The weather entity's daily forecast and its wind and sun now, for the heating of the days ahead."""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import date
from typing import Any

from homeassistant.const import UnitOfSpeed, UnitOfTemperature
from homeassistant.core import HomeAssistant, State
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util
from homeassistant.util.unit_conversion import SpeedConverter, TemperatureConverter

from .analytics.clearsky import CONDITION_CLOUDS
from .analytics.heating import Weather

_LOGGER = logging.getLogger(__name__)
TIMEOUT = 15


def _value(value: Any, unit: str | None, to: str, converter: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    if unit and unit != to:
        valid = getattr(converter, "VALID_UNITS", None)
        if valid is not None and unit not in valid:
            return None
        try:
            return converter.convert(value, unit, to)
        except (HomeAssistantError, ValueError):
            return None
    return float(value)


def _wind(value: Any, attrs: dict[str, Any]) -> float | None:
    return _value(value, attrs.get("wind_speed_unit"), UnitOfSpeed.KILOMETERS_PER_HOUR, SpeedConverter)


def _sun(values: dict[str, Any], condition: str | None) -> float | None:
    cover = values.get("cloud_coverage")
    clouds = cover / 100 if isinstance(cover, int | float) else CONDITION_CLOUDS.get(condition or "")
    return None if clouds is None else 1 - clouds


def wind_and_sun(state: State | None) -> tuple[float | None, float | None]:
    """The wind (km/h) and the share of sun (0 to 1) now."""
    if state is None:
        return None, None
    return _wind(state.attributes.get("wind_speed"), state.attributes), _sun(state.attributes, state.state)


def read_forecast(rows: list[dict[str, Any]], attrs: dict[str, Any]) -> dict[date, Weather]:
    """The days of a daily forecast; the mean temperature is halfway between the day's lowest and highest."""
    out = {}
    unit = attrs.get("temperature_unit")
    for row in rows:
        raw_dt = str(row.get("datetime", ""))
        at = dt_util.parse_datetime(raw_dt)
        if at is None and (d := dt_util.parse_date(raw_dt)) is not None:
            day = d
        elif at is not None:
            if at.tzinfo is None:
                at = at.replace(tzinfo=dt_util.get_default_time_zone())
            day = dt_util.as_local(at).date()
        else:
            continue
        high, low = (
            _value(row.get(key), unit, UnitOfTemperature.CELSIUS, TemperatureConverter)
            for key in ("temperature", "templow")
        )
        # A day without its lowest would be taken for a warm one.
        if high is None or low is None:
            continue
        out[day] = Weather((high + low) / 2, _wind(row.get("wind_speed"), attrs), _sun(row, row.get("condition")))
    return out


async def async_forecast(hass: HomeAssistant, entity_id: str | None) -> dict[date, Weather]:
    """Empty when there is no weather entity, or when it has no daily forecast."""
    if not entity_id or (state := hass.states.get(entity_id)) is None:
        return {}
    try:
        async with asyncio.timeout(TIMEOUT):
            answer = await hass.services.async_call(
                "weather",
                "get_forecasts",
                {"entity_id": entity_id, "type": "daily"},
                blocking=True,
                return_response=True,
            )
        return read_forecast((answer or {}).get(entity_id, {}).get("forecast") or [], dict(state.attributes))
    except Exception as err:  # noqa: BLE001 - whatever a weather integration raises, the panel goes on without it
        _LOGGER.debug("No daily forecast from %s: %s", entity_id, err)
        return {}
