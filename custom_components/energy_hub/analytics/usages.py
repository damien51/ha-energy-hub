"""What the energy was used for: appliance cycles, meals, showers and baths, and the leaks a flow gives away.

- An appliance cycle is a run of its power above its idle level, closed once it stayed quiet long enough for the pauses
  of a programme (event detection of the non-intrusive load monitoring, Hart, Proc. IEEE 1992, on a metered appliance).
- A draw of water is a run of the meter's index; its litres and minutes are compared with what a shower or a bath
  usually takes (naive Bayes on two Gaussian features). The user's corrections move those usual values.

Nothing here knows of a person: only of quantities and times.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import mean, pstdev

IDLE_KW = 0.015
MIN_CYCLE_SECONDS = 180
MIN_CYCLE_KWH = 0.03
MAX_CYCLE_GAP = 900
# Quiet time that ends a cycle: a dishwasher soaks and dries without drawing anything for a while.
QUIET_SECONDS = {"dishwasher": 1500, "washing": 600, "dryer": 600, "cooking": 1500}
DEFAULT_QUIET_SECONDS = 600
WET = ("washing", "dishwasher")
# Two readings of the meter further apart say how much was drawn, not when.
MAX_INDEX_GAP = 600
DRAW_QUIET_SECONDS = 120
SMALL_DRAW_LITRES = 15
# A garden is watered for an hour; a tap or a hose left open runs on.
LONG_FLOW_SECONDS = 7200
SURE = 0.75
STEAMY = ("shower", "bath")
# (litres, spread), (minutes, spread)
USUAL = {
    "shower": ((50.0, 22.0), (7.0, 3.5)),
    "bath": ((130.0, 32.0), (12.0, 5.0)),
    "toilet": ((6.5, 2.0), (1.5, 0.8)),
    "tap": ((3.0, 3.0), (1.0, 1.0)),
    "garden": ((250.0, 150.0), (45.0, 25.0)),
    "other": ((60.0, 60.0), (15.0, 15.0)),
}
# How many corrections weigh as much as the usual values above.
PRIOR_WEIGHT = 4
LEARNED_KEPT = 40


@dataclass(slots=True)
class Cycle:
    start: float
    end: float
    kwh: float
    eur: float


@dataclass(slots=True)
class CycleDetector:
    """The cycles of one appliance, fed with its power."""

    quiet: float = DEFAULT_QUIET_SECONDS
    _start: float | None = None
    _active: float = 0.0
    _last: float | None = None
    _kwh: float = 0.0
    _eur: float = 0.0
    _price: float | None = None
    # Counter, time, energy and cost at its last advance. Power estimates after
    # this anchor are replaced, not added, when the plug reports its next delta.
    _anchor: tuple[float, float, float, float] | None = None
    # The counter before its first advance: somewhere inside a step (up to 1 kWh on some plugs), so it dates nothing.
    _index: float | None = None
    _price_seconds: float = 0.0
    _resuming: bool = False

    @property
    def running(self) -> bool:
        return self._start is not None

    @property
    def started(self) -> float | None:
        return self._start

    @property
    def eur(self) -> float:
        """What the cycle going on cost so far."""
        return self._eur

    @property
    def kwh(self) -> float:
        return self._kwh

    @property
    def price(self) -> float | None:
        return self._price

    def checkpoint(self) -> dict:
        """Only for a running cycle in the opt-in journal."""
        return {
            "start": self._start,
            "active": self._active,
            "last": self._last,
            "kwh": self._kwh,
            "eur": self._eur,
            "price": self._price,
            "index": self._index,
            "anchor": self._anchor,
            "price_seconds": self._price_seconds,
        }

    def resume(self, saved: dict, now: float) -> bool:
        """Never join runs across a long outage or an incompatible checkpoint."""
        try:
            start, active, last = (float(saved[k]) for k in ("start", "active", "last"))
            if not start <= active <= last <= now or now - last > MAX_CYCLE_GAP:
                return False
            kwh, eur, seconds = (float(saved[k]) for k in ("kwh", "eur", "price_seconds"))
            price = None if saved["price"] is None else float(saved["price"])
            anchor = None
            if saved["anchor"] is not None:
                index, at, energy, cost = map(float, saved["anchor"])
                if not start <= at <= last or index < 0 or not 0 <= energy <= kwh:
                    return False
                anchor = (index, at, energy, cost)
            if kwh < 0 or not all(math.isfinite(v) for v in (start, kwh, eur, seconds, price or 0, *(anchor or ()))):
                return False
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        raw_index = saved.get("index")
        if raw_index is not None:
            try:
                raw_index = float(raw_index)
                if not math.isfinite(raw_index) or raw_index < 0:
                    raw_index = None
            except (TypeError, ValueError):
                raw_index = None
        self._start, self._active, self._last = start, active, last
        self._kwh, self._eur, self._price = kwh, eur, price
        self._index = raw_index
        self._anchor, self._price_seconds, self._resuming = anchor, seconds, True
        return True

    def feed(
        self,
        t: float,
        kw: float | None,
        price: float | None = None,
        index: float | None = None,
        changed_at: float | None = None,
    ) -> Cycle | None:
        """One reading; returns the cycle it closes, if any."""
        if self._last is not None and t < self._last:
            return None
        if self._resuming and kw is None and self._last is not None and t - self._last <= MAX_CYCLE_GAP:
            # The first coordinator refresh may precede the plug coming online.
            return None
        if self.running and kw is None and self._last is not None and t - self._last <= MAX_CYCLE_GAP:
            # Transient unavailable reading mid-cycle: wait before closing/splitting.
            return None
        last, self._last = self._last, t
        dt = t - last if last is not None else 0.0
        resuming, self._resuming = self._resuming, False
        if dt > MAX_CYCLE_GAP and self.running:
            return self._close()
        active = kw is not None and math.isfinite(kw) and kw > IDLE_KW
        if not self.running:
            if not active:
                return None
            self._start, self._kwh, self._eur = t, 0.0, 0.0
            self._anchor, self._index, self._price_seconds, self._price = None, None, 0.0, price
            dt = 0.0
        # Tariffs apply to elapsed time, not just the price at the end of a gap.
        rate = price if price is not None else self._price
        old = self._price if self._price is not None else rate
        before = dt if changed_at is None else min(dt, max(0.0, changed_at - (t - dt)))
        weighted = before * (old or 0.0) + (dt - before) * (rate or 0.0)
        self._price, self._price_seconds = rate, self._price_seconds + weighted
        if active:
            self._active = t
            if not resuming:
                self._kwh += kw * dt / 3600
                self._eur += kw * weighted / 3600
        if index is not None and math.isfinite(index) and index >= 0 and (resuming or t - self._active <= 120):
            self._meter(t, index)
        if not active and t - self._active >= self.quiet:
            return self._close()
        return None

    def _meter(self, t: float, index: float) -> None:
        """Replaces the estimate by the counter between two of its advances: only then is what it reads exact, whatever
        its step. The energy before the first advance and after the last one stays estimated from the power."""
        if self._anchor is None:
            before, self._index = self._index, index
            if before is None or index <= before:
                return
        else:
            previous, at, energy, cost = self._anchor
            delta, elapsed = index - previous, t - at
            if delta <= 0 or elapsed <= 0:
                # Ignore a temporary zero/reset; never count a return to the old index as usage.
                return
            # Allow for quantisation and non-simultaneous power and energy reports.
            # Reject counter replacements, stale jumps and gaps spanning another run.
            if elapsed <= MAX_CYCLE_GAP + 120 and delta <= 0.05 + 25 * elapsed / 3600:
                self._kwh = energy + delta
                self._eur = cost + delta * self._price_seconds / elapsed
        self._anchor = (index, t, self._kwh, self._eur)
        self._price_seconds = 0.0

    def _close(self) -> Cycle | None:
        start, self._start = self._start, None
        if start is None or self._active - start < MIN_CYCLE_SECONDS or self._kwh < MIN_CYCLE_KWH:
            return None
        return Cycle(start, self._active, self._kwh, self._eur)


@dataclass(slots=True)
class Draw:
    """Water drawn without a stop."""

    start: float
    end: float
    litres: float

    @property
    def minutes(self) -> float:
        return max((self.end - self.start) / 60, 0.5)


@dataclass(slots=True)
class DrawDetector:
    """The draws of water, fed with the meter's index in litres."""

    _index: float | None = None
    # The index before it went down: a new meter, or a sensor at 0 while it restarts.
    _before: float | None = None
    _last_read: float | None = None
    _changed: float | None = None
    _open: Draw | None = None

    def feed(self, t: float, index: float) -> Draw | None:
        if index < 0:
            return None
        last, self._index = self._index, index
        last_read, self._last_read = self._last_read, t
        used = index - last if last is not None else 0.0
        if used < 0:
            self._before = max(last, self._before or 0.0)
        elif self._before is not None and index >= self._before:
            # Back where it was: the whole index was not drawn at once.
            used, self._before = index - self._before, None
        closed = None
        if self._open and t - self._open.end >= DRAW_QUIET_SECONDS:
            closed, self._open = self._open, None
        if last is None or used < 0:
            self._changed = t
            return closed
        if used == 0:
            return closed
        self._changed = t
        if self._open:
            self._open.end = t
            self._open.litres += used
        elif used <= SMALL_DRAW_LITRES or (last_read is not None and t - last_read <= MAX_INDEX_GAP):
            # The index moves by steps: the draw began before the first one, half a minute at least.
            self._open = Draw(t - 30, t, used)
        return closed

    def flowing(self, t: float) -> float | None:
        """For how long the water has been running, in seconds."""
        if self._open is None or t - self._open.end >= DRAW_QUIET_SECONDS:
            return None
        return t - self._open.start


def refills(draws: Sequence[Draw], count: int = 6) -> float | None:
    """The litres of a tank that fills itself again and again (a cistern whose flap leaks): the last ``count`` draws of
    the same small volume at regular intervals, with nobody asking for it. None otherwise."""
    last = list(draws)[-count:]
    if len(last) < count or any(d.litres > SMALL_DRAW_LITRES for d in last):
        return None
    volumes = [d.litres for d in last]
    gaps = [b.start - a.end for a, b in pairwise(last)]
    if min(gaps) < 300 or max(gaps) > 3 * 3600:
        return None
    if pstdev(volumes) > 0.2 * mean(volumes) or pstdev(gaps) > 0.25 * mean(gaps):
        return None
    return mean(volumes)


@dataclass(slots=True)
class Learned:
    """The draws the user named: ``{kind: [[litres, minutes], …]}``."""

    seen: dict[str, list[list[float]]] = field(default_factory=dict)

    def add(self, kind: str, draw: Draw) -> None:
        if kind in USUAL:
            rows = self.seen.setdefault(kind, [])
            rows.append([round(draw.litres, 1), round(draw.minutes, 1)])
            del rows[:-LEARNED_KEPT]

    def usual(self, kind: str) -> tuple[tuple[float, float], tuple[float, float]]:
        """The usual litres and minutes, moved towards what the user named."""
        rows = self.seen.get(kind) or []
        out = []
        for i, (centre, spread) in enumerate(USUAL[kind]):
            values = [r[i] for r in rows]
            n = len(values)
            middle = (centre * PRIOR_WEIGHT + sum(values)) / (PRIOR_WEIGHT + n)
            variance = spread**2 * PRIOR_WEIGHT + sum((v - middle) ** 2 for v in values)
            out.append((middle, math.sqrt(variance / (PRIOR_WEIGHT + n))))
        return out[0], out[1]


def classify(draw: Draw, learned: Learned, humidity_rise: float | None = None) -> tuple[str, float, dict[str, float]]:
    """What a draw of water was: the likeliest kind, how sure (0..1), and the share of each.

    ``humidity_rise``: points of relative humidity gained in the bathroom meanwhile (None: no sensor)."""
    scores = {}
    for kind in USUAL:
        score = 0.0
        for value, (middle, spread) in zip((draw.litres, draw.minutes), learned.usual(kind), strict=True):
            score += -((value - middle) ** 2) / (2 * spread**2) - math.log(spread)
        scores[kind] = score
    if humidity_rise is not None:
        # Steam means a bathroom; its absence makes one unlikely.
        steam = humidity_rise >= 5
        for kind in USUAL:
            if kind not in STEAMY:
                scores[kind] += math.log(0.1 if steam else 20)
    top = max(scores.values())
    weights = {k: math.exp(s - top) for k, s in scores.items()}
    whole = sum(weights.values())
    shares = {k: w / whole for k, w in weights.items()}
    best = max(shares, key=shares.get)
    return best, shares[best], shares
