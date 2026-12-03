"""False 'Charger connected' announcements: load changes that look like a charger.

Voltage alone cannot tell a charger from a load that switched off: the Pi 5 swings between
about 3 and 10 W (about 1 A from the pack, ~0.1 V across its internal resistance), which is
more than the 0.06 V plug-in step. These traces have NO charger connected.
"""
import math

import pytest

from picar_os.battery import BatteryMonitor
from picar_os.settings import SettingsStore


@pytest.fixture
def mon(tmp_path):
    events = []
    m = BatteryMonitor(None, SettingsStore(tmp_path / "settings.json"),
                       on_event=lambda text, level="info", say=False: events.append(text))
    m.events = events
    return m


def feed(m, volts, start=0.0, speed=0.0, cpu=None, busy=False):
    t = start
    for v in volts:
        m.sample(t, v, speed, cpu=cpu, busy=busy)
        t += 1.0
    return t


def said_charging(m):
    return any("Charger connected" in e for e in m.events)


# ------------------------------------------------------------- no charger: must stay silent
def test_cpu_load_drop_is_not_a_charger(mon):
    """Thermal governor pauses object detection on a hot Pi: CPU 80 % -> 20 %, pack +0.1 V."""
    t = feed(mon, [7.60] * 120, cpu=0.8)
    feed(mon, [7.70] * 300, start=t, cpu=0.2)
    assert not mon.charging and not said_charging(mon)


def test_long_speech_sag_recovery_is_not_a_charger(mon):
    """A long spoken reply loads the speaker amp; the voltage recovers when it ends."""
    t = feed(mon, [7.70] * 120, cpu=0.3)
    t = feed(mon, [7.60] * 15, start=t, cpu=0.3, busy=True)
    feed(mon, [7.70] * 120, start=t, cpu=0.3)
    assert not mon.charging and not said_charging(mon)


def test_relaxation_after_driving_is_not_a_charger(mon):
    """After a drive a Li-ion pack's resting voltage creeps up for minutes (~20 mV/min at first)."""
    t = feed(mon, [7.80] * 120, cpu=0.3)
    t = feed(mon, [7.50] * 120, start=t, speed=40, cpu=0.3)
    feed(mon, [7.74 - 0.06 * math.exp(-i / 180) for i in range(900)], start=t, cpu=0.3)
    assert not mon.charging and not said_charging(mon)


def test_load_increase_while_charging_is_not_an_unplug(mon):
    t = feed(mon, [7.60] * 120, cpu=0.2)
    t = feed(mon, [7.68 + 0.006 * i / 60 for i in range(420)], start=t, cpu=0.2)   # real charger
    assert mon.charging
    feed(mon, [7.62 + 0.006 * (420 + i) / 60 for i in range(60)], start=t, cpu=0.9)  # CPU busy
    assert mon.charging
    assert not any("Charger disconnected" in e for e in mon.events)


# ------------------------------------------------------------- real charger: still detected
def test_quiet_plug_in_is_still_detected_within_seconds(mon):
    t = feed(mon, [7.60] * 120, cpu=0.3)
    feed(mon, [7.68] * 8, start=t, cpu=0.3)
    assert mon.charging and said_charging(mon)


def test_plug_in_during_speech_is_detected_from_the_rise(mon):
    """The plug-in step is hidden by speech, so the steady charging rise has to find it."""
    t = feed(mon, [7.60] * 120, cpu=0.3)
    t = feed(mon, [7.58] * 12, start=t, cpu=0.3, busy=True)        # talking while being plugged in
    feed(mon, [7.68 + 0.006 * i / 60 for i in range(900)], start=t, cpu=0.3)   # +6 mV/min, 15 min
    assert mon.charging


def test_unconfirmed_charge_does_not_disable_critical_protection(mon):
    """Until the voltage has really risen, a 'charger' must not switch off low-battery protection."""
    t = feed(mon, [6.95] * 120, cpu=0.3)                          # nearly empty
    assert mon.critical
    t = feed(mon, [7.03] * 10, start=t, cpu=0.3)                  # step: maybe a charger
    assert mon.charging and mon.critical                          # protection stays on
    feed(mon, [7.03 + 0.008 * i / 60 for i in range(420)], start=t, cpu=0.3)   # it is a charger
    assert mon.charging and not mon.critical                      # confirmed: now it may relax
    assert mon.status()["charge_confirmed"]
