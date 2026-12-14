"""
Run: python -m pytest tests/test_calculations.py -v
(or just: python tests/test_calculations.py)

Every assertion below is copied directly from a worked example printed in
the policy PDFs, so a failing test means your math disagrees with the
documents themselves -- fix the code, not the test.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime
import pytest
from policy.calculations import (
    calc_rental_charge, calc_late_fee, calc_ev_battery_fee,
    calc_cancellation_refund, cancellation_policy_version,
    calc_security_deposit, damage_liability, apply_gst, parse_ts,
)

def test_rental_charge_examples():
    # RW-POL-01 §4.2, hourly=80, daily=700
    assert calc_rental_charge(4, 80, 700) == 320
    assert calc_rental_charge(10, 80, 700) == 700   # 800 capped to 700
    assert calc_rental_charge(24, 80, 700) == 700
    assert calc_rental_charge(27, 80, 700) == 940   # 700 + 3*80

def test_late_fee_examples():
    # RW-POL-04 §1.4, hourly_rate=100, no grace period (STANDARD tier)
    base = datetime(2026, 1, 1, 10, 0, 0)
    cases = [
        (5,   1, 150),
        (59,  1, 150),
        (61,  2, 300),
        (180, 3, 450),
        (195, 4, 600),
    ]
    for minutes_late, exp_hours, exp_fee in cases:
        actual = datetime(2026, 1, 1, 10 + minutes_late // 60, minutes_late % 60, 0)
        result = calc_late_fee(base, actual, 100, "STANDARD")
        assert result["hours_charged"] == exp_hours, f"{minutes_late}min -> expected {exp_hours}h, got {result['hours_charged']}h"
        assert result["fee_excl_gst"] == exp_fee, f"{minutes_late}min -> expected fee {exp_fee}, got {result['fee_excl_gst']}"

def test_gold_grace_period():
    base = datetime(2026, 1, 1, 10, 0, 0)
    # exactly 30 min late -> GOLD gets full waiver
    actual_30 = datetime(2026, 1, 1, 10, 30, 0)
    r = calc_late_fee(base, actual_30, 100, "GOLD")
    assert r["fee_excl_gst"] == 0.0

    # 31 min late -> GOLD loses grace ENTIRELY, full lateness charged from minute 1
    actual_31 = datetime(2026, 1, 1, 10, 31, 0)
    r2 = calc_late_fee(base, actual_31, 100, "GOLD")
    assert r2["hours_charged"] == 1   # 31 min -> ceil to 1 hour, charged in full (not reduced by the 30min grace)
    assert r2["fee_excl_gst"] == 150.0

    # STANDARD/SILVER get no grace at all, even at 5 minutes
    actual_5 = datetime(2026, 1, 1, 10, 5, 0)
    r3 = calc_late_fee(base, actual_5, 100, "STANDARD")
    assert r3["fee_excl_gst"] == 150.0

def test_ev_battery_fee_boundary():
    assert calc_ev_battery_fee(9)["fee_excl_gst"] == 150.0   # below 10 -> fee
    assert calc_ev_battery_fee(10)["fee_excl_gst"] == 0.0    # exactly 10 -> NO fee (explicit PDF note)
    assert calc_ev_battery_fee(50)["fee_excl_gst"] == 0.0
    assert calc_ev_battery_fee(None)["applicable"] is False  # non-EV vehicle

def test_cancellation_policy_version_cutoff():
    # Cutoff: 2026-07-01 00:00 IST == 2026-06-30 18:30 UTC
    just_before = datetime(2026, 6, 30, 18, 29, 59)
    just_after  = datetime(2026, 6, 30, 18, 30, 0)
    assert cancellation_policy_version(just_before) == "V1"
    assert cancellation_policy_version(just_after) == "V2"

def test_cancellation_v1_example():
    # RW-POL-02 §5 worked example
    booked = datetime(2026, 5, 10, 12, 30, 0)   # well before cutoff -> V1
    scheduled_start = datetime(2026, 5, 20, 3, 30, 0)   # 20 May 09:00 IST = 03:30 UTC
    cancelled = datetime(2026, 5, 19, 15, 30, 0)        # 19 May 21:00 IST = 15:30 UTC, 12h before pickup
    rental_paid = 500.0
    gst_paid = apply_gst(rental_paid)  # 90.0
    r = calc_cancellation_refund(booked, cancelled, scheduled_start, rental_paid, gst_paid)
    assert r["policy_version"] == "V1"
    assert r["refund_pct"] == 0.50
    assert r["refund_amount"] == 250.0

def test_cancellation_made_before_cutoff_but_cancelled_after_stays_v1():
    # Booking made in June 2026 (V1), cancelled in August 2026 -> MUST still be V1.
    booked = datetime(2026, 6, 15, 10, 0, 0)
    scheduled_start = datetime(2026, 8, 20, 10, 0, 0)
    cancelled = datetime(2026, 8, 19, 9, 0, 0)  # 25h before pickup
    r = calc_cancellation_refund(booked, cancelled, scheduled_start, 1000.0, 180.0)
    assert r["policy_version"] == "V1"
    assert r["refund_pct"] == 1.00  # >=24h under V1

def test_cancellation_by_ridewise_always_full_refund():
    booked = datetime(2026, 8, 1, 0, 0, 0)
    scheduled_start = datetime(2026, 8, 1, 1, 0, 0)  # only 1h before pickup
    cancelled = datetime(2026, 8, 1, 0, 30, 0)
    r = calc_cancellation_refund(booked, cancelled, scheduled_start, 1000.0, 180.0,
                                  cancelled_by_ridewise=True)
    assert r["refund_pct"] == 1.00
    assert r["reason"] == "CANCELLED_BY_RIDEWISE"

def test_no_show_zero_refund():
    r = calc_cancellation_refund(
        datetime(2026,1,1), datetime(2026,1,2), datetime(2026,1,2),
        1000.0, 180.0, is_no_show=True)
    assert r["refund_pct"] == 0.0

def test_security_deposit():
    assert calc_security_deposit("BIKE", 2) == 1000.0
    assert calc_security_deposit("EV_BIKE", 50) == 1000.0
    assert calc_security_deposit("SCOOTER", 23) == 0.0   # under 24h -> no deposit
    assert calc_security_deposit("SCOOTER", 24) == 500.0
    assert calc_security_deposit("EV_SCOOTER", 30) == 500.0

def test_damage_liability_states():
    charged = damage_liability("CHARGED", 350.0)
    assert charged.customer_owes_now is True
    assert charged.amount_due == 350.0
    assert charged.gst_amount == 63.0
    assert charged.total_incl_gst == 413.0
    assert damage_liability("OPEN", 1200.0).customer_owes_now is False
    assert damage_liability("OPEN", 1200.0).amount_due is None
    assert damage_liability("DISPUTED", 400.0).customer_owes_now is False
    assert damage_liability("WAIVED", 500.0).customer_owes_now is False
    assert damage_liability("WAIVED", 500.0).amount_due == 0.0
    assert damage_liability("WAIVED", 500.0).total_incl_gst == 0.0


def test_late_fee_case_insensitive_and_none_guard():
    base = datetime(2026, 1, 1, 10, 0, 0)
    r = calc_late_fee(base, datetime(2026, 1, 1, 10, 20, 0), 100, "gold")
    assert r["fee_excl_gst"] == 0.0
    with pytest.raises(ValueError):
        calc_late_fee(base, None, 100, "STANDARD")


def test_parse_ts_ist_conversion_at_policy_cutoff():
    assert cancellation_policy_version(parse_ts("2026-06-30 20:00:00 IST")) == "V1"
    assert cancellation_policy_version(parse_ts("2026-07-01 00:00:00 IST")) == "V2"
    assert cancellation_policy_version(parse_ts("2026-06-30T18:30:00Z")) == "V2"


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {t.__name__}: {e}")
            failed += 1
        except Exception:
            print(f"ERROR {t.__name__}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
