"""
policy/calculations.py

Deterministic implementations of every numeric rule in the RideWise policy
pack. These are plain functions — NOT the LLM. The LLM should call these
as tools and report their results; it should never be asked to "do the
math" itself, because the rules below have sharp edges (ceiling functions,
caps, version cutoffs) that generation gets wrong silently.

Every function is pure (no DB/network access) so it can be unit tested
against the worked examples printed in the PDFs themselves.

Sources:
  RW-POL-01 v3.0  Rental Agreement & Terms
  RW-POL-02 v1    Cancellation & Refund Policy (bookings made before 2026-07-01 00:00 IST)
  RW-POL-03 v2    Cancellation & Refund Policy (bookings made on/after 2026-07-01 00:00 IST)
  RW-POL-04 v2.1  Late Return & Damage Penalty Schedule
  RW-POL-05 v1.4  EV User Guide & FAQ
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math

GST_RATE = 0.18

# IST is UTC+5:30, fixed offset, no DST in India.
IST_OFFSET = timedelta(hours=5, minutes=30)

# RW-POL-03 scope clause: cutoff is 1 July 2026, 00:00 IST.
# Converted to UTC for comparison against DB timestamps (which are UTC):
# 2026-07-01 00:00 IST == 2026-06-30 18:30 UTC.
CANCELLATION_POLICY_CUTOFF_UTC = datetime(2026, 6, 30, 18, 30, 0)

TS_FMT = "%Y-%m-%d %H:%M:%S"


def parse_ts(ts: str | None) -> datetime | None:
    """Parse a timestamp string into a naive UTC datetime. None-safe.
    Accepts DB format ('YYYY-MM-DD HH:MM:SS' UTC), ISO-8601 ('T', 'Z',
    '+05:30'), or a trailing 'IST' / 'UTC' marker."""
    if ts is None:
        return None
    s = ts.strip()
    if not s:
        return None
    is_ist = False
    if s.upper().endswith(" IST"):
        s = s[:-4].strip()
        is_ist = True
    elif s.upper().endswith(" UTC"):
        s = s[:-4].strip()
    elif s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    if is_ist:
        return dt - IST_OFFSET
    return dt


# ---------------------------------------------------------------------------
# 1. Rental charge  (RW-POL-01 §4)
# ---------------------------------------------------------------------------

def calc_rental_charge(hours: float, hourly_rate: float, daily_rate: float) -> float:
    """
    Cheaper-combination rule:
      - every full 24h block -> daily_rate
      - remaining hours -> hourly_rate, capped at ONE daily_rate
    hours may be fractional in theory but bookings are made in whole hours
    (min 2h) per §3.2 — we don't enforce that here, callers should validate
    booking duration upstream if needed.
    """
    if hours < 0:
        raise ValueError("hours must be non-negative")
    full_days = int(hours // 24)
    remaining_hours = hours - full_days * 24
    remainder_charge = min(remaining_hours * hourly_rate, daily_rate)
    return round(full_days * daily_rate + remainder_charge, 2)


# Sanity checks straight from the PDF's own worked examples (hourly=80, daily=700):
#   4h  -> 320
#   10h -> 700   (800 capped to 700)
#   24h -> 700
#   27h -> 940   (700 + 3*80)


# ---------------------------------------------------------------------------
# 2. GST  (RW-POL-01 §4.3 / RW-POL-04 intro)
# ---------------------------------------------------------------------------

def apply_gst(amount: float, rate: float = GST_RATE) -> float:
    """Returns the GST component only (not amount+GST)."""
    return round(amount * rate, 2)


def amount_with_gst(amount: float, rate: float = GST_RATE) -> float:
    return round(amount * (1 + rate), 2)


# ---------------------------------------------------------------------------
# 3. Late return fee  (RW-POL-04 §1, Annexure A)
# ---------------------------------------------------------------------------

GOLD_GRACE_MINUTES = 30  # "up to and including 30 min" -> no fee for GOLD
VALID_TIERS = ("STANDARD", "SILVER", "GOLD")

def late_hours_charged(scheduled_end: datetime, actual_return: datetime) -> int:
    """
    Ceiling-hours of lateness. Any part of an hour counts as a full hour.
    Returns 0 if not late or returned early/on time.
    """
    if scheduled_end is None or actual_return is None:
        raise ValueError("scheduled_end and actual_return are required")
    if actual_return <= scheduled_end:
        return 0
    late_minutes = (actual_return - scheduled_end).total_seconds() / 60.0
    return math.ceil(late_minutes / 60.0)


def calc_late_fee(
    scheduled_end: datetime,
    actual_return: datetime,
    hourly_rate: float,
    customer_tier: str,
) -> dict:
    """
    Returns {"late_minutes", "hours_charged", "fee_excl_gst", "gst", "fee_incl_gst"}.

    Grace period rule (Annexure A): only GOLD gets a grace period (30 min,
    inclusive). If actual lateness is WITHIN the grace period -> fee is 0.
    If lateness EXCEEDS the grace period, the grace period does NOT reduce
    the lateness — the FULL lateness is charged, exactly like any other
    tier (explicitly stated in §1.3). So grace is all-or-nothing, not a
    30-minute discount.
    """
    if scheduled_end is None or actual_return is None:
        raise ValueError("scheduled_end and actual_return are required (vehicle may not be returned yet).")
    if hourly_rate < 0:
        raise ValueError("hourly_rate must be non-negative")
    tier = customer_tier.strip().upper()
    if tier not in VALID_TIERS:
        raise ValueError(f"Unknown customer_tier: {customer_tier}")

    if actual_return <= scheduled_end:
        return {"late_minutes": 0, "hours_charged": 0, "fee_excl_gst": 0.0,
                "gst": 0.0, "fee_incl_gst": 0.0}

    late_minutes = (actual_return - scheduled_end).total_seconds() / 60.0

    if tier == "GOLD" and late_minutes <= GOLD_GRACE_MINUTES:
        return {"late_minutes": round(late_minutes, 1), "hours_charged": 0,
                "fee_excl_gst": 0.0, "gst": 0.0, "fee_incl_gst": 0.0}

    hours_charged = math.ceil(late_minutes / 60.0)
    fee_excl_gst = round(hours_charged * 1.5 * hourly_rate, 2)
    gst = apply_gst(fee_excl_gst)
    return {
        "late_minutes": round(late_minutes, 1),
        "hours_charged": hours_charged,
        "fee_excl_gst": fee_excl_gst,
        "gst": gst,
        "fee_incl_gst": round(fee_excl_gst + gst, 2),
    }


# Sanity checks from PDF (hourly_rate=100, no grace):
#   5 min late   -> 1h -> fee 150
#   59 min late  -> 1h -> fee 150
#   1h1m late    -> 2h -> fee 300
#   3h late      -> 3h -> fee 450
#   3h15m late   -> 4h -> fee 600


# ---------------------------------------------------------------------------
# 4. EV low-battery fee  (RW-POL-04 §2, confirmed by RW-POL-05 Fig.2)
# ---------------------------------------------------------------------------

LOW_BATTERY_FEE = 150.0
LOW_BATTERY_THRESHOLD_PCT = 10  # fee applies strictly BELOW this; ==10 is fine, no fee

def calc_ev_battery_fee(return_battery_pct: int | None) -> dict:
    """
    return_battery_pct is None for non-EV vehicles (or EVs not yet returned)
    -> no fee, not applicable.
    Strictly < 10% triggers the flat fee. Exactly 10% does NOT (per PDF:
    "Exactly 10% is not below 10%, so no fee is charged.").
    This fee is independent of and additive to any late fee (RW-POL-05 FAQ).
    """
    if return_battery_pct is None:
        return {"applicable": False, "fee_excl_gst": 0.0, "gst": 0.0, "fee_incl_gst": 0.0}
    if not (0 <= return_battery_pct <= 100):
        raise ValueError(f"return_battery_pct must be between 0 and 100, got {return_battery_pct}")
    if return_battery_pct < LOW_BATTERY_THRESHOLD_PCT:
        gst = apply_gst(LOW_BATTERY_FEE)
        return {"applicable": True, "fee_excl_gst": LOW_BATTERY_FEE, "gst": gst,
                "fee_incl_gst": round(LOW_BATTERY_FEE + gst, 2)}
    return {"applicable": True, "fee_excl_gst": 0.0, "gst": 0.0, "fee_incl_gst": 0.0}


# ---------------------------------------------------------------------------
# 5. Security deposit  (RW-POL-01 §5) — informational, not a payments-table item
# ---------------------------------------------------------------------------

def calc_security_deposit(vehicle_type: str, booked_hours: float) -> float:
    """
    Bike / EV_BIKE: ₹1000 always.
    Scooter / EV_SCOOTER: ₹500, only if booked_hours >= 24.
    No GST on deposits. NOTE: deposit RETURNS are handled by the payment
    gateway directly and never appear in the payments table — callers
    (and the assistant's reply text) must say so rather than treating an
    absent deposit-refund row as missing/broken data.
    """
    vt = vehicle_type.upper()
    if vt in ("BIKE", "EV_BIKE"):
        return 1000.0
    if vt in ("SCOOTER", "EV_SCOOTER"):
        return 500.0 if booked_hours >= 24 else 0.0
    raise ValueError(f"Unknown vehicle_type: {vehicle_type}")


# ---------------------------------------------------------------------------
# 6. Cancellation refund  (RW-POL-02 v1 and RW-POL-03 v2) — THE VERSION SWITCH
# ---------------------------------------------------------------------------

def cancellation_policy_version(booked_at_utc: datetime) -> str:
    """
    Decided ONLY by booked_at (never by cancelled_at or scheduled_start).
    booked_at_utc must be a naive UTC datetime, matching DB storage.
    """
    return "V1" if booked_at_utc < CANCELLATION_POLICY_CUTOFF_UTC else "V2"


def _v1_refund_pct(hours_before_pickup: float) -> float:
    if hours_before_pickup >= 24:
        return 1.00
    if hours_before_pickup >= 6:
        return 0.50
    return 0.0


def _v2_refund_pct(hours_before_pickup: float) -> float:
    if hours_before_pickup >= 48:
        return 1.00
    if hours_before_pickup >= 12:
        return 0.75
    if hours_before_pickup >= 2:
        return 0.25
    return 0.0


def calc_cancellation_refund(
    booked_at: datetime,
    cancelled_at: datetime,
    scheduled_start: datetime,
    rental_amount_paid: float,
    rental_gst_paid: float,
    cancelled_by_ridewise: bool = False,
    is_no_show: bool = False,
) -> dict:
    """
    All three datetimes must be naive UTC (as stored in the DB).

    Precedence, matching the documents exactly:
      1. No-show -> 0% refund, full stop (not a cancellation at all, §3 both versions).
      2. Cancelled BY RideWise -> 100% refund always, regardless of version/timing (§2 both versions).
      3. Otherwise -> customer-initiated cancellation -> version-specific time-based table.

    Returns pct, refund amount (rental + proportional GST), and which policy
    version/table was applied, for transparency/citation in the reply.
    """
    if booked_at is None or cancelled_at is None or scheduled_start is None:
        raise ValueError("booked_at, cancelled_at, and scheduled_start are required")
    if is_no_show:
        return {"refund_pct": 0.0, "refund_amount": 0.0, "refund_gst": 0.0,
                "total_refund": 0.0, "reason": "NO_SHOW", "policy_version": None}

    if cancelled_by_ridewise:
        refund_amount = round(rental_amount_paid, 2)
        refund_gst = round(rental_gst_paid, 2)
        return {"refund_pct": 1.00, "refund_amount": refund_amount,
                "refund_gst": refund_gst, "total_refund": round(refund_amount + refund_gst, 2),
                "reason": "CANCELLED_BY_RIDEWISE", "policy_version": None}

    version = cancellation_policy_version(booked_at)
    hours_before_pickup = (scheduled_start - cancelled_at).total_seconds() / 3600.0
    hours_before_pickup = max(hours_before_pickup, 0.0)  # cancelling after pickup isn't a pre-pickup cancellation

    pct = _v1_refund_pct(hours_before_pickup) if version == "V1" else _v2_refund_pct(hours_before_pickup)

    refund_amount = round(rental_amount_paid * pct, 2)
    refund_gst = round(rental_gst_paid * pct, 2)
    return {
        "refund_pct": pct,
        "refund_amount": refund_amount,
        "refund_gst": refund_gst,
        "total_refund": round(refund_amount + refund_gst, 2),
        "reason": "CUSTOMER_CANCELLATION",
        "policy_version": version,
        "hours_before_pickup": round(hours_before_pickup, 2),
    }


# Sanity check from PDF example:
#   booked 2026-05-10 (V1), cancelled 12h before pickup, paid ₹500 ->
#   50% -> ₹250 refund (+ proportional GST ₹45 on a ₹90 GST base, i.e. 18% of 500)


# ---------------------------------------------------------------------------
# 7. Damage claim -> customer liability  (RW-POL-04 §3)
# ---------------------------------------------------------------------------

@dataclass
class DamageLiability:
    claim_status: str
    customer_owes_now: bool          # True only if status == CHARGED
    amount_due: float | None         # assessed_cost (excl GST) if CHARGED, else None
    explanation: str
    gst_amount: float | None = None
    total_incl_gst: float | None = None


def damage_liability(claim_status: str, assessed_cost: float | None) -> DamageLiability:
    """
    claim_status is a state, not a fixed fee. assessed_cost may be populated
    in the row regardless of status; whether it is actually OWED depends
    entirely on claim_status:
      OPEN      -> not yet charged, assessment/review in progress
      CHARGED   -> yes, assessed_cost (+ 18% GST per RW-POL-04) is owed
      DISPUTED  -> frozen pending resolution, not charged (yet)
      WAIVED    -> RideWise decided not to charge; customer owes nothing
    Lost keys (damage_category == LOST_KEY) go through this same flow,
    priced at replacement cost — no special-casing needed here.
    """
    status = claim_status.strip().upper()
    if status == "CHARGED":
        if assessed_cost is None or assessed_cost < 0:
            raise ValueError("CHARGED damage claims require a non-negative assessed_cost.")
        cost = round(assessed_cost, 2)
        gst = apply_gst(cost)
        return DamageLiability(
            status, True, cost,
            "Assessed cost has been confirmed and charged to the customer (18% GST applies per RW-POL-04).",
            gst_amount=gst,
            total_incl_gst=round(cost + gst, 2),
        )
    if status == "OPEN":
        return DamageLiability(status, False, None,
            "Damage has been reported; assessment or review is still in progress. "
            "No amount is owed yet.")
    if status == "DISPUTED":
        return DamageLiability(status, False, None,
            "Customer has disputed this claim; it is under review. "
            "No amount is owed until it is resolved.")
    if status == "WAIVED":
        return DamageLiability(status, False, 0.0,
            "RideWise has decided not to charge for this damage.",
            gst_amount=0.0, total_incl_gst=0.0)
    raise ValueError(f"Unknown claim_status: {claim_status}")
