"""Reproducible synthetic authentication-log generator.

Creates 14 days of normal sign-ins for 50 accounts and injects four attack
scenarios on known days. The ground truth (which event belongs to which
scenario) goes to a *separate* labels file so it can never leak into the
features.

Only reserved documentation IP ranges (RFC 5737) are used, never real addresses.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SEED = 42
START = datetime(2026, 1, 5, tzinfo=timezone.utc)  # a Monday, day 1
N_ACCOUNTS = 50
N_DAYS = 14

# RFC 5737 documentation ranges: TEST-NET-1, TEST-NET-2, TEST-NET-3
DOC_NETWORKS = ("192.0.2", "198.51.100", "203.0.113")
HOME_COUNTRIES = ["JO", "US", "DE", "GB", "FR", "AE", "EG", "SA", "CA", "IN"]
ATTACKER_COUNTRIES = ["RU", "CN", "BR", "NG", "VN", "TR"]

# Which day (1-based) each attack happens. Single-window attacks appear in all
# three periods. The password-spraying campaign touches ~20 accounts at once,
# so it is kept out of the training days: a big cluster of identical anomalies
# in the training data teaches Isolation Forest that it is "normal" (see the
# model card in the README). Training must stay mostly normal.
ATTACK_PLAN: dict[str, list[int]] = {
    "brute_force": [3, 6, 9, 11, 13],
    "password_spraying": [8, 11, 13],
    "impossible_travel": [2, 5, 8, 10, 12, 14],
    "success_after_failures": [3, 7, 9, 11, 13],
}

# Normal (benign) users who forget their password: many failures, then success.
# They are hard negatives: a naive threshold rule will wrongly flag them.
FORGETFUL_USERS = [(7, 2, 9), (21, 6, 14), (33, 9, 10), (40, 12, 11)]  # (account idx, day, hour)

EVENT_FIELDS = ["event_id", "timestamp_utc", "account", "source_ip", "country", "outcome"]
LABEL_FIELDS = ["event_id", "scenario", "is_attack"]


@dataclass
class Account:
    name: str
    countries: list[str]
    ips: list[str]
    start_hour: int
    length: int  # working hours per day


@dataclass
class Event:
    ts: datetime
    account: str
    ip: str
    country: str
    outcome: str
    scenario: str = "normal"


def _ip_pool() -> list[str]:
    return [f"{net}.{host}" for net in DOC_NETWORKS for host in range(1, 255)]


def _make_accounts(rng: np.random.Generator, pool: list[str]) -> list[Account]:
    accounts = []
    for i in range(N_ACCOUNTS):
        n_countries = 1 if rng.random() < 0.7 else 2
        countries = [str(c) for c in rng.choice(HOME_COUNTRIES, size=n_countries, replace=False)]
        ips = [str(x) for x in rng.choice(pool, size=int(rng.integers(2, 4)), replace=False)]
        start_hour = int(rng.integers(6, 11))
        length = int(rng.integers(8, 10))
        accounts.append(Account(f"user{i + 1:02d}", countries, ips, start_hour, length))
    return accounts


def _day_start(day: int) -> datetime:
    return START + timedelta(days=day - 1)


def _normal_events(rng: np.random.Generator, acc: Account, day: int) -> list[Event]:
    day0 = _day_start(day)
    weekend = day0.weekday() >= 5
    if weekend:
        n = int(rng.integers(1, 3)) if rng.random() < 0.4 else 0
    else:
        n = int(rng.integers(3, 9))

    events: list[Event] = []
    for _ in range(n):
        if rng.random() < 0.04:  # occasional off-hours sign-in
            second = int(rng.integers(0, 86400 - 120))
        else:
            second = int(rng.integers(acc.start_hour * 3600, (acc.start_hour + acc.length) * 3600))
        ts = day0 + timedelta(seconds=second)
        ip = acc.ips[0] if rng.random() < 0.8 else acc.ips[int(rng.integers(len(acc.ips)))]
        country = acc.countries[0]
        if len(acc.countries) == 2 and rng.random() < 0.05:
            country = acc.countries[1]

        if rng.random() < 0.04:  # typo in the password, usually retried at once
            events.append(Event(ts, acc.name, ip, country, "failure"))
            if rng.random() < 0.85:
                retry = ts + timedelta(seconds=int(rng.integers(10, 60)))
                events.append(Event(retry, acc.name, ip, country, "success"))
        else:
            events.append(Event(ts, acc.name, ip, country, "success"))
    return events


def _forgetful_events(rng: np.random.Generator, acc: Account, day: int, hour: int) -> list[Event]:
    ts = _day_start(day) + timedelta(hours=hour, minutes=int(rng.integers(0, 20)))
    ip, country = acc.ips[0], acc.countries[0]
    events = []
    for _ in range(int(rng.integers(6, 9))):
        events.append(Event(ts, acc.name, ip, country, "failure"))
        ts += timedelta(seconds=int(rng.integers(20, 40)))
    events.append(Event(ts, acc.name, ip, country, "success"))
    return events


# ---------------------------------------------------------------- attacks

def _random_start(rng: np.random.Generator, day: int) -> datetime:
    return _day_start(day) + timedelta(seconds=int(rng.integers(0, 86400 - 1800)))


def _aligned_window_start(rng: np.random.Generator, day: int) -> datetime:
    """Start of a random 10-minute window (so a short attack stays inside it)."""
    return _day_start(day) + timedelta(seconds=600 * int(rng.integers(0, 143)))


def _attacker(rng: np.random.Generator, pool: list[str]) -> tuple[str, str]:
    return str(rng.choice(pool)), str(rng.choice(ATTACKER_COUNTRIES))


def _brute_force(rng, day, pool, accounts) -> list[Event]:
    target = accounts[int(rng.integers(len(accounts)))]
    ip, country = _attacker(rng, pool)
    start = _random_start(rng, day)
    n = int(rng.integers(30, 61))
    offsets = np.sort(rng.integers(0, 480, size=n))
    return [
        Event(start + timedelta(seconds=int(o)), target.name, ip, country, "failure", "brute_force")
        for o in offsets
    ]


def _password_spraying(rng, day, pool, accounts) -> list[Event]:
    """One source, many accounts, a single failure per account: quiet per account."""
    ip, country = _attacker(rng, pool)
    start = _random_start(rng, day)
    n = int(rng.integers(18, 26))
    targets = rng.choice(len(accounts), size=n, replace=False)
    offsets = np.sort(rng.integers(0, 480, size=n))
    return [
        Event(start + timedelta(seconds=int(o)), accounts[int(t)].name, ip, country,
              "failure", "password_spraying")
        for t, o in zip(targets, offsets)
    ]


def _impossible_travel(rng, day, pool, accounts) -> list[Event]:
    target = accounts[int(rng.integers(len(accounts)))]
    w = _aligned_window_start(rng, day)
    home = Event(w + timedelta(seconds=int(rng.integers(0, 120))), target.name,
                 target.ips[0], target.countries[0], "success")
    far_ip, far_country = _attacker(rng, pool)
    far = Event(w + timedelta(seconds=int(rng.integers(240, 540))), target.name,
                far_ip, far_country, "success", "impossible_travel")
    return [home, far]


def _success_after_failures(rng, day, pool, accounts) -> list[Event]:
    target = accounts[int(rng.integers(len(accounts)))]
    ip, country = _attacker(rng, pool)
    if rng.random() < 0.3:  # sometimes the attacker appears from the home country
        country = target.countries[0]
    ts = _aligned_window_start(rng, day) + timedelta(seconds=int(rng.integers(0, 60)))
    events = []
    for _ in range(int(rng.integers(6, 10))):
        events.append(Event(ts, target.name, ip, country, "failure", "success_after_failures"))
        ts += timedelta(seconds=int(rng.integers(8, 25)))
    events.append(Event(ts, target.name, ip, country, "success", "success_after_failures"))
    return events


ATTACK_BUILDERS = {
    "brute_force": _brute_force,
    "password_spraying": _password_spraying,
    "impossible_travel": _impossible_travel,
    "success_after_failures": _success_after_failures,
}


def generate_events(seed: int = SEED) -> list[Event]:
    """Build every event (normal + attacks) in memory, sorted by time."""
    rng = np.random.default_rng(seed)
    pool = _ip_pool()
    accounts = _make_accounts(rng, pool)

    events: list[Event] = []
    for acc in accounts:
        for day in range(1, N_DAYS + 1):
            events.extend(_normal_events(rng, acc, day))
    for idx, day, hour in FORGETFUL_USERS:
        events.extend(_forgetful_events(rng, accounts[idx], day, hour))
    for scenario, days in ATTACK_PLAN.items():
        for day in days:
            events.extend(ATTACK_BUILDERS[scenario](rng, day, pool, accounts))

    events.sort(key=lambda e: e.ts)  # stable sort keeps generation order for ties
    return events


def write_dataset(out_dir: str | Path, seed: int = SEED) -> tuple[Path, Path]:
    """Write events.csv and labels.csv into out_dir and return their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    events = generate_events(seed)

    events_path, labels_path = out / "events.csv", out / "labels.csv"
    with open(events_path, "w", newline="", encoding="utf-8") as ef, \
         open(labels_path, "w", newline="", encoding="utf-8") as lf:
        ew, lw = csv.writer(ef), csv.writer(lf)
        ew.writerow(EVENT_FIELDS)
        lw.writerow(LABEL_FIELDS)
        for i, e in enumerate(events, start=1):
            event_id = f"evt-{i:06d}"
            ew.writerow([event_id, e.ts.strftime("%Y-%m-%dT%H:%M:%SZ"), e.account, e.ip,
                         e.country, e.outcome])
            lw.writerow([event_id, e.scenario, int(e.scenario != "normal")])
    return events_path, labels_path
