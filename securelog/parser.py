import csv
import ipaddress
from datetime import datetime

REQUIRED = ["event_id", "timestamp_utc", "account", "source_ip", "country", "outcome"]


def check_row(row):
    """بترجّع None لو السطر سليم، أو رسالة الخطأ لو في مشكلة."""
    # 1) ما في حقل فاضي
    for name in REQUIRED:
        if row[name].strip() == "":
            return f"حقل فاضي: {name}"

    # 2) الوقت صحيح
    try:
        datetime.fromisoformat(row["timestamp_utc"])
    except ValueError:
        return "وقت غير صحيح"

    # 3) الـ IP صحيح
    try:
        ipaddress.ip_address(row["source_ip"])
    except ValueError:
        return "IP غير صحيح"

    # 4) الدولة حرفين كبار
    country = row["country"]
    if len(country) != 2 or not country.isupper():
        return "دولة غير صحيحة"

    # 5) النتيجة إما success أو failure
    if row["outcome"] not in ("success", "failure"):
        return "نتيجة غير صحيحة"

    return None


def parse_events(path):
    good_rows = []
    bad_rows = []
    seen_ids = set()

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for line_number, row in enumerate(reader, start=2):  # السطر 1 هو العنوان
            error = check_row(row)
            if error is None and row["event_id"] in seen_ids:
                error = "event_id مكرر"
            if error:
                bad_rows.append((line_number, error))
                continue  # كمّل ما توقف
            seen_ids.add(row["event_id"])
            good_rows.append(row)

    return good_rows, bad_rows