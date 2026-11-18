from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
import pytest

from redesigned_dashboard.components.realtime_processor import (
    convert_am_pm_to_datetime,
    derive_step_from_history,
)
from redesigned_dashboard.services.database_service import (
    clear_database_records,
    clear_phonepe_history,
    get_connection,
    get_database_stats,
    get_known_counterparties,
    get_phonepe_history,
    get_saved_transactions,
    get_user_usual_city,
    init_database,
    is_payee_new,
    save_phonepe_history,
    save_transaction,
)


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Fixture providing an isolated temporary SQLite database path."""
    return tmp_path / "test_transactions.db"


def test_init_database_creates_tables(temp_db: Path):
    init_database(temp_db)
    assert temp_db.exists()

    conn = get_connection(temp_db)
    cursor = conn.cursor()
    tables = cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('realtime_transactions', 'phonepe_history')"
    ).fetchall()
    conn.close()

    names = {t["name"] for t in tables}
    assert "realtime_transactions" in names
    assert "phonepe_history" in names


def test_save_and_retrieve_transaction_with_new_schema(temp_db: Path):
    rec = save_transaction(
        amount=85.0,
        transaction_type="PAYMENT",
        payment_label="Pay a shop / merchant",
        sender_id="User_Primary_6492",
        receiver_id="Cafe_Coffee_Day",
        payee_is_new=False,
        location="Bengaluru",
        tx_datetime="2026-11-12T19:30:00",
        sender_prev_balance=12500.0,
        sender_new_balance=12415.0,
        step=5,
        risk_flags=["Known payee", "Normal velocity"],
        calibrated_probability=0.0001,
        fused_risk_score=0.01,
        decision="NORMAL",
        reason_code="LOW_FRAUD_RISK",
        tx_agent_score=0.03,
        behaviour_agent_score=0.02,
        device_agent_score=0.04,
        network_agent_score=0.02,
        db_path=temp_db,
    )

    assert rec["id"] is not None
    assert rec["amount"] == 85.0
    assert rec["transaction_type"] == "PAYMENT"
    assert rec["payment_label"] == "Pay a shop / merchant"
    assert rec["payee_is_new"] == 0
    assert rec["location"] == "Bengaluru"
    assert rec["tx_datetime"] == "2026-11-12T19:30:00"
    assert "Known payee" in rec["risk_flags"]
    assert rec["decision"] == "NORMAL"

    df = get_saved_transactions(db_path=temp_db)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["amount"] == 85.0
    assert row["payment_label"] == "Pay a shop / merchant"
    assert row["location"] == "Bengaluru"
    assert row["payee_is_new"] == 0
    assert row["tx_datetime"] == "2026-11-12T19:30:00"


def test_phonepe_history_persistence_and_known_payees(temp_db: Path):
    statement_rows = [
        {
            "datetime": "Aug 27, 2026 08:04 PM",
            "direction": "CREDIT",
            "counterparty": "O PAYEE1",
            "amount": 70.0,
            "transaction_id": "T9900000000000000000001",
            "utr": "900000000001",
            "account_masked": "XXXXXXXXX00000",
        },
        {
            "datetime": "Aug 28, 2026 10:15 AM",
            "direction": "DEBIT",
            "counterparty": "Uber India",
            "amount": 1250.0,
            "transaction_id": "T9900000000000000000002",
            "utr": "900000000002",
            "account_masked": "XXXXXXXXX00000",
        },
    ]

    saved_count = save_phonepe_history(statement_rows, db_path=temp_db)
    assert saved_count == 2

    history = get_phonepe_history(db_path=temp_db)
    assert len(history) == 2
    assert history[0]["counterparty"] == "O PAYEE1"
    assert history[1]["counterparty"] == "Uber India"

    # Known counterparties should include O PAYEE1 and Uber India
    known = get_known_counterparties(db_path=temp_db)
    assert "O PAYEE1" in known
    assert "Uber India" in known

    # Payee new check
    assert is_payee_new("Uber India", db_path=temp_db) is False
    assert is_payee_new("Unknown_Hacker_VPA", db_path=temp_db) is True


def test_am_pm_to_datetime_conversion():
    d = date(2026, 11, 12)

    # 1. 7:30 PM -> 19:30
    dt_730pm = convert_am_pm_to_datetime(d, 7, "30", "PM")
    assert dt_730pm.hour == 19
    assert dt_730pm.minute == 30
    assert dt_730pm.day == 12

    # 2. 3:10 AM -> 03:10
    dt_310am = convert_am_pm_to_datetime(d, 3, "10", "AM")
    assert dt_310am.hour == 3
    assert dt_310am.minute == 10

    # 3. 12:00 AM (Midnight) -> 00:00
    dt_midnight = convert_am_pm_to_datetime(d, 12, "00", "AM")
    assert dt_midnight.hour == 0
    assert dt_midnight.minute == 0

    # 4. 12:00 PM (Noon) -> 12:00
    dt_noon = convert_am_pm_to_datetime(d, 12, "00", "PM")
    assert dt_noon.hour == 12
    assert dt_noon.minute == 0

    # 5. 11:45 PM -> 23:45
    dt_1145pm = convert_am_pm_to_datetime(d, 11, 45, "PM")
    assert dt_1145pm.hour == 23
    assert dt_1145pm.minute == 45

    # 6. Invalid parameters raise ValueError
    with pytest.raises(ValueError, match="Hour"):
        convert_am_pm_to_datetime(d, 13, 0, "PM")
    with pytest.raises(ValueError, match="Hour"):
        convert_am_pm_to_datetime(d, 0, 0, "AM")
    with pytest.raises(ValueError, match="Minute"):
        convert_am_pm_to_datetime(d, 5, 60, "AM")
    with pytest.raises(ValueError, match="AM/PM"):
        convert_am_pm_to_datetime(d, 5, 30, "NOON")


def test_derive_step_from_history():
    history = [
        {"datetime": "Aug 27, 2026 08:00 AM", "amount": 100.0},
        {"datetime": "Aug 27, 2026 12:00 PM", "amount": 200.0},
    ]

    # Exactly 10 hours after 8:00 AM
    tx_dt = datetime(2026, 8, 27, 18, 0, 0)
    step = derive_step_from_history(tx_dt, history)
    assert step == 10

    # 26 hours after (next day 10:00 AM)
    tx_dt_next = datetime(2026, 8, 28, 10, 0, 0)
    step_next = derive_step_from_history(tx_dt_next, history)
    assert step_next == 26

    # Empty history returns 0
    assert derive_step_from_history(tx_dt, []) == 0


def test_user_usual_city_and_stats(temp_db: Path):
    # Default city when no rows
    assert get_user_usual_city(db_path=temp_db) == "Bengaluru"

    # Save 2 transactions in Mumbai and 1 in Bengaluru
    save_transaction(
        amount=100.0,
        transaction_type="PAYMENT",
        payment_label="Pay a shop / merchant",
        sender_id="User_1",
        receiver_id="Shop_1",
        payee_is_new=False,
        location="Mumbai",
        tx_datetime="2026-11-12T10:00:00",
        sender_prev_balance=5000.0,
        sender_new_balance=4900.0,
        step=1,
        risk_flags="None",
        calibrated_probability=0.0001,
        fused_risk_score=0.01,
        decision="NORMAL",
        reason_code="LOW_FRAUD_RISK",
        db_path=temp_db,
    )
    save_transaction(
        amount=200.0,
        transaction_type="PAYMENT",
        payment_label="Pay a shop / merchant",
        sender_id="User_1",
        receiver_id="Shop_2",
        payee_is_new=False,
        location="Mumbai",
        tx_datetime="2026-11-12T11:00:00",
        sender_prev_balance=4900.0,
        sender_new_balance=4700.0,
        step=2,
        risk_flags="None",
        calibrated_probability=0.0001,
        fused_risk_score=0.01,
        decision="NORMAL",
        reason_code="LOW_FRAUD_RISK",
        db_path=temp_db,
    )
    save_transaction(
        amount=300.0,
        transaction_type="PAYMENT",
        payment_label="Pay a shop / merchant",
        sender_id="User_1",
        receiver_id="Shop_3",
        payee_is_new=True,
        location="Bengaluru",
        tx_datetime="2026-11-12T12:00:00",
        sender_prev_balance=4700.0,
        sender_new_balance=4400.0,
        step=3,
        risk_flags="New payee",
        calibrated_probability=0.0001,
        fused_risk_score=0.01,
        decision="NORMAL",
        reason_code="LOW_FRAUD_RISK",
        db_path=temp_db,
    )

    # Usual city should now be Mumbai
    assert get_user_usual_city(db_path=temp_db) == "Mumbai"

    stats = get_database_stats(db_path=temp_db)
    assert stats["total_transactions"] == 3
    assert stats["total_volume_inr"] == 600.0
