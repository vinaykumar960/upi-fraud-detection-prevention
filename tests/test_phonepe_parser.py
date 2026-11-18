from __future__ import annotations

import io
import pytest
from datetime import datetime


SAMPLE_CREDIT_BLOCK = """
Aug 27, 2026
Received from O PAYEE1
08:04 PM
Transaction ID T9900000000000000000001
UTR No. 900000000001
Credited to XXXXXXXXX00000
CREDIT
₹70
"""

SAMPLE_DEBIT_BLOCK = """
Sep 05, 2026
Paid to Uber India
11:23 AM
Transaction ID T9900000000000000000002
UTR No. 900000000002
Debited from XXXXXXXXX00000
DEBIT
₹1,250
"""

SAMPLE_MASKED_BLOCK = """
Oct 14, 2026
Paid to ******0534
02:15 PM
Transaction ID T9900000000000000000003
UTR No. 900000000003
Debited from XXXXXXXXX00000
DEBIT
₹500.50
"""

SAMPLE_MULTI_PAGE_TEXT = """
Transaction Statement for 9876543210
Date Transaction Details Type Amount
Aug 27, 2026
Received from O PAYEE1
08:04 PM
Transaction ID T9900000000000000000001
UTR No. 900000000001
Credited to XXXXXXXXX00000
CREDIT
₹70

Page 1 of 374 • This is a system generated statement and does not require physical signature.

Date Transaction Details Type Amount
Sep 05, 2026
Paid to Uber India
11:23 AM
Transaction ID T9900000000000000000002
UTR No. 900000000002
Debited from XXXXXXXXX00000
DEBIT
₹1,250

Page 2 of 374 • This is a system generated statement and does not require physical signature.
"""


def test_credit_parsing():
    from redesigned_dashboard.components.phonepe_processor import parse_phonepe_text_content
    records, failed = parse_phonepe_text_content(SAMPLE_CREDIT_BLOCK)
    assert len(records) == 1
    assert failed == 0
    rec = records[0]
    assert rec["direction"] == "CREDIT"
    assert rec["counterparty"] == "O PAYEE1"
    assert rec["amount"] == 70.0
    assert rec["transaction_id"] == "T9900000000000000000001"
    assert rec["utr"] == "900000000001"
    assert "00000" in rec["account_masked"]


def test_debit_with_comma_amount():
    from redesigned_dashboard.components.phonepe_processor import parse_phonepe_text_content
    records, failed = parse_phonepe_text_content(SAMPLE_DEBIT_BLOCK)
    assert len(records) == 1
    assert failed == 0
    rec = records[0]
    assert rec["direction"] == "DEBIT"
    assert rec["counterparty"] == "Uber India"
    assert rec["amount"] == 1250.0
    assert rec["transaction_id"] == "T9900000000000000000002"
    assert rec["utr"] == "900000000002"


def test_masked_counterparty():
    from redesigned_dashboard.components.phonepe_processor import parse_phonepe_text_content
    records, failed = parse_phonepe_text_content(SAMPLE_MASKED_BLOCK)
    assert len(records) == 1
    assert failed == 0
    rec = records[0]
    assert rec["direction"] == "DEBIT"
    assert rec["counterparty"] == "******0534"
    assert rec["amount"] == 500.50
    assert rec["transaction_id"] == "T9900000000000000000003"


def test_header_footer_exclusion_and_multi_page():
    from redesigned_dashboard.components.phonepe_processor import parse_phonepe_text_content
    records, failed = parse_phonepe_text_content(SAMPLE_MULTI_PAGE_TEXT)
    assert len(records) == 2
    assert failed == 0
    assert records[0]["amount"] == 70.0
    assert records[1]["amount"] == 1250.0


def test_adapt_and_score():
    from redesigned_dashboard.components.phonepe_processor import (
        parse_phonepe_text_content,
        adapt_phonepe_to_pipeline,
        score_phonepe_adapted_records,
    )
    records, failed = parse_phonepe_text_content(SAMPLE_MULTI_PAGE_TEXT)
    adapted, defaults_meta = adapt_phonepe_to_pipeline(records)
    assert len(adapted) == 2
    assert "oldbalanceOrg" in defaults_meta or "sender_prev_balance" in defaults_meta
    assert adapted[0]["device_type"] == "Mobile"
    assert adapted[0]["is_new_device"] is False

    # Check scoring
    scored = score_phonepe_adapted_records(adapted)
    assert len(scored) == 2
    for s in scored:
        assert "Fused Risk (0-100)" in s
        assert "Calibrated Prob" in s
        assert 0.0 <= s["Calibrated Prob"] <= 1.0
        assert s["Fused Risk (0-100)"] == round(s["Calibrated Prob"] * 100.0, 2)
        assert 0.0 <= s["Fused Risk (0-100)"] <= 100.0
        assert s["Decision"] in ["NORMAL", "REVIEW", "BLOCK"]
        assert "Tx Agent" in s
        assert "Behaviour Agent" in s
        assert "Device Agent" in s
        assert "Network Agent" in s


def test_pdf_parsing_in_memory():
    import fitz
    from redesigned_dashboard.components.phonepe_processor import parse_phonepe_pdf

    # Create a 2-page PDF in-memory with fitz
    doc = fitz.open()
    
    # Page 1
    p1 = doc.new_page()
    p1.insert_text((50, 50), SAMPLE_MULTI_PAGE_TEXT[:len(SAMPLE_MULTI_PAGE_TEXT)//2])
    
    # Page 2
    p2 = doc.new_page()
    p2.insert_text((50, 50), SAMPLE_MULTI_PAGE_TEXT[len(SAMPLE_MULTI_PAGE_TEXT)//2:])
    
    pdf_bytes = doc.tobytes()
    doc.close()

    records, failed, total_pages = parse_phonepe_pdf(pdf_bytes)
    assert total_pages == 2
    assert isinstance(records, list)


SAMPLE_PHONEPE_CSV_WITH_JUNK_ROWS = """Transaction Statement for +91 9876543210
Duration: 01 Aug 2026 to 31 Aug 2026

Date, Time, Transaction Details, Transaction ID, UTR, Transaction Type, Credit/debit to, Amount
"Aug 27, 2026", 08:04 PM, Received from O PAYEE1, T9900000000000000000001, 900000000001, CREDIT, Credited to XXXXXXXXX00000, ₹70
"Aug 28, 2026", 10:15 AM, Paid to Uber India, T9900000000000000000004, 8.07E+11, DEBIT, Debited from XXXXXXXXX00000, "₹1,250"
"Aug 29, 2026", 04:30 PM, Paid to ******0534, T9900000000000000000005, 900000000004, DEBIT, Debited from XXXXXXXXX00000, ₹500.50
"""


def test_phonepe_csv_with_3_junk_rows():
    from redesigned_dashboard.components.phonepe_processor import parse_phonepe_csv

    csv_bytes = SAMPLE_PHONEPE_CSV_WITH_JUNK_ROWS.encode("utf-8")
    records, failed = parse_phonepe_csv(csv_bytes)

    assert failed == 0
    assert len(records) == 3

    # 1. Date + Time combined into datetime
    assert records[0]["datetime"] == "Aug 27, 2026 08:04 PM"
    assert records[1]["datetime"] == "Aug 28, 2026 10:15 AM"
    assert records[2]["datetime"] == "Aug 29, 2026 04:30 PM"

    # 2. Amount converted to float (stripped ₹ and comma)
    assert records[0]["amount"] == 70.0
    assert isinstance(records[0]["amount"], float)
    assert records[1]["amount"] == 1250.0
    assert isinstance(records[1]["amount"], float)
    assert records[2]["amount"] == 500.50
    assert isinstance(records[2]["amount"], float)

    # 3. Transaction ID used as key, not UTR (handles scientific notation 8.07E+11)
    assert records[1]["transaction_id"] == "T9900000000000000000004"
    assert records[1]["utr"] == "8.07E+11"

    # 4. Counterparty and direction properly normalized
    assert records[0]["direction"] == "CREDIT"
    assert records[0]["counterparty"] == "O PAYEE1"
    assert records[1]["direction"] == "DEBIT"
    assert records[1]["counterparty"] == "Uber India"
    assert records[2]["direction"] == "DEBIT"
    assert records[2]["counterparty"] == "******0534"

    # 5. Phone number from title row (+91 9876543210) is not copied anywhere
    for r in records:
        for val in r.values():
            assert "9876543210" not in str(val)

    # 6. Matches exact normalized columns as PDF parser
    expected_cols = {"datetime", "direction", "counterparty", "amount", "transaction_id", "utr", "account_masked"}
    for r in records:
        assert set(r.keys()) == expected_cols


SAMPLE_PHONEPE_CSV_WITH_BLANK_AMOUNT = """Transaction Statement for +91 9876543210
Duration: 01 Aug 2026 to 31 Aug 2026

Date, Time, Transaction Details, Transaction ID, UTR, Transaction Type, Credit/debit to, Amount
"Aug 27, 2026", 08:04 PM, Received from O PAYEE1, T9900000000000000000001, 900000000001, CREDIT, Credited to XXXXXXXXX00000, ₹70
"Aug 28, 2026", 10:15 AM, Paid to Uber India, T9900000000000000000004, 8.07E+11, DEBIT, Debited from XXXXXXXXX00000, ""
"Aug 29, 2026", 04:30 PM, Paid to ******0534, T9900000000000000000005, 900000000004, DEBIT, Debited from XXXXXXXXX00000, ₹500.50
"""


def test_csv_with_blank_amount_dropped_and_adapted():
    from redesigned_dashboard.components.phonepe_processor import (
        parse_phonepe_csv,
        adapt_phonepe_to_pipeline,
        validate_adapted_records,
        score_phonepe_adapted_records,
    )

    csv_bytes = SAMPLE_PHONEPE_CSV_WITH_BLANK_AMOUNT.encode("utf-8")
    records, failed = parse_phonepe_csv(csv_bytes)
    assert len(records) == 3

    # Adapt records
    adapted_records, defaults_meta = adapt_phonepe_to_pipeline(records)

    # 1. Blank amount row must be dropped and reported in meta count
    assert defaults_meta["dropped_amount_count"] == 1
    assert len(adapted_records) == 2

    # 2. Step must be integer (hours since first tx, >= 0, never NaN)
    for rec in adapted_records:
        assert isinstance(rec["step"], (int, np.integer) if "np" in globals() else int)
        assert rec["step"] >= 0

    # 3. Type must be strictly in allowed PaySim types:
    valid_types = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
    assert adapted_records[0]["type"] == "CASH_IN"   # CREDIT -> CASH_IN
    assert adapted_records[1]["type"] == "TRANSFER"  # Masked counterparty ******0534 -> TRANSFER
    for rec in adapted_records:
        assert rec["type"] in valid_types
        assert rec["amount"] > 0

    # 4. Final pre-scoring validation check must pass without raising ValueError
    validate_adapted_records(adapted_records)

    # 5. Full scoring pipeline must succeed without "ValueError: Transaction feature generation produced NaN values"
    scored = score_phonepe_adapted_records(adapted_records)
    assert len(scored) == 2
    for s in scored:
        assert s["Decision"] in ["NORMAL", "REVIEW", "BLOCK"]
        assert 0.0 <= s["Fused Risk (0-100)"] <= 100.0
        assert "Calibrated Prob" in s
        assert 0.0 <= s["Calibrated Prob"] <= 1.0


def test_probability_0_2_shows_as_20_and_maps_to_block(monkeypatch):
    """
    Verify:
    1. Calibrated probability 0.2 shows as 20.00 on the 0-100 scale (with 2 decimals).
    2. Raw calibrated probability shows as 0.2000 (with 4 decimals).
    3. Decision policy maps probability 0.2 to BLOCK (since 0.2 >= 0.1520 block threshold).
    4. Scoring pipeline records correctly output Calibrated Prob = 0.2000, Fused Risk = 20.00, and Decision = BLOCK.
    """
    from redesigned_dashboard.components.phonepe_processor import score_phonepe_adapted_records
    from redesigned_dashboard.services.decision_service import evaluate_decision
    from src.decision.decision_engine import DecisionState

    prob = 0.2
    fused_score = round(prob * 100.0, 2)
    prob_4d = round(prob, 4)

    assert fused_score == 20.00
    assert prob_4d == 0.2000

    decision_res = evaluate_decision(prob)
    assert decision_res.decision == DecisionState.BLOCK
    assert decision_res.decision.value == "BLOCK"
    assert decision_res.block_threshold == 0.1520
    assert prob >= decision_res.block_threshold

    # End-to-end check in score_phonepe_adapted_records
    monkeypatch.setattr(
        "redesigned_dashboard.components.phonepe_processor.run_fusion_and_calibration",
        lambda **kwargs: {
            "status": "Completed",
            "is_fused": True,
            "raw_fusion_risk": 0.85,
            "calibrated_probability": 0.2,
        },
    )

    sample_adapted = [{
        "original_datetime": "Aug 27, 2026 08:04 PM",
        "original_counterparty": "Suspicious Mule",
        "original_direction": "DEBIT",
        "original_amount": 50000.0,
        "transaction_id": "T1234567890",
        "utr": "900000000001",
        "account_masked": "XXXXXXXXX00000",
        "amount": 50000.0,
        "type": "TRANSFER",
        "step": 10,
        "sender_id": "User_Account",
        "receiver_id": "CP_Mule",
        "sender_prev_balance": 50000.0,
        "sender_new_balance": 0.0,
        "receiver_prev_balance": 0.0,
        "receiver_new_balance": 50000.0,
        "num_recent_tx": 3,
        "tx_last_10m": 1,
        "tx_last_hour": 2,
        "avg_tx_amount": 10000.0,
        "recent_transactions": [],
        "connected_accounts": 5,
        "prev_tx_pair": 0,
        "suspicious_account_flag": True,
        "device_type": "Mobile",
        "is_new_device": False,
        "device_changed": False,
        "ip_changed": False,
        "location_changed": False,
    }]

    scored = score_phonepe_adapted_records(sample_adapted)
    assert len(scored) == 1
    row = scored[0]

    assert row["Calibrated Prob"] == 0.2000
    assert row["Fused Risk (0-100)"] == 20.00
    assert row["Decision"] == "BLOCK"


def test_phonepe_statement_persists_to_history_db(tmp_path):
    """
    Verify:
    1. Parsing a statement and calling save_phonepe_history() writes rows to phonepe_history table.
    2. Assert the row count in phonepe_history matches the parsed transaction count.
    3. Re-uploading the same statement does not duplicate rows (INSERT OR IGNORE with unique transaction_id).
    """
    import sqlite3
    from redesigned_dashboard.components.phonepe_processor import parse_phonepe_text_content
    from redesigned_dashboard.services.database_service import (
        get_phonepe_history,
        init_database,
        save_phonepe_history,
    )

    db_path = tmp_path / "test_phonepe_history.db"
    init_database(db_path)

    # 1. Parse sample multi-page statement text
    records, failed = parse_phonepe_text_content(SAMPLE_MULTI_PAGE_TEXT)
    assert len(records) == 2
    assert failed == 0

    # 2. Save parsed records into phonepe_history
    saved_count = save_phonepe_history(records, db_path=db_path)
    assert saved_count == 2

    # 3. Assert row count in SQLite database
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    count = cursor.execute("SELECT COUNT(*) FROM phonepe_history").fetchone()[0]
    conn.close()
    assert count == 2

    # 4. Verify retrieved records
    history = get_phonepe_history(db_path=db_path)
    assert len(history) == 2
    assert history[0]["counterparty"] == "O PAYEE1"
    assert history[0]["amount"] == 70.0
    assert history[1]["counterparty"] == "Uber India"
    assert history[1]["amount"] == 1250.0

    # 5. Re-upload / re-save: must NOT duplicate rows
    re_saved_count = save_phonepe_history(records, db_path=db_path)
    assert re_saved_count == 0  # 0 new rows inserted because transaction_ids already exist

    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    count_after_reupload = cursor.execute("SELECT COUNT(*) FROM phonepe_history").fetchone()[0]
    conn.close()
    assert count_after_reupload == 2



