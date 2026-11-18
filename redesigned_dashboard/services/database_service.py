from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

# Default Database Path (resolved strictly from file location, never working directory)
SERVICE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SERVICE_DIR.parent.parent
DB_DIR = (PROJECT_ROOT / "data").resolve()
DB_PATH = (DB_DIR / "transactions.db").resolve()


def get_db_path() -> Path:
    """Return the absolute path to the transactions SQLite database."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    return DB_PATH


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Create and return a SQLite database connection with row factory enabled."""
    target_path = Path(db_path).resolve() if db_path else get_db_path()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_database(db_path: Path | str | None = None) -> None:
    """
    Initialize SQLite database schema for real-time transactions and PhonePe statement history.
    Creates or migrates 'realtime_transactions' and 'phonepe_history' tables with strict unique keys.
    """
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.cursor()

            # Check if migration is required for realtime_transactions
            existing_cols = []
            try:
                col_info = cursor.execute("PRAGMA table_info(realtime_transactions)").fetchall()
                existing_cols = [c["name"] for c in col_info]
            except Exception:
                existing_cols = []

            # Recreate table if old schema (lacking 'location' or 'tx_datetime')
            if existing_cols and ("location" not in existing_cols or "tx_datetime" not in existing_cols):
                cursor.execute("DROP TABLE realtime_transactions")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS realtime_transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    reference_id TEXT NOT NULL UNIQUE,
                    amount REAL NOT NULL,
                    transaction_type TEXT NOT NULL,
                    payment_label TEXT NOT NULL,
                    sender_id TEXT NOT NULL,
                    receiver_id TEXT NOT NULL,
                    payee_is_new INTEGER NOT NULL,
                    location TEXT NOT NULL,
                    tx_datetime TEXT NOT NULL,
                    sender_prev_balance REAL NOT NULL,
                    sender_new_balance REAL NOT NULL,
                    step INTEGER NOT NULL,
                    risk_flags TEXT NOT NULL,
                    tx_agent_score REAL,
                    behaviour_agent_score REAL,
                    device_agent_score REAL,
                    network_agent_score REAL,
                    calibrated_probability REAL NOT NULL,
                    fused_risk_score REAL NOT NULL,
                    decision TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

            # Recreate phonepe_history if it does not have unique index on transaction_id
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS phonepe_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    datetime TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    counterparty TEXT NOT NULL,
                    amount REAL NOT NULL,
                    transaction_id TEXT UNIQUE,
                    utr TEXT,
                    account_masked TEXT,
                    decision TEXT,
                    calibrated_probability REAL,
                    created_at TEXT NOT NULL
                )
                """
            )

            # Migration: ensure 'decision' and 'calibrated_probability' columns exist in phonepe_history
            try:
                pp_info = cursor.execute("PRAGMA table_info(phonepe_history)").fetchall()
                pp_cols = [c["name"] for c in pp_info]
                if "decision" not in pp_cols:
                    cursor.execute("ALTER TABLE phonepe_history ADD COLUMN decision TEXT")
                if "calibrated_probability" not in pp_cols:
                    cursor.execute("ALTER TABLE phonepe_history ADD COLUMN calibrated_probability REAL")
            except Exception:
                pass

            # Performance & unique integrity indexes
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON realtime_transactions(timestamp DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tx_ref ON realtime_transactions(reference_id)"
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_pp_txid_unique ON phonepe_history(transaction_id)"
            )
    finally:
        conn.close()


def save_transaction(
    amount: float,
    transaction_type: str,
    payment_label: str,
    sender_id: str,
    receiver_id: str,
    payee_is_new: bool,
    location: str,
    tx_datetime: str,
    sender_prev_balance: float,
    sender_new_balance: float,
    step: int,
    risk_flags: str | list[str],
    calibrated_probability: float,
    fused_risk_score: float,
    decision: str,
    reason_code: str,
    tx_agent_score: float | None = None,
    behaviour_agent_score: float | None = None,
    device_agent_score: float | None = None,
    network_agent_score: float | None = None,
    reference_id: str | None = None,
    timestamp: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Persist evaluated real-time transaction inputs and risk decisions into the database.
    Returns the complete saved record dictionary including its database ID.
    """
    init_database(db_path)
    conn = get_connection(db_path)

    now = datetime.now()
    now_str = timestamp or now.strftime("%Y-%m-%d %H:%M:%S")
    ref = reference_id or f"TX-UPI-{uuid.uuid4().hex[:8].upper()}"

    flags_str = risk_flags if isinstance(risk_flags, str) else ", ".join(risk_flags)

    record = {
        "timestamp": now_str,
        "reference_id": ref,
        "amount": float(amount),
        "transaction_type": str(transaction_type).upper(),
        "payment_label": str(payment_label).strip(),
        "sender_id": str(sender_id).strip(),
        "receiver_id": str(receiver_id).strip(),
        "payee_is_new": 1 if payee_is_new else 0,
        "location": str(location).strip(),
        "tx_datetime": str(tx_datetime).strip(),
        "sender_prev_balance": float(sender_prev_balance),
        "sender_new_balance": float(sender_new_balance),
        "step": int(step),
        "risk_flags": flags_str,
        "tx_agent_score": round(float(tx_agent_score), 4) if tx_agent_score is not None else None,
        "behaviour_agent_score": round(float(behaviour_agent_score), 4) if behaviour_agent_score is not None else None,
        "device_agent_score": round(float(device_agent_score), 4) if device_agent_score is not None else None,
        "network_agent_score": round(float(network_agent_score), 4) if network_agent_score is not None else None,
        "calibrated_probability": round(float(calibrated_probability), 4),
        "fused_risk_score": round(float(fused_risk_score), 2),
        "decision": str(decision).upper(),
        "reason_code": str(reason_code),
        "created_at": now.isoformat(),
    }

    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO realtime_transactions (
                    timestamp, reference_id, amount, transaction_type, payment_label,
                    sender_id, receiver_id, payee_is_new, location, tx_datetime,
                    sender_prev_balance, sender_new_balance, step, risk_flags,
                    tx_agent_score, behaviour_agent_score, device_agent_score,
                    network_agent_score, calibrated_probability, fused_risk_score,
                    decision, reason_code, created_at
                ) VALUES (
                    :timestamp, :reference_id, :amount, :transaction_type, :payment_label,
                    :sender_id, :receiver_id, :payee_is_new, :location, :tx_datetime,
                    :sender_prev_balance, :sender_new_balance, :step, :risk_flags,
                    :tx_agent_score, :behaviour_agent_score, :device_agent_score,
                    :network_agent_score, :calibrated_probability, :fused_risk_score,
                    :decision, :reason_code, :created_at
                )
                """,
                record,
            )
            record["id"] = cursor.lastrowid
    finally:
        conn.close()

    return record


def get_saved_transactions(
    limit: int = 100,
    db_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Fetch persisted real-time transactions from the database ordered by recency.
    Returns a pandas DataFrame.
    """
    init_database(db_path)
    conn = get_connection(db_path)
    try:
        query = "SELECT * FROM realtime_transactions ORDER BY id DESC LIMIT ?"
        df = pd.read_sql_query(query, conn, params=(limit,))
        return df
    finally:
        conn.close()


def save_phonepe_history(
    records: list[dict[str, Any]],
    db_path: Path | str | None = None,
) -> int:
    """
    Store parsed PhonePe transaction statement records in the phonepe_history table.
    Uses transaction_id as the unique key with INSERT OR IGNORE so re-uploads never duplicate rows.
    Returns count of newly inserted rows.
    """
    if not records:
        return 0

    init_database(db_path)
    conn = get_connection(db_path)
    now_iso = datetime.now().isoformat()
    inserted = 0

    try:
        with conn:
            cursor = conn.cursor()
            for r in records:
                # 1. Clean numerical amount safely
                raw_amt = (
                    str(r.get("amount", 0.0))
                    .replace("₹", "")
                    .replace("\u20b9", "")
                    .replace("Rs.", "")
                    .replace("Rs", "")
                    .replace(",", "")
                    .strip()
                )
                try:
                    clean_amt = float(raw_amt)
                    if pd.isna(clean_amt) or clean_amt < 0:
                        clean_amt = 0.0
                except (ValueError, TypeError):
                    clean_amt = 0.0

                dt_val = str(r.get("datetime", "")).strip()
                dir_val = str(r.get("direction", "DEBIT")).strip().upper()
                cp_val = str(r.get("counterparty", "")).strip()
                utr_val = str(r.get("utr", "")).strip()
                acc_val = str(r.get("account_masked", "")).strip()

                # 2. Extract transaction_id as unique key
                tx_id = str(r.get("transaction_id", "")).strip()
                if not tx_id or tx_id == "N/A":
                    tx_id = f"PP_{abs(hash((dt_val, cp_val, clean_amt, utr_val)))}"

                dec_val = r.get("decision") or r.get("Decision")
                prob_val = r.get("calibrated_probability") or r.get("Calibrated Prob")
                try:
                    prob_clean = float(prob_val) if prob_val is not None else None
                except (ValueError, TypeError):
                    prob_clean = None

                cursor.execute(
                    """
                    INSERT OR IGNORE INTO phonepe_history (
                        datetime, direction, counterparty, amount,
                        transaction_id, utr, account_masked, decision, calibrated_probability, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dt_val,
                        dir_val,
                        cp_val,
                        clean_amt,
                        tx_id,
                        utr_val,
                        acc_val,
                        str(dec_val).upper() if dec_val else None,
                        prob_clean,
                        now_iso,
                    ),
                )
                if cursor.rowcount > 0:
                    inserted += cursor.rowcount
            conn.commit()
    finally:
        conn.close()

    return inserted


def get_phonepe_history(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Retrieve all parsed PhonePe statement records from SQLite."""
    init_database(db_path)
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        rows = cursor.execute("SELECT * FROM phonepe_history ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_known_counterparties(db_path: Path | str | None = None) -> list[str]:
    """
    Return distinct list of known counterparties/payees across PhonePe history
    and prior real-time transactions.
    """
    init_database(db_path)
    conn = get_connection(db_path)
    counterparties: set[str] = set()

    try:
        cursor = conn.cursor()
        # 1. From PhonePe history
        try:
            pp_rows = cursor.execute(
                "SELECT DISTINCT counterparty FROM phonepe_history WHERE counterparty IS NOT NULL AND counterparty != ''"
            ).fetchall()
            for r in pp_rows:
                name = str(r[0]).strip()
                if name:
                    counterparties.add(name)
        except Exception:
            pass

        # 2. From Realtime transactions
        try:
            rt_rows = cursor.execute(
                "SELECT DISTINCT receiver_id FROM realtime_transactions WHERE receiver_id IS NOT NULL AND receiver_id != ''"
            ).fetchall()
            for r in rt_rows:
                name = str(r[0]).strip()
                if name:
                    counterparties.add(name)
        except Exception:
            pass
    finally:
        conn.close()

    return sorted(list(counterparties))


def is_payee_new(receiver_id: str, db_path: Path | str | None = None) -> bool:
    """Return True if the recipient has never been transacted with previously in statement or real-time history."""
    clean_receiver = str(receiver_id).strip().lower()
    if not clean_receiver:
        return True

    known = [p.lower() for p in get_known_counterparties(db_path)]
    return clean_receiver not in known


def get_user_usual_city(db_path: Path | str | None = None, default: str = "Bengaluru") -> str:
    """
    Return the user's most frequent location in saved transactions.
    Returns default city ('Bengaluru') if no history exists.
    """
    init_database(db_path)
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        row = cursor.execute(
            """
            SELECT location, COUNT(*) as cnt
            FROM realtime_transactions
            WHERE location IS NOT NULL AND location != '' AND location != 'Other'
            GROUP BY location
            ORDER BY cnt DESC
            LIMIT 1
            """
        ).fetchone()
        if row and row[0]:
            return str(row[0])
        return default
    finally:
        conn.close()


def get_database_stats(db_path: Path | str | None = None) -> dict[str, Any]:
    """Retrieve aggregate telemetry and volume statistics from the database."""
    init_database(db_path)
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        total_count = cursor.execute("SELECT COUNT(*) FROM realtime_transactions").fetchone()[0]
        normal_count = cursor.execute("SELECT COUNT(*) FROM realtime_transactions WHERE decision = 'NORMAL'").fetchone()[0]
        review_count = cursor.execute("SELECT COUNT(*) FROM realtime_transactions WHERE decision = 'REVIEW'").fetchone()[0]
        block_count = cursor.execute("SELECT COUNT(*) FROM realtime_transactions WHERE decision = 'BLOCK'").fetchone()[0]
        total_volume = cursor.execute("SELECT COALESCE(SUM(amount), 0.0) FROM realtime_transactions").fetchone()[0]

        pp_count = cursor.execute("SELECT COUNT(*) FROM phonepe_history").fetchone()[0]

        return {
            "total_transactions": total_count,
            "normal_count": normal_count,
            "review_count": review_count,
            "block_count": block_count,
            "total_volume_inr": float(total_volume),
            "phonepe_statement_count": pp_count,
        }
    finally:
        conn.close()


def clear_database_records(db_path: Path | str | None = None) -> int:
    """Delete all records from the realtime_transactions table."""
    init_database(db_path)
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute("DELETE FROM realtime_transactions")
            deleted_rows = cursor.rowcount
            return deleted_rows
    finally:
        conn.close()


def clear_phonepe_history(db_path: Path | str | None = None) -> int:
    """Delete all records from the phonepe_history table."""
    init_database(db_path)
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute("DELETE FROM phonepe_history")
            deleted_rows = cursor.rowcount
            return deleted_rows
    finally:
        conn.close()


def update_phonepe_history_scores(
    scored_records: list[dict[str, Any]],
    db_path: Path | str | None = None,
) -> int:
    """
    Update decision and calibrated_probability for previously saved statement transactions in phonepe_history.
    Matches records by transaction_id.
    """
    if not scored_records:
        return 0
    init_database(db_path)
    conn = get_connection(db_path)
    updated = 0
    try:
        with conn:
            cursor = conn.cursor()
            for r in scored_records:
                tx_id = str(r.get("transaction_id") or r.get("Transaction ID", "")).strip()
                if not tx_id:
                    continue
                decision = str(r.get("decision") or r.get("Decision", "")).strip().upper()
                prob = r.get("calibrated_probability") or r.get("Calibrated Prob")
                try:
                    prob_clean = round(float(prob), 4) if prob is not None else None
                except (ValueError, TypeError):
                    prob_clean = None

                cursor.execute(
                    """
                    UPDATE phonepe_history
                    SET decision = ?, calibrated_probability = ?
                    WHERE transaction_id = ?
                    """,
                    (decision if decision else None, prob_clean, tx_id),
                )
                if cursor.rowcount > 0:
                    updated += cursor.rowcount
            conn.commit()
    finally:
        conn.close()
    return updated


def get_network_transactions(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """
    Retrieve unified transaction records from phonepe_history and realtime_transactions
    to construct the relational transaction network graph.
    """
    init_database(db_path)
    conn = get_connection(db_path)
    records: list[dict[str, Any]] = []
    try:
        cursor = conn.cursor()
        # 1. From PhonePe statement history
        pp_rows = cursor.execute(
            """
            SELECT datetime, direction, counterparty, amount, transaction_id, decision, calibrated_probability
            FROM phonepe_history
            WHERE counterparty IS NOT NULL AND counterparty != ''
            """
        ).fetchall()
        for r in pp_rows:
            records.append({
                "source": "PhonePe Statement",
                "datetime": r["datetime"],
                "counterparty": str(r["counterparty"]).strip(),
                "direction": str(r["direction"]).strip().upper(),
                "amount": float(r["amount"]),
                "transaction_id": str(r["transaction_id"]),
                "decision": str(r["decision"]).upper() if r["decision"] else "NORMAL",
                "calibrated_probability": float(r["calibrated_probability"]) if r["calibrated_probability"] is not None else 0.0,
            })

        # 2. From real-time transactions
        rt_rows = cursor.execute(
            """
            SELECT timestamp, transaction_type, receiver_id, amount, reference_id, decision, calibrated_probability
            FROM realtime_transactions
            WHERE receiver_id IS NOT NULL AND receiver_id != ''
            """
        ).fetchall()
        for r in rt_rows:
            records.append({
                "source": "Real-Time Entry",
                "datetime": r["timestamp"],
                "counterparty": str(r["receiver_id"]).strip(),
                "direction": "CREDIT" if str(r["transaction_type"]).upper() == "CASH_IN" else "DEBIT",
                "amount": float(r["amount"]),
                "transaction_id": str(r["reference_id"]),
                "decision": str(r["decision"]).upper() if r["decision"] else "NORMAL",
                "calibrated_probability": float(r["calibrated_probability"]) if r["calibrated_probability"] is not None else 0.0,
            })
    finally:
        conn.close()
    return records
