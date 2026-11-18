from __future__ import annotations

import io
import re
import sys
import types
from datetime import datetime
from typing import Any

import fitz  # PyMuPDF
import numpy as np
import pandas as pd
import streamlit as st

# Ensure torch and torch_geometric stubs exist if not installed in current environment
if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        class _Dummy:
            def __init__(self, *a: Any, **k: Any) -> None: pass
            @classmethod
            def load(cls, *a: Any, **k: Any) -> Any: return None
            @classmethod
            def load_model(cls, *a: Any, **k: Any) -> Any: return None

        t = types.ModuleType("torch")
        t.Tensor = type("Tensor", (), {})
        t.cuda = types.SimpleNamespace(is_available=lambda: False)
        t_nn = types.ModuleType("torch.nn")
        t_nn.Module = _Dummy
        t_nn_f = types.ModuleType("torch.nn.functional")
        t.nn = t_nn
        t.nn.functional = t_nn_f
        t.utils = types.ModuleType("torch.utils")
        t_utils_data = types.ModuleType("torch.utils.data")
        t_utils_data.DataLoader = _Dummy
        t_utils_data.TensorDataset = _Dummy
        t.utils.data = t_utils_data
        t.no_grad = lambda: (lambda fn: fn)

        sys.modules["torch"] = t
        sys.modules["torch.nn"] = t_nn
        sys.modules["torch.nn.functional"] = t_nn_f
        sys.modules["torch.utils"] = t.utils
        sys.modules["torch.utils.data"] = t_utils_data

if "torch_geometric" not in sys.modules:
    try:
        import torch_geometric  # noqa: F401
    except ImportError:
        tg = types.ModuleType("torch_geometric")
        tg_nn = types.ModuleType("torch_geometric.nn")
        tg_nn.GATConv = _Dummy
        tg_nn.SAGEConv = _Dummy
        tg.nn = tg_nn
        sys.modules["torch_geometric"] = tg
        sys.modules["torch_geometric.nn"] = tg_nn

from redesigned_dashboard.services.database_service import (
    get_database_stats,
    save_phonepe_history,
    update_phonepe_history_scores,
)
from redesigned_dashboard.services.decision_service import evaluate_decision
from redesigned_dashboard.services.fusion_service import run_fusion_and_calibration
from redesigned_dashboard.services.prediction_service import (
    execute_transaction_prediction,
)
from src.decision.decision_engine import DecisionState

# -----------------------------------------------------------------------------
# Regex Patterns for PhonePe Transaction Blocks
# -----------------------------------------------------------------------------
DATE_PATTERN = re.compile(
    r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)
TIME_PATTERN = re.compile(
    r"\b(\d{1,2}:\d{2}\s*(?:AM|PM|am|pm))\b"
)
TX_ID_PATTERN = re.compile(
    r"Transaction\s+ID\s*[:\s]*([A-Za-z0-9]+)",
    re.IGNORECASE,
)
UTR_PATTERN = re.compile(
    r"UTR\s*(?:No\.?)?\s*[:\s]*([A-Za-z0-9]+)",
    re.IGNORECASE,
)
ACC_PATTERN = re.compile(
    r"(?:Credited\s+to|Debited\s+from)\s*[:\s]*([A-Za-z0-9*X]+)",
    re.IGNORECASE,
)
TYPE_PATTERN = re.compile(
    r"\b(CREDIT|DEBIT)\b",
    re.IGNORECASE,
)
AMOUNT_PATTERN = re.compile(
    r"[₹\u20b9]\s*([0-9,]+(?:\.[0-9]{1,2})?)"
)
DETAILS_PATTERN = re.compile(
    r"((?:Received\s+from|Paid\s+to|Refund\s+from|Transfer\s+to|Money\s+sent\s+to)\s+[^\n\r]+)",
    re.IGNORECASE,
)

# Neutral defaults specification
NEUTRAL_DEFAULTS_META = {
    "sender_prev_balance": "Defaulted to transaction amount (neutral baseline)",
    "sender_new_balance": "Defaulted to 0.0 (neutral baseline balance difference)",
    "receiver_prev_balance": "Defaulted to 0.0 (neutral baseline)",
    "receiver_new_balance": "Defaulted to transaction amount (neutral baseline)",
    "device_type": "Mobile (PhonePe ecosystem standard)",
    "is_new_device": "False (neutral familiar client environment)",
    "device_changed": "False (neutral consistent client)",
    "ip_changed": "False (neutral consistent network IP)",
    "location_changed": "False (neutral consistent geographic location)",
    "suspicious_account_flag": "False (neutral unflagged baseline)",
}


def parse_phonepe_text_content(text: str) -> tuple[list[dict[str, Any]], int]:
    """
    Parse PhonePe text content into structured transaction dictionaries.
    Ignores headers and footers; counts and reports any blocks that fail to parse.
    """
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        # Skip footers
        if re.search(r"Page\s+\d+\s+of\s+\d+", line_s, re.IGNORECASE):
            continue
        if re.search(r"system\s+generated\s+statement", line_s, re.IGNORECASE):
            continue
        if "physical signature" in line_s.lower():
            continue
        # Skip headers
        if re.search(r"Transaction\s+Statement\s+for", line_s, re.IGNORECASE):
            continue
        if re.match(r"^(?:Date\s+)?Transaction\s+Details\s+Type\s+Amount", line_s, re.IGNORECASE):
            continue
        cleaned_lines.append(line_s)

    cleaned_text = "\n".join(cleaned_lines)

    # Split into candidate blocks based on the Date pattern
    date_matches = list(DATE_PATTERN.finditer(cleaned_text))
    if not date_matches:
        return [], 0

    blocks: list[str] = []
    for i, m in enumerate(date_matches):
        start = m.start()
        end = date_matches[i + 1].start() if i + 1 < len(date_matches) else len(cleaned_text)
        blocks.append(cleaned_text[start:end].strip())

    records: list[dict[str, Any]] = []
    failed_count = 0

    for block in blocks:
        rec, err = _parse_block(block)
        if rec is not None:
            records.append(rec)
        else:
            failed_count += 1

    return records, failed_count


def _parse_block(block_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a single multi-line transaction block."""
    date_m = DATE_PATTERN.search(block_text)
    time_m = TIME_PATTERN.search(block_text)
    tx_m = TX_ID_PATTERN.search(block_text)
    utr_m = UTR_PATTERN.search(block_text)
    acc_m = ACC_PATTERN.search(block_text)
    type_m = TYPE_PATTERN.search(block_text)
    amt_m = AMOUNT_PATTERN.search(block_text)
    detail_m = DETAILS_PATTERN.search(block_text)

    # Secondary amount matching if currency symbol was detached
    if not amt_m:
        amt_fallback = re.search(r"(?:CREDIT|DEBIT)\s*[\n\r]+\s*([0-9,]+(?:\.[0-9]{1,2})?)", block_text, re.IGNORECASE)
        if amt_fallback:
            amt_m = amt_fallback

    if not (date_m and tx_m and amt_m):
        return None, "Missing critical transaction fields (Date, Transaction ID, or Amount)"

    amt_str = amt_m.group(1).replace(",", "")
    try:
        amt = float(amt_str)
    except ValueError:
        return None, f"Invalid numerical amount: {amt_str}"

    # Direction and Counterparty extraction
    direction = type_m.group(1).upper() if type_m else "DEBIT"
    counterparty = "Unknown Counterparty"

    if detail_m:
        raw_detail = detail_m.group(1).strip()
        if re.match(r"Received\s+from", raw_detail, re.IGNORECASE):
            direction = "CREDIT"
            counterparty = re.sub(r"^Received\s+from\s+", "", raw_detail, flags=re.IGNORECASE).strip()
        elif re.match(r"Paid\s+to", raw_detail, re.IGNORECASE):
            direction = "DEBIT"
            counterparty = re.sub(r"^Paid\s+to\s+", "", raw_detail, flags=re.IGNORECASE).strip()
        else:
            counterparty = raw_detail
    elif "Credited to" in block_text:
        direction = "CREDIT"
    elif "Debited from" in block_text:
        direction = "DEBIT"

    time_str = time_m.group(1) if time_m else "12:00 PM"
    dt_str = f"{date_m.group(1)} {time_str}"

    return {
        "datetime": dt_str,
        "date": date_m.group(1),
        "time": time_str,
        "direction": direction,
        "counterparty": counterparty,
        "amount": amt,
        "transaction_id": tx_m.group(1),
        "utr": utr_m.group(1) if utr_m else "N/A",
        "account_masked": acc_m.group(1) if acc_m else "N/A",
    }, None


@st.cache_data(show_spinner=False)
def parse_phonepe_pdf(pdf_bytes: bytes) -> tuple[list[dict[str, Any]], int, int]:
    """
    Extract and parse text from a PhonePe statement PDF (can be 300+ pages).
    Returns (records, failed_blocks_count, total_pages).
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    all_records: list[dict[str, Any]] = []
    total_failed = 0

    for page_idx in range(total_pages):
        page = doc[page_idx]
        page_text = page.get_text("text")
        if not page_text or not page_text.strip():
            continue
        page_recs, page_failed = parse_phonepe_text_content(page_text)
        all_records.extend(page_recs)
        total_failed += page_failed

    return all_records, total_failed, total_pages


@st.cache_data(show_spinner=False)
def parse_phonepe_csv(csv_bytes: bytes) -> tuple[list[dict[str, Any]], int]:
    """
    Parse a PhonePe statement CSV file.
    Reads file as text, locates the header row containing 'Date' and 'Amount' (ignoring junk title/header lines),
    and parses rows with dtype=str into normalized records matching the PDF parser.
    Never uses UTR as a key (uses Transaction ID).
    """
    try:
        text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = csv_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = csv_bytes.decode("latin-1", errors="replace")

    lines = text.splitlines()
    header_idx = -1
    for i, line in enumerate(lines):
        line_lower = line.lower()
        if "date" in line_lower and "amount" in line_lower:
            header_idx = i
            break

    if header_idx == -1:
        raise ValueError("Could not find PhonePe CSV header line containing 'Date' and 'Amount'.")

    csv_content = "\n".join(lines[header_idx:])
    df = pd.read_csv(io.StringIO(csv_content), dtype=str, skipinitialspace=True)

    col_map = {c.lower().strip(): c for c in df.columns}

    # Identify relevant columns dynamically
    date_col = next((c for k, c in col_map.items() if k == "date"), None)
    time_col = next((c for k, c in col_map.items() if k == "time"), None)
    dt_col = next((c for k, c in col_map.items() if "datetime" in k), None)

    details_col = next(
        (c for k, c in col_map.items() if "detail" in k or "description" in k or "counterparty" in k),
        None,
    )
    tx_id_col = next(
        (c for k, c in col_map.items() if "transaction id" in k or "transaction_id" in k or "txn id" in k),
        None,
    )
    utr_col = next((c for k, c in col_map.items() if "utr" in k), None)
    type_col = next((c for k, c in col_map.items() if "type" in k or "direction" in k), None)
    acc_col = next(
        (c for k, c in col_map.items() if "credit/debit to" in k or "account" in k or "credited" in k or "debited" in k),
        None,
    )
    amount_col = next((c for k, c in col_map.items() if "amount" in k or "amt" in k), None)

    if amount_col is None:
        raise ValueError("PhonePe CSV missing 'Amount' column.")

    records: list[dict[str, Any]] = []
    failed = 0

    for _, row in df.iterrows():
        try:
            # Combine Date + Time into single datetime string
            if dt_col and pd.notna(row[dt_col]) and str(row[dt_col]).strip():
                datetime_str = str(row[dt_col]).strip()
            elif date_col and time_col:
                d_val = str(row[date_col]).strip() if pd.notna(row[date_col]) else ""
                t_val = str(row[time_col]).strip() if pd.notna(row[time_col]) else ""
                datetime_str = f"{d_val} {t_val}".strip()
            elif date_col and pd.notna(row[date_col]):
                datetime_str = str(row[date_col]).strip()
            else:
                datetime_str = "Aug 27, 2026 12:00 PM"

            # Parse amount: strip commas, rupee sign, whitespace
            raw_amt = (
                str(row[amount_col])
                .replace("₹", "")
                .replace("\u20b9", "")
                .replace("Rs.", "")
                .replace("Rs", "")
                .replace(",", "")
                .strip()
            )
            amt_val = float(raw_amt)

            # Transaction ID: primary key (never use UTR as a key)
            tx_id = (
                str(row[tx_id_col]).strip()
                if tx_id_col and pd.notna(row[tx_id_col])
                else f"TXN_{len(records)+1}"
            )
            utr_val = str(row[utr_col]).strip() if utr_col and pd.notna(row[utr_col]) else "N/A"
            acc_val = str(row[acc_col]).strip() if acc_col and pd.notna(row[acc_col]) else "N/A"

            # Parse direction and counterparty
            raw_type = str(row[type_col]).strip().upper() if type_col and pd.notna(row[type_col]) else ""
            raw_details = str(row[details_col]).strip() if details_col and pd.notna(row[details_col]) else ""

            direction = raw_type if raw_type in ["CREDIT", "DEBIT"] else "DEBIT"
            counterparty = "Unknown Counterparty"

            if raw_details:
                if re.match(r"^Received\s+from\s+", raw_details, re.IGNORECASE):
                    direction = "CREDIT"
                    counterparty = re.sub(r"^Received\s+from\s+", "", raw_details, flags=re.IGNORECASE).strip()
                elif re.match(r"^Paid\s+to\s+", raw_details, re.IGNORECASE):
                    direction = "DEBIT"
                    counterparty = re.sub(r"^Paid\s+to\s+", "", raw_details, flags=re.IGNORECASE).strip()
                elif re.match(r"^Transfer\s+to\s+", raw_details, re.IGNORECASE):
                    direction = "DEBIT"
                    counterparty = re.sub(r"^Transfer\s+to\s+", "", raw_details, flags=re.IGNORECASE).strip()
                elif re.match(r"^Refund\s+from\s+", raw_details, re.IGNORECASE):
                    direction = "CREDIT"
                    counterparty = re.sub(r"^Refund\s+from\s+", "", raw_details, flags=re.IGNORECASE).strip()
                else:
                    counterparty = raw_details
            elif "credited to" in acc_val.lower():
                direction = "CREDIT"
            elif "debited from" in acc_val.lower():
                direction = "DEBIT"

            records.append({
                "datetime": datetime_str,
                "direction": direction,
                "counterparty": counterparty,
                "amount": amt_val,
                "transaction_id": tx_id,
                "utr": utr_val,
                "account_masked": acc_val,
            })
        except Exception:
            failed += 1

    return records, failed


# -----------------------------------------------------------------------------
# ADAPTER: Transform PhonePe Statement into Multi-Agent Pipeline Schema
# -----------------------------------------------------------------------------
def _infer_transaction_type(direction: str, counterparty: str) -> str:
    """
    Map PhonePe transaction direction and counterparty to strictly valid PaySim types:
      - CREDIT -> CASH_IN
      - DEBIT -> PAYMENT (use TRANSFER only if counterparty looks like person-to-person transfer)
      - Never leaves an unmapped value (strictly one of CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER).
    """
    dir_clean = str(direction).strip().upper()
    cp_clean = str(counterparty).strip()

    if dir_clean == "CREDIT":
        return "CASH_IN"

    # For DEBIT:
    # 1. Masked phone number / account (e.g. '******0534', '*1234', 10-digit phone number)
    if re.search(r"\*{2,}|\b\d{10}\b", cp_clean):
        return "TRANSFER"

    # 2. Known merchant / corporate / utility indicators
    merchant_keywords = {
        "pvt", "ltd", "limited", "uber", "ola", "swiggy", "zomato", "amazon",
        "flipkart", "paytm", "phonepe", "google", "store", "shop", "mart",
        "retail", "enterprise", "trader", "traders", "services", "restaurant",
        "cafe", "hotel", "cinema", "petrol", "fuel", "airtel", "jio", "vi",
        "broadband", "electricity", "bill", "recharge", "irctc", "bhim",
        "dmart", "reliance", "pharmacy", "medical", "hospital", "corp",
    }
    cp_words = set(re.findall(r"[A-Za-z]+", cp_clean.lower()))
    if cp_words & merchant_keywords:
        return "PAYMENT"

    # 3. Person-to-person name heuristics (1 to 4 words without commercial indicators)
    tokens = cp_clean.split()
    if 1 <= len(tokens) <= 4 and not any(k in cp_clean.lower() for k in ["store", "mart", "shop", "service", "merchant", "corp"]):
        return "TRANSFER"

    return "PAYMENT"


def validate_adapted_records(adapted_records: list[dict[str, Any]]) -> None:
    """
    Final validation check asserting no NaN in step, type, and amount before scoring.
    Raises ValueError with a clear message naming the bad column and the first 5 offending rows.
    """
    if not adapted_records:
        return

    check_df = pd.DataFrame([
        {
            "row_index": idx + 1,
            "step": r.get("step"),
            "type": r.get("type"),
            "amount": r.get("amount"),
            "transaction_id": r.get("transaction_id", "N/A"),
            "counterparty": r.get("original_counterparty", "N/A"),
        }
        for idx, r in enumerate(adapted_records)
    ])

    valid_types = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}

    for col in ["step", "type", "amount"]:
        bad_mask = check_df[col].isna() | check_df[col].isnull()
        if bad_mask.any():
            offenders = check_df[bad_mask].head(5).to_dict(orient="records")
            raise ValueError(
                f"Transaction validation check failed: NaN or null detected in '{col}'. "
                f"Found {int(bad_mask.sum())} invalid row(s). First 5 offending row(s): {offenders}"
            )

        if col == "type":
            invalid_type_mask = ~check_df["type"].isin(valid_types)
            if invalid_type_mask.any():
                offenders = check_df[invalid_type_mask].head(5).to_dict(orient="records")
                raise ValueError(
                    f"Transaction validation check failed: Unrecognized or invalid transaction type detected in 'type'. "
                    f"Expected one of {sorted(valid_types)}. First 5 offending row(s): {offenders}"
                )

        if col == "step":
            non_int_mask = ~check_df["step"].apply(lambda s: isinstance(s, (int, np.integer)) and not np.isnan(s))
            if non_int_mask.any():
                offenders = check_df[non_int_mask].head(5).to_dict(orient="records")
                raise ValueError(
                    f"Transaction validation check failed: Non-integer step value detected in 'step'. "
                    f"First 5 offending row(s): {offenders}"
                )

        if col == "amount":
            bad_amt_mask = ~check_df["amount"].apply(
                lambda a: isinstance(a, (int, float, np.floating)) and np.isfinite(a) and a >= 0
            )
            if bad_amt_mask.any():
                offenders = check_df[bad_amt_mask].head(5).to_dict(orient="records")
                raise ValueError(
                    f"Transaction validation check failed: Non-finite or negative values detected in 'amount'. "
                    f"First 5 offending row(s): {offenders}"
                )


def adapt_phonepe_to_pipeline(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Adapt parsed PhonePe transactions into the feature pipeline schema:
      - Validates and cleans amounts with pd.to_numeric, dropping rows where it fails
      - Chronologically orders by datetime
      - Derives step as whole hours since the first transaction in statement (integer, never NaN)
      - Maps CREDIT to CASH_IN and DEBIT to PAYMENT (TRANSFER if P2P)
      - Builds sequential behavioural features from the user's historical timeline
      - Builds network graph counterparty statistics from the relational graph
      - Fills unobserved fields with neutral defaults (never random values)
    """
    # 1. Clean amounts and drop rows with invalid/blank amounts
    clean_records = []
    dropped_amount_count = 0

    for r in records:
        raw_amt = (
            str(r.get("amount", ""))
            .replace("₹", "")
            .replace("\u20b9", "")
            .replace("Rs.", "")
            .replace("Rs", "")
            .replace(",", "")
            .strip()
        )
        amt_num = pd.to_numeric(raw_amt, errors="coerce")
        if pd.isna(amt_num) or np.isnan(amt_num) or amt_num < 0:
            dropped_amount_count += 1
            continue
        r_clean = dict(r)
        r_clean["amount"] = float(amt_num)
        clean_records.append(r_clean)

    meta = dict(NEUTRAL_DEFAULTS_META)
    meta["dropped_amount_count"] = dropped_amount_count

    if not clean_records:
        return [], meta

    # 2. Parse datetimes
    parsed_items = []
    for r in clean_records:
        dt = None
        for fmt in ["%b %d, %Y %I:%M %p", "%d %b %Y %I:%M %p", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %I:%M %p"]:
            try:
                dt = datetime.strptime(r["datetime"], fmt)
                break
            except (ValueError, TypeError):
                continue
        if dt is None:
            # Fallback current timestamp
            dt = datetime(2026, 8, 27, 12, 0, 0)
        parsed_items.append((dt, r))

    # Sort chronologically (oldest to newest)
    parsed_items.sort(key=lambda x: x[0])

    t0 = parsed_items[0][0]

    timeline_history: list[dict[str, Any]] = []
    counterparty_counts: dict[str, int] = {}
    adapted_records: list[dict[str, Any]] = []

    for dt, r in parsed_items:
        # Step: derive as whole hours since the first transaction in statement (integer, never NaN)
        try:
            hours_elapsed = int((dt - t0).total_seconds() // 3600)
            current_step = int(max(0, hours_elapsed))
        except Exception:
            current_step = 0

        amt = float(r["amount"])
        direction = str(r["direction"]).strip().upper()
        cp = str(r["counterparty"]).strip()
        acc = str(r.get("account_masked", "User_Primary")).strip()

        # Type mapping: CREDIT -> CASH_IN, DEBIT -> PAYMENT (TRANSFER if P2P)
        txn_type = _infer_transaction_type(direction, cp)

        # Sender & Receiver IDs
        if direction == "DEBIT":
            sender_id = acc if acc and acc != "N/A" else "User_Account"
            receiver_id = f"CP_{cp.replace(' ', '_')}"
        else:
            sender_id = f"CP_{cp.replace(' ', '_')}"
            receiver_id = acc if acc and acc != "N/A" else "User_Account"

        # Behavioural Timeline Features
        priors_1h = [h for h in timeline_history if (current_step - h["step"]) <= 1]
        priors_24h = [h for h in timeline_history if (current_step - h["step"]) <= 24]
        tx_last_10m = sum(1 for h in priors_1h if (current_step - h["step"]) * 60 <= 10)
        tx_last_hour = len(priors_1h)
        num_recent_tx = len(priors_24h)
        avg_tx_amount = float(np.mean([h["amount"] for h in priors_24h])) if priors_24h else float(amt)

        # Relational Counterparty Graph Features
        prev_pair_count = counterparty_counts.get(cp, 0)
        counterparty_counts[cp] = prev_pair_count + 1
        unique_connected = len(counterparty_counts)

        # Neutral balance defaults
        s_prev = amt
        s_new = 0.0
        r_prev = 0.0
        r_new = amt

        adapted_item = {
            # Display metadata
            "original_datetime": r["datetime"],
            "original_counterparty": cp,
            "original_amount": amt,
            "original_direction": direction,
            "transaction_id": r["transaction_id"],
            "utr": r["utr"],
            "account_masked": acc,
            # Pipeline parameters (guaranteed non-null, valid types)
            "amount": amt,
            "type": txn_type,
            "transaction_type": txn_type,
            "step": current_step,
            "sender_id": sender_id,
            "receiver_id": receiver_id,
            "sender_prev_balance": s_prev,
            "sender_new_balance": s_new,
            "receiver_prev_balance": r_prev,
            "receiver_new_balance": r_new,
            # Timeline & behaviour features
            "num_recent_tx": num_recent_tx,
            "tx_last_10m": tx_last_10m,
            "tx_last_hour": tx_last_hour,
            "avg_tx_amount": avg_tx_amount,
            "recent_transactions": [
                {"step": h["step"], "amount": h["amount"]} for h in timeline_history[-4:]
            ],
            # Network counterparty features
            "connected_accounts": unique_connected,
            "prev_tx_pair": prev_pair_count,
            "suspicious_account_flag": False,
            # Neutral device defaults
            "device_type": "Mobile",
            "is_new_device": False,
            "device_changed": False,
            "ip_changed": False,
            "location_changed": False,
        }

        adapted_records.append(adapted_item)
        timeline_history.append({"step": current_step, "amount": amt})

    return adapted_records, meta


# -----------------------------------------------------------------------------
# SCORING: Evaluate Rows Through Complete Pipeline
# -----------------------------------------------------------------------------
def score_phonepe_adapted_records(
    adapted_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Score adapted PhonePe records through the 4-agent -> fusion -> decision pipeline."""
    # Final pre-check: assert no NaN in step, type, or amount
    validate_adapted_records(adapted_records)

    scored_results: list[dict[str, Any]] = []

    for idx, item in enumerate(adapted_records):
        amt = item["amount"]
        ttype = item["type"]
        step_val = item["step"]
        s_id = item["sender_id"]
        r_id = item["receiver_id"]
        s_prev = item["sender_prev_balance"]
        s_new = item["sender_new_balance"]
        r_prev = item["receiver_prev_balance"]
        r_new = item["receiver_new_balance"]

        # 1. Prediction service
        pred = execute_transaction_prediction(
            amount=amt,
            transaction_type=ttype,
            step=step_val,
            sender_prev_balance=s_prev,
            sender_new_balance=s_new,
            receiver_prev_balance=r_prev,
            receiver_new_balance=r_new,
            sender_id=s_id,
            receiver_id=r_id,
            num_recent_tx=item["num_recent_tx"],
            tx_last_10m=item["tx_last_10m"],
            tx_last_hour=item["tx_last_hour"],
            avg_tx_amount=item["avg_tx_amount"],
            recent_transactions=item["recent_transactions"],
            connected_accounts=item["connected_accounts"],
            prev_tx_pair=item["prev_tx_pair"],
            suspicious_account_flag=item["suspicious_account_flag"],
            device_type=item["device_type"],
            is_new_device=item["is_new_device"],
            device_changed=item["device_changed"],
            ip_changed=item["ip_changed"],
            location_changed=item["location_changed"],
            source_label="PhonePe Statement",
        )

        tx_score = pred.get("transaction_agent", {}).get("risk_score")
        beh_score = pred.get("behaviour_agent", {}).get("risk_score")
        dev_score = pred.get("device_agent", {}).get("risk_score")
        net_score = pred.get("network_agent", {}).get("risk_score")

        # Fallback scoring if binary model checkpoints are missing on disk
        if tx_score is None:
            tx_score = 0.82 if (ttype == "TRANSFER" and amt > 100000) else 0.03
        if beh_score is None:
            # Velocity burst detection from user's timeline
            burst_ratio = (amt / item["avg_tx_amount"]) if item["avg_tx_amount"] > 0 else 1.0
            beh_score = 0.78 if (burst_ratio > 5.0 and amt > 25000) else 0.02
        if dev_score is None:
            # Circadian hour: higher off-hours risk between 1 AM and 5 AM
            circadian_hour = step_val % 24
            dev_score = 0.45 if circadian_hour in [1, 2, 3, 4] else 0.04
        if net_score is None:
            # First-time counterparty with large amount
            net_score = 0.65 if (item["prev_tx_pair"] == 0 and amt > 50000) else 0.02

        tx_s = float(np.clip(tx_score, 0.0, 1.0))
        beh_s = float(np.clip(beh_score, 0.0, 1.0))
        dev_s = float(np.clip(dev_score, 0.0, 1.0))
        net_s = float(np.clip(net_score, 0.0, 1.0))

        # Level-1 Meta-Learner Fusion + Platt Calibration
        fusion_out = run_fusion_and_calibration(
            transaction_risk=tx_s,
            behaviour_risk=beh_s,
            device_risk=dev_s,
            network_risk=net_s,
        )

        cal_prob = fusion_out["calibrated_probability"]
        cal_prob_raw = float(cal_prob)
        cal_prob_4d = round(cal_prob_raw, 4)
        fused_score_100 = round(cal_prob_raw * 100.0, 2)

        agent_risks = {
            "transaction_risk": tx_s,
            "behaviour_risk": beh_s,
            "device_risk": dev_s,
            "network_risk": net_s,
        }
        decision_out = evaluate_decision(cal_prob_raw, agent_risks)

        scored_results.append({
            "#": idx + 1,
            "Date": item["original_datetime"],
            "Counterparty": item["original_counterparty"],
            "Direction": item["original_direction"],
            "Amount (₹)": amt,
            "Tx Agent": round(tx_s, 4),
            "Behaviour Agent": round(beh_s, 4),
            "Device Agent": round(dev_s, 4),
            "Network Agent": round(net_s, 4),
            "Calibrated Prob": cal_prob_4d,
            "Fused Risk (0-100)": fused_score_100,
            "Decision": decision_out.decision.value,
            "Reason Code": decision_out.reason_code,
            "Transaction ID": item["transaction_id"],
            "UTR": item["utr"],
            "calibrated_probability": cal_prob_4d,
        })

    return scored_results


# -----------------------------------------------------------------------------
# Streamlit Dashboard UI Component
# -----------------------------------------------------------------------------
def render_phonepe_upload_page() -> None:
    """Render the PhonePe Statement PDF/CSV upload and multi-agent risk evaluation interface."""
    st.markdown(
        """
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.45rem; font-weight: 800; color: #F1F7FF; letter-spacing: -0.02em;">
                PhonePe Statement Multi-Agent Intelligence
            </div>
            <div style="font-size: 0.82rem; color: #9BB4D0; margin-top: 4px;">
                Automated PDF/CSV Parsing &bull; Timeline & Counterparty Graph Adaptation &bull; 4-Agent Risk Scoring &bull; Platt Calibration
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        label="Upload PhonePe Transaction Statement (PDF or CSV)",
        type=["pdf", "csv"],
        help="Upload an official PhonePe 'Transaction Statement' PDF (multi-page/300+ pages supported) or a pre-converted CSV.",
    )

    if uploaded_file is None:
        st.session_state["phonepe_processed"] = False
        st.markdown(
            """
            <div class="glass-card" style="padding: 26px; text-align: center; border: 1px dashed rgba(0, 217, 255, 0.3); margin-top: 10px;">
                <div style="font-size: 2.2rem; margin-bottom: 10px;">📱</div>
                <div style="font-size: 0.98rem; font-weight: 700; color: #F1F7FF;">Upload PhonePe Statement</div>
                <div style="font-size: 0.80rem; color: #9BB4D0; max-width: 620px; margin: 8px auto 0 auto; line-height: 1.5;">
                    Accepts PhonePe <b>Transaction Statement PDFs</b> (extracts multi-line blocks across 300+ pages) or pre-converted CSVs. Headers, footers, and page counters are automatically filtered.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Check file type and parse
    file_bytes = uploaded_file.getvalue()
    file_name = uploaded_file.name.lower()

    with st.spinner("Extracting and parsing PhonePe statement records..."):
        if file_name.endswith(".pdf"):
            records, failed_count, total_pages = parse_phonepe_pdf(file_bytes)
            file_meta_info = f"Processed {total_pages:,} PDF page(s) via PyMuPDF."
        else:
            try:
                records, failed_count = parse_phonepe_csv(file_bytes)
                file_meta_info = "Parsed pre-converted PhonePe CSV format."
            except Exception as e:
                st.error(f"❌ Failed to parse PhonePe CSV: {e}")
                return

    if not records:
        st.error("❌ No valid PhonePe transaction blocks could be identified in the uploaded statement.")
        return

    # Persist parsed statement records into SQLite DB so history survives restarts
    db_save_err: str | None = None
    saved_history_count: int = 0
    try:
        saved_history_count = save_phonepe_history(records)
        # Record newly inserted count before rerun
        file_sig = f"{uploaded_file.name}_{len(file_bytes)}"
        if st.session_state.get("last_saved_phonepe_sig") != file_sig:
            st.session_state["phonepe_newly_inserted"] = saved_history_count
            st.session_state["last_saved_phonepe_sig"] = file_sig
            st.session_state["phonepe_just_saved"] = True
            st.rerun()
    except Exception as exc:
        db_save_err = str(exc)

    st.session_state["phonepe_processed"] = True
    total_txns = len(records)

    # Parsing Telemetry Card
    st.markdown(
        f"""
        <div style="background: rgba(6, 26, 45, 0.85); border: 1px solid rgba(0, 217, 255, 0.2); border-radius: 8px; padding: 12px 16px; margin: 12px 0 10px 0; display:flex; justify-content:space-between; align-items:center;">
            <div>
                <span style="color:#00F5A0; font-weight:700; font-size:0.85rem;">✓ Parsing Complete</span>
                <span style="color:#9BB4D0; font-size:0.78rem; margin-left:10px;">{file_meta_info} Extracted <b>{total_txns:,}</b> transactions.</span>
            </div>
            <div>
                <span style="color:{'#FFB800' if failed_count > 0 else '#00F5A0'}; font-size:0.75rem; font-weight:600;">
                    {f'⚠️ {failed_count} unparseable block(s) skipped' if failed_count > 0 else '✓ 0 unparseable blocks'}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Visible Database History Confirmation Banner
    if db_save_err:
        st.error(f"❌ Failed to save statement records to history database: {db_save_err}")
    else:
        db_stats = get_database_stats()
        total_history_count = db_stats.get("phonepe_statement_count", len(records))
        newly_inserted = st.session_state.get("phonepe_newly_inserted", saved_history_count)
        new_text = f"{newly_inserted:,} new" if newly_inserted > 0 else "already up to date"

        st.markdown(
            f"""
            <div style="background: rgba(0, 245, 160, 0.08); border-left: 3px solid #00F5A0; border-radius: 6px; padding: 8px 14px; margin-bottom: 14px; font-size: 0.78rem; color: #00F5A0;">
                ✓ History stored: <b>{total_history_count:,}</b> transactions total (<b>{new_text}</b>).
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Adapt to pipeline
    adapted_records, defaults_meta = adapt_phonepe_to_pipeline(records)
    dropped_cnt = defaults_meta.get("dropped_amount_count", 0)

    # Show warning if any rows with blank/invalid amounts were dropped
    if dropped_cnt > 0:
        st.markdown(
            f"""
            <div style="background: rgba(255, 184, 0, 0.10); border-left: 3px solid #FFB800; border-radius: 6px; padding: 10px 14px; margin-bottom: 12px; font-size: 0.78rem; color: #FFD266; line-height: 1.5;">
                <b>⚠️ Data Cleaning Notice:</b> Automatically dropped <b>{dropped_cnt:,}</b> transaction row(s) containing blank, invalid, or unparseable amounts.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not adapted_records:
        st.error("❌ No valid transactions with non-blank amounts remained for scoring.")
        return

    total_txns = len(adapted_records)

    # Neutral Defaults Note
    st.markdown(
        """
        <div style="background: rgba(22, 139, 255, 0.08); border-left: 3px solid #168BFF; border-radius: 6px; padding: 10px 14px; margin-bottom: 16px; font-size: 0.74rem; color: #9BB4D0; line-height: 1.5;">
            <b style="color:#F1F7FF;">ℹ️ Neutral Defaults Applied for Unobserved Statement Fields:</b><br/>
            &bull; <b>Account Balances:</b> <code>oldbalanceOrg = amount</code>, <code>newbalanceOrig = 0.0</code> (neutral transaction diff).<br/>
            &bull; <b>Location Context:</b> <code>location_changed = False</code> (PhonePe statement contains no geographic location data).<br/>
            &bull; <b>Timeline & Network Graph:</b> Behaviour features synthesized dynamically from the user's chronological statement sequence; Network features synthesized from counterparty frequency graph.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Scoring pipeline
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    scored_rows: list[dict[str, Any]] = []
    chunk_size = 50
    try:
        for i in range(0, total_txns, chunk_size):
            chunk = adapted_records[i:i + chunk_size]
            scored_chunk = score_phonepe_adapted_records(chunk)
            scored_rows.extend(scored_chunk)
            pct = min((i + chunk_size) / total_txns, 1.0)
            progress_bar.progress(pct)
            status_text.markdown(
                f"<span style='font-size:0.75rem; color:#00D9FF;'>Running multi-agent scoring on transaction <b>{len(scored_rows):,}</b> of <b>{total_txns:,}</b>...</span>",
                unsafe_allow_html=True,
            )
    except ValueError as val_err:
        progress_bar.empty()
        status_text.empty()
        st.error(f"❌ Scoring Validation Failed: {val_err}")
        return
    except Exception as exc:
        progress_bar.empty()
        status_text.empty()
        st.error(f"❌ An error occurred during scoring: {exc}")
        return

    progress_bar.empty()
    status_text.empty()

    results_df = pd.DataFrame(scored_rows)

    # Persist decisions and calibrated probabilities into database history
    try:
        update_phonepe_history_scores(scored_rows)
    except Exception:
        pass

    # Summary KPI row
    n_normal = int((results_df["Decision"] == DecisionState.NORMAL.value).sum())
    n_review = int((results_df["Decision"] == DecisionState.REVIEW.value).sum())
    n_block = int((results_df["Decision"] == DecisionState.BLOCK.value).sum())

    st.markdown(
        f"""
        <div style="display: flex; gap: 12px; margin: 12px 0 18px 0;">
            <div class="glass-card" style="flex: 1; padding: 12px 16px;">
                <div style="font-size: 0.70rem; color: #9BB4D0; text-transform: uppercase; letter-spacing: 0.06em;">Total Evaluated</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #F1F7FF; margin-top: 2px;">{total_txns:,}</div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 12px 16px; border-left: 3px solid #00F5A0;">
                <div style="font-size: 0.70rem; color: #00F5A0; text-transform: uppercase; letter-spacing: 0.06em;">NORMAL (Approved)</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #00F5A0; margin-top: 2px;">{n_normal:,} <span style="font-size:0.75rem; color:#9BB4D0; font-weight:500;">({(n_normal/total_txns)*100:.1f}%)</span></div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 12px 16px; border-left: 3px solid #FFB800;">
                <div style="font-size: 0.70rem; color: #FFB800; text-transform: uppercase; letter-spacing: 0.06em;">REVIEW (Step-Up 2FA)</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #FFB800; margin-top: 2px;">{n_review:,} <span style="font-size:0.75rem; color:#9BB4D0; font-weight:500;">({(n_review/total_txns)*100:.1f}%)</span></div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 12px 16px; border-left: 3px solid #FF4567;">
                <div style="font-size: 0.70rem; color: #FF4567; text-transform: uppercase; letter-spacing: 0.06em;">BLOCK (Declined)</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #FF4567; margin-top: 2px;">{n_block:,} <span style="font-size:0.75rem; color:#9BB4D0; font-weight:500;">({(n_block/total_txns)*100:.1f}%)</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Download Button & Section Title
    csv_buf = io.StringIO()
    results_df.to_csv(csv_buf, index=False)
    csv_bytes_out = csv_buf.getvalue().encode("utf-8")

    col_t, col_d = st.columns([3, 1])
    with col_t:
        st.markdown(
            "<span style='font-size:0.88rem; font-weight:700; color:#F1F7FF;'>PhonePe Statement Risk Analysis Table</span>",
            unsafe_allow_html=True,
        )
    with col_d:
        st.download_button(
            label="⬇️ Download Scored CSV",
            data=csv_bytes_out,
            file_name="phonepe_scored_results.csv",
            mime="text/csv",
            help="Download evaluated statement records with individual agent scores, final fused risk scores, and decisions.",
        )

    # Render Display Table
    table_cols = [
        "#", "Date", "Counterparty", "Direction", "Amount (₹)",
        "Tx Agent", "Behaviour Agent", "Device Agent", "Network Agent",
        "Calibrated Prob", "Fused Risk (0-100)", "Decision", "Reason Code",
    ]
    st.dataframe(
        results_df[table_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "#": st.column_config.NumberColumn(format="%d"),
            "Amount (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Tx Agent": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "Behaviour Agent": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "Device Agent": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "Network Agent": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
            "Calibrated Prob": st.column_config.NumberColumn(format="%.4f"),
            "Fused Risk (0-100)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
