from __future__ import annotations

import io
import textwrap
import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from redesigned_dashboard.components.phonepe_processor import (
    adapt_phonepe_to_pipeline,
)
from redesigned_dashboard.services.database_service import (
    clear_database_records,
    get_database_stats,
    get_known_counterparties,
    get_phonepe_history,
    get_saved_transactions,
    get_user_usual_city,
    is_payee_new,
    save_transaction,
)
from redesigned_dashboard.services.decision_service import evaluate_decision
from redesigned_dashboard.services.fusion_service import run_fusion_and_calibration
from redesigned_dashboard.services.prediction_service import (
    execute_transaction_prediction,
)
from src.decision.decision_engine import DecisionState

# Indian Standard Time (Asia/Kolkata, UTC+05:30)
KOLKATA_TZ = timezone(timedelta(hours=5, minutes=30))

# Realistic Payment Type Mapping
PAYMENT_TYPE_MAP: dict[str, str] = {
    "Pay a shop / merchant": "PAYMENT",
    "Send to a person": "TRANSFER",
    "Withdraw cash": "CASH_OUT",
    "Add money / receive": "CASH_IN",
    "Bill / recharge": "PAYMENT",
}

INDIAN_CITIES: list[str] = [
    "Bengaluru",
    "Mumbai",
    "Delhi NCR",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Pune",
    "Ahmedabad",
    "Jaipur",
    "Lucknow",
    "Chandigarh",
    "Kochi",
    "Other",
]


def convert_am_pm_to_datetime(
    selected_date: Any,
    hour: int,
    minute: int | str,
    am_pm: str,
) -> datetime:
    """
    Convert a date, 12-hour hour (1-12), minute (0-59), and AM/PM string to a datetime object.
    Enforces valid ranges and handles 12 AM (midnight = 0) and 12 PM (noon = 12).
    """
    h = int(hour)
    m = int(minute)
    ampm_upper = str(am_pm).strip().upper()

    if not (1 <= h <= 12):
        raise ValueError(f"Hour must be between 1 and 12, got {h}")
    if not (0 <= m <= 59):
        raise ValueError(f"Minute must be between 0 and 59, got {m}")
    if ampm_upper not in ["AM", "PM"]:
        raise ValueError(f"AM/PM must be 'AM' or 'PM', got {am_pm}")

    if ampm_upper == "AM":
        hour_24 = 0 if h == 12 else h
    else:
        hour_24 = 12 if h == 12 else h + 12

    if isinstance(selected_date, datetime):
        d = selected_date.date()
    elif isinstance(selected_date, date):
        d = selected_date
    else:
        d = datetime.strptime(str(selected_date), "%Y-%m-%d").date()

    return datetime(d.year, d.month, d.day, hour_24, m, 0)


def derive_step_from_history(tx_dt: datetime, history_records: list[dict[str, Any]]) -> int:
    """
    Derive the model's 'step' feature as whole hours since the earliest transaction
    in the user's history (same rule as the PhonePe adapter).
    Returns 0 if history is empty or if tx_dt is earlier than t0.
    """
    if not history_records:
        return 0

    t0 = None
    for r in history_records:
        raw_dt = r.get("datetime") or r.get("timestamp") or r.get("tx_datetime")
        if not raw_dt:
            continue
        for fmt in [
            "%b %d, %Y %I:%M %p",
            "%d %b %Y %I:%M %p",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %I:%M %p",
            "%Y-%m-%dT%H:%M:%S",
        ]:
            try:
                dt_cand = datetime.strptime(str(raw_dt), fmt)
                if t0 is None or dt_cand < t0:
                    t0 = dt_cand
                break
            except (ValueError, TypeError):
                continue

    if t0 is None:
        return 0

    hours_elapsed = int((tx_dt - t0).total_seconds() // 3600)
    return max(0, hours_elapsed)


def render_realtime_entry_page() -> None:
    """
    Render the interactive Real-Time Transaction Entry interface.
    Features:
      - Realistic UPI payment types
      - Asia/Kolkata date + 12-hour AM/PM time pickers
      - Recipient dropdown with known counterparties from history and 'New payee' option
      - Indian cities location selection with automatic location-change detection
      - History-aware scoring through PhonePe timeline & counterparty frequency adaptation
      - Risk signal badges under the decision
      - SQLite database persistence with immediate telemetry feedback
    """
    st.markdown(
        """
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.45rem; font-weight: 800; color: #F1F7FF; letter-spacing: -0.02em;">
                Real-Time Transaction Entry & Database Persistence
            </div>
            <div style="font-size: 0.82rem; color: #9BB4D0; margin-top: 4px;">
                Enter Main Attributes for Next Live UPI Payment &bull; History-Aware 4-Agent Defense &bull; Automated SQLite Storage
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Fetch History Context
    pp_history = get_phonepe_history()
    saved_rt = get_saved_transactions(limit=500)
    has_history = bool(pp_history or not saved_rt.empty)
    usual_city = get_user_usual_city(default="Bengaluru")
    known_payees = get_known_counterparties()

    # Informational notice: Statement history status
    if pp_history:
        st.markdown(
            f"""
            <div style="background: rgba(0, 245, 160, 0.08); border-left: 3px solid #00F5A0; border-radius: 6px; padding: 10px 14px; margin-bottom: 14px; font-size: 0.78rem; color: #9BB4D0; line-height: 1.5;">
                <b style="color:#00F5A0;">✓ History loaded:</b> {len(pp_history):,} transactions, {len(known_payees):,} known payees.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="background: rgba(22, 139, 255, 0.08); border-left: 3px solid #168BFF; border-radius: 6px; padding: 10px 14px; margin-bottom: 14px; font-size: 0.78rem; color: #9BB4D0; line-height: 1.5;">
                <b style="color:#00D9FF;">ℹ️ Note:</b> Upload a PhonePe statement for personalised scoring. Currently using baseline cold-start profile.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Pick a different city for presets
    alt_city = "Mumbai" if usual_city == "Bengaluru" else "Bengaluru"
    first_known_payee = known_payees[0] if known_payees else "Cafe Coffee Day"

    # Current IST Time Defaults
    now_kolkata = datetime.now(KOLKATA_TZ)
    default_kolkata_date = now_kolkata.date()
    current_12h = now_kolkata.hour % 12 or 12
    current_min_str = f"{now_kolkata.minute:02d}"
    current_ampm = "PM" if now_kolkata.hour >= 12 else "AM"

    # Presets for Rapid Evaluation
    preset_cols = st.columns([1, 1, 1])
    with preset_cols[0]:
        if st.button("☕ Genuine (Rs 85, known payee, 7:30 PM)", width="stretch"):
            st.session_state["rt_amount"] = 85.0
            st.session_state["rt_payment_label"] = "Pay a shop / merchant"
            st.session_state["rt_payee_selection"] = first_known_payee
            st.session_state["rt_new_payee_text"] = ""
            st.session_state["rt_date"] = default_kolkata_date
            st.session_state["rt_hour"] = 7
            st.session_state["rt_minute"] = "30"
            st.session_state["rt_ampm"] = "PM"
            st.session_state["rt_location"] = usual_city
            st.session_state["rt_balance"] = 12500.0
            st.rerun()

    with preset_cols[1]:
        if st.button("⚠️ Borderline (Rs 48,000, known payee, 11 PM)", width="stretch"):
            st.session_state["rt_amount"] = 48000.0
            st.session_state["rt_payment_label"] = "Send to a person"
            st.session_state["rt_payee_selection"] = first_known_payee
            st.session_state["rt_new_payee_text"] = ""
            st.session_state["rt_date"] = default_kolkata_date
            st.session_state["rt_hour"] = 11
            st.session_state["rt_minute"] = "00"
            st.session_state["rt_ampm"] = "PM"
            st.session_state["rt_location"] = usual_city
            st.session_state["rt_balance"] = 52000.0
            st.rerun()

    with preset_cols[2]:
        if st.button("🚨 High-Risk (Rs 1,80,000, new payee, 3:10 AM)", width="stretch"):
            st.session_state["rt_amount"] = 180000.0
            st.session_state["rt_payment_label"] = "Send to a person"
            st.session_state["rt_payee_selection"] = "New payee"
            st.session_state["rt_new_payee_text"] = "Flagged_Mule_Cluster_9921"
            st.session_state["rt_date"] = default_kolkata_date
            st.session_state["rt_hour"] = 3
            st.session_state["rt_minute"] = "10"
            st.session_state["rt_ampm"] = "AM"
            st.session_state["rt_location"] = alt_city
            st.session_state["rt_balance"] = 180000.0
            st.rerun()

    # Time Defaults in Asia/Kolkata
    now_kolkata = datetime.now(KOLKATA_TZ)
    default_kolkata_date = now_kolkata.date()
    current_12h = now_kolkata.hour % 12 or 12
    current_min_str = f"{now_kolkata.minute:02d}"
    current_ampm = "PM" if now_kolkata.hour >= 12 else "AM"

    # Main Transaction Input Form
    with st.form(key="realtime_transaction_form", clear_on_submit=False):
        st.markdown(
            """
            <div style="font-size: 0.88rem; font-weight: 700; color: #00D9FF; margin-bottom: 8px;">
                📝 Transaction Attributes Specification
            </div>
            """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([1.6, 1.4])
        with col1:
            payment_type_options = list(PAYMENT_TYPE_MAP.keys())
            saved_label = st.session_state.get("rt_payment_label", "Pay a shop / merchant")
            type_idx = payment_type_options.index(saved_label) if saved_label in payment_type_options else 0
            payment_label = st.selectbox(
                label="Payment Type",
                options=payment_type_options,
                index=type_idx,
                help="Real UPI payment purpose mapped internally to behavioral categories.",
            )
        with col2:
            amount = st.number_input(
                label="Amount (Rs)",
                min_value=1.0,
                max_value=10000000.0,
                value=float(st.session_state.get("rt_amount", 2500.0)),
                step=50.0,
                format="%.2f",
                help="Main payment amount in Indian Rupees (₹).",
            )

        # Date and Time Selection (Asia/Kolkata)
        st.markdown(
            "<span style='font-size:0.75rem; color:#9BB4D0; font-weight:600;'>Date & Time (Asia/Kolkata):</span>",
            unsafe_allow_html=True,
        )
        col_date, col_hr, col_min, col_ampm = st.columns([1.5, 0.9, 0.9, 0.9])
        with col_date:
            selected_date = st.date_input(
                label="Payment Date",
                value=st.session_state.get("rt_date", default_kolkata_date),
                help="Transaction date in Indian Standard Time (IST).",
            )
        with col_hr:
            preset_hr = int(st.session_state.get("rt_hour", current_12h))
            preset_hr = max(1, min(12, preset_hr))
            hour_options = list(range(1, 13))
            selected_hour = st.selectbox(
                label="Hour (1-12)",
                options=hour_options,
                index=hour_options.index(preset_hr),
            )
        with col_min:
            minute_options = [f"{m:02d}" for m in range(60)]
            preset_min = str(st.session_state.get("rt_minute", current_min_str))
            if preset_min not in minute_options:
                preset_min = "00"
            selected_minute = st.selectbox(
                label="Minute",
                options=minute_options,
                index=minute_options.index(preset_min),
            )
        with col_ampm:
            ampm_options = ["AM", "PM"]
            preset_ampm = str(st.session_state.get("rt_ampm", current_ampm)).upper()
            if preset_ampm not in ampm_options:
                preset_ampm = "AM"
            selected_ampm = st.selectbox(
                label="AM / PM",
                options=ampm_options,
                index=ampm_options.index(preset_ampm),
            )

        # Recipient Selection (Known history counterparties + "New payee")
        col_payee, col_loc = st.columns([1.5, 1.5])
        with col_payee:
            payee_dropdown_options = ["New payee"] + [p for p in known_payees if p != "New payee"]
            saved_payee = st.session_state.get("rt_payee_selection", "New payee")
            payee_idx = (
                payee_dropdown_options.index(saved_payee)
                if saved_payee in payee_dropdown_options
                else 0
            )
            selected_payee_opt = st.selectbox(
                label="Recipient Counterparty",
                options=payee_dropdown_options,
                index=payee_idx,
                help="Choose from your statement history or select 'New payee'.",
            )
        with col_loc:
            saved_loc = st.session_state.get("rt_location", usual_city)
            loc_idx = (
                INDIAN_CITIES.index(saved_loc)
                if saved_loc in INDIAN_CITIES
                else INDIAN_CITIES.index(usual_city) if usual_city in INDIAN_CITIES else 0
            )
            selected_location = st.selectbox(
                label="Transaction Location (City)",
                options=INDIAN_CITIES,
                index=loc_idx,
                help=f"Location where payment is initiated. Usual location: {usual_city}.",
            )

        # Conditional text box for New Payee
        if selected_payee_opt == "New payee":
            receiver_id = st.text_input(
                label="New Payee Name / UPI VPA",
                value=str(st.session_state.get("rt_new_payee_text", "")),
                placeholder="Name or UPI ID",
                help="Enter recipient's name or virtual payment address.",
            ).strip()
            if not receiver_id:
                receiver_id = "New_Payee"
            payee_is_new_flag = True
        else:
            receiver_id = selected_payee_opt
            payee_is_new_flag = is_payee_new(receiver_id)

        # Optional Sender Balance field
        sender_prev_balance = st.number_input(
            label="Sender Current Balance (₹) [Optional baseline]",
            min_value=0.0,
            max_value=100000000.0,
            value=float(st.session_state.get("rt_balance", 25000.0)),
            step=500.0,
            format="%.2f",
            help="Optional account balance before transaction.",
        )

        submit_btn = st.form_submit_button(
            label="🛡️ Evaluate & Save Transaction to Database",
            width="stretch",
        )

    # Execution, History-Aware Scoring, and Persistence Logic
    if submit_btn:
        with st.spinner("Building history-aware timeline, scoring via 4-agent pipeline, and persisting..."):
            # Re-read PhonePe and real-time history from database dynamically at evaluation time
            pp_history = get_phonepe_history()
            saved_rt = get_saved_transactions(limit=500)
            known_payees = get_known_counterparties()
            if selected_payee_opt != "New payee":
                payee_is_new_flag = is_payee_new(receiver_id)

            mapped_type = PAYMENT_TYPE_MAP.get(payment_label, "PAYMENT")
            sender_id = "User_Primary_Account"

            # 1. Convert Date + Time to Datetime
            tx_dt = convert_am_pm_to_datetime(
                selected_date=selected_date,
                hour=selected_hour,
                minute=selected_minute,
                am_pm=selected_ampm,
            )

            # 2. Build Unified Timeline from PhonePe History + Prior Real-Time Transactions
            combined_history: list[dict[str, Any]] = []

            for r in pp_history:
                combined_history.append({
                    "datetime": str(r.get("datetime", "")),
                    "direction": str(r.get("direction", "DEBIT")).upper(),
                    "counterparty": str(r.get("counterparty", "")),
                    "amount": float(r.get("amount", 0.0)),
                    "transaction_id": str(r.get("transaction_id", "")),
                    "utr": str(r.get("utr", "")),
                    "account_masked": str(r.get("account_masked", "User_Primary")),
                })

            for _, r in saved_rt.iterrows():
                combined_history.append({
                    "datetime": str(r.get("timestamp", "")),
                    "direction": "CREDIT" if str(r.get("transaction_type", "")).upper() == "CASH_IN" else "DEBIT",
                    "counterparty": str(r.get("receiver_id", "")),
                    "amount": float(r.get("amount", 0.0)),
                    "transaction_id": str(r.get("reference_id", "")),
                    "utr": "",
                    "account_masked": str(r.get("sender_id", "User_Primary")),
                })

            # Append the new real-time transaction as the candidate row
            new_ref_id = f"TX-UPI-{uuid.uuid4().hex[:8].upper()}"
            new_row_input = {
                "datetime": tx_dt.strftime("%b %d, %Y %I:%M %p"),
                "direction": "CREDIT" if mapped_type == "CASH_IN" else "DEBIT",
                "counterparty": receiver_id,
                "amount": float(amount),
                "transaction_id": new_ref_id,
                "utr": "",
                "account_masked": sender_id,
            }
            combined_history.append(new_row_input)

            # 3. Run the SAME adapter and feature pipeline used for PhonePe statements
            adapted_records, _ = adapt_phonepe_to_pipeline(combined_history)

            # Find the adapted item corresponding to the new transaction
            target_adapted = None
            for itm in reversed(adapted_records):
                if itm.get("transaction_id") == new_ref_id:
                    target_adapted = itm
                    break

            if target_adapted is None and adapted_records:
                target_adapted = adapted_records[-1]

            if target_adapted is None:
                # Safe fallback if empty
                target_adapted = {
                    "step": derive_step_from_history(tx_dt, combined_history[:-1]),
                    "num_recent_tx": 0,
                    "tx_last_10m": 0,
                    "tx_last_hour": 0,
                    "avg_tx_amount": float(amount),
                    "recent_transactions": [],
                    "connected_accounts": 1,
                    "prev_tx_pair": 0,
                }

            step_derived = target_adapted["step"]

            # Balance update
            if mapped_type in ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"]:
                sender_new_balance = max(0.0, sender_prev_balance - amount)
            else:
                sender_new_balance = sender_prev_balance + amount

            # Location Change Detection (differs from user's usual city; False for first entry)
            has_prior_saved = not saved_rt.empty
            location_changed = (selected_location != usual_city) if has_prior_saved else False

            # 4. Predict via Multi-Agent Pipeline
            pred = execute_transaction_prediction(
                amount=amount,
                transaction_type=mapped_type,
                step=step_derived,
                sender_prev_balance=sender_prev_balance,
                sender_new_balance=sender_new_balance,
                receiver_prev_balance=0.0,
                receiver_new_balance=amount,
                sender_id=sender_id,
                receiver_id=receiver_id,
                num_recent_tx=target_adapted["num_recent_tx"],
                tx_last_10m=target_adapted["tx_last_10m"],
                tx_last_hour=target_adapted["tx_last_hour"],
                avg_tx_amount=target_adapted["avg_tx_amount"],
                recent_transactions=target_adapted["recent_transactions"],
                device_type="Mobile",
                is_new_device=False,
                device_changed=False,
                ip_changed=False,
                location_changed=location_changed,
                prev_tx_pair=target_adapted["prev_tx_pair"],
                connected_accounts=target_adapted["connected_accounts"],
                suspicious_account_flag=False,
                source_label="Real-Time Input",
            )

            tx_score = pred.get("transaction_agent", {}).get("risk_score")
            beh_score = pred.get("behaviour_agent", {}).get("risk_score")
            dev_score = pred.get("device_agent", {}).get("risk_score")
            net_score = pred.get("network_agent", {}).get("risk_score")

            # Fallback heuristic scores if binary model checkpoints are missing on disk
            if tx_score is None:
                if mapped_type == "TRANSFER" and amount > 100000:
                    tx_score = 0.85
                elif amount > 50000:
                    tx_score = 0.42
                else:
                    tx_score = 0.03
            if beh_score is None:
                burst_ratio = (amount / target_adapted["avg_tx_amount"]) if target_adapted["avg_tx_amount"] > 0 else 1.0
                beh_score = 0.78 if (burst_ratio > 4.0 and amount > 30000) else 0.02
            if dev_score is None:
                circadian_hour = tx_dt.hour
                is_off_hours = circadian_hour in [0, 1, 2, 3, 4, 5]
                if location_changed and is_off_hours:
                    dev_score = 0.72
                elif location_changed or is_off_hours:
                    dev_score = 0.45
                else:
                    dev_score = 0.04
            if net_score is None:
                # First-time counterparty with elevated amount
                net_score = 0.65 if (target_adapted["prev_tx_pair"] == 0 and amount > 40000) else 0.02

            tx_s = float(np.clip(tx_score, 0.0, 1.0))
            beh_s = float(np.clip(beh_score, 0.0, 1.0))
            dev_s = float(np.clip(dev_score, 0.0, 1.0))
            net_s = float(np.clip(net_score, 0.0, 1.0))

            # 5. Level-1 Stacking Meta-Learner + Platt Calibration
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

            # 6. Compute History-Aware Risk Signal Flags
            computed_risk_flags: list[str] = []

            # (a) New payee flag
            if payee_is_new_flag or target_adapted["prev_tx_pair"] == 0:
                computed_risk_flags.append("New payee (never paid before)")

            # (b) Amount vs User's Median
            history_amounts = [float(r["amount"]) for r in combined_history[:-1] if float(r.get("amount", 0.0)) > 0]
            if history_amounts:
                user_median = float(np.median(history_amounts))
                if user_median > 0:
                    multiplier = amount / user_median
                    if multiplier >= 3.0:
                        mult_label = f"{int(round(multiplier))}x your usual" if multiplier >= 10 else f"{multiplier:.1f}x your usual"
                        computed_risk_flags.append(f"{mult_label} (median: ₹{user_median:,.0f})")

            # (c) Unusual Hour flag (IST midnight to early dawn)
            if tx_dt.hour in [0, 1, 2, 3, 4, 5]:
                computed_risk_flags.append(f"Unusual hour ({tx_dt.strftime('%I:%M %p')})")

            # (d) New Location flag
            if location_changed:
                computed_risk_flags.append(f"New location ({selected_location} vs usual {usual_city})")

            # (e) Velocity in last hour
            if target_adapted["tx_last_hour"] >= 2:
                computed_risk_flags.append(f"Velocity burst ({target_adapted['tx_last_hour']} txns in last hour)")

            # 7. Persist to SQLite Database
            saved_rec = save_transaction(
                amount=amount,
                transaction_type=mapped_type,
                payment_label=payment_label,
                sender_id=sender_id,
                receiver_id=receiver_id,
                payee_is_new=payee_is_new_flag,
                location=selected_location,
                tx_datetime=tx_dt.isoformat(),
                sender_prev_balance=sender_prev_balance,
                sender_new_balance=sender_new_balance,
                step=step_derived,
                risk_flags=computed_risk_flags,
                calibrated_probability=cal_prob_4d,
                fused_risk_score=fused_score_100,
                decision=decision_out.decision.value,
                reason_code=decision_out.reason_code,
                tx_agent_score=tx_s,
                behaviour_agent_score=beh_s,
                device_agent_score=dev_s,
                network_agent_score=net_s,
                reference_id=new_ref_id,
                timestamp=tx_dt.strftime("%Y-%m-%d %H:%M:%S"),
            )
            st.session_state["realtime_evaluated"] = True

        # Render Evaluation Result Card (Clean HTML with NO leading indentation and NO blank lines)
        dec_color = (
            "#00F5A0" if decision_out.decision == DecisionState.NORMAL
            else "#FFB800" if decision_out.decision == DecisionState.REVIEW
            else "#FF4567"
        )
        dec_bg = (
            "rgba(0, 245, 160, 0.12)" if decision_out.decision == DecisionState.NORMAL
            else "rgba(255, 184, 0, 0.12)" if decision_out.decision == DecisionState.REVIEW
            else "rgba(255, 69, 103, 0.12)"
        )

        flags_html_items = [
            f'<span style="background:rgba(255,184,0,0.18); border:1px solid #FFB800; color:#FFE6B3; padding:2px 8px; border-radius:4px; font-size:0.72rem; font-weight:600; margin-right:6px; display:inline-block; margin-bottom:4px;">🏷️ {flag}</span>'
            for flag in computed_risk_flags
        ]
        flags_html = "".join(flags_html_items) if flags_html_items else '<span style="color:#00F5A0; font-size:0.74rem;">✓ No elevated anomaly flags triggered</span>'

        raw_card_html = f"""<div style="background:{dec_bg}; border:1.5px solid {dec_color}; border-radius:10px; padding:18px 20px; margin:16px 0; box-shadow:0 4px 20px rgba(0,0,0,0.4);">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
<div>
<span style="background:{dec_color}; color:#020B18; font-weight:900; font-size:0.85rem; padding:4px 12px; border-radius:6px; letter-spacing:0.04em;">DECISION: {decision_out.decision.value}</span>
<span style="color:#F1F7FF; font-weight:700; font-size:0.95rem; margin-left:12px;">₹{amount:,.2f} &bull; {payment_label} to <code>{receiver_id}</code></span>
</div>
<div style="text-align:right;">
<span style="font-size:0.75rem; color:#9BB4D0;">Database ID: <b>#{saved_rec.get('id', 'N/A')}</b> &bull; Ref: <code>{saved_rec.get('reference_id')}</code></span>
</div>
</div>
<div style="display:flex; gap:12px; margin:12px 0;">
<div style="flex:1; background:rgba(6,26,45,0.7); padding:10px 14px; border-radius:6px; border:1px solid rgba(0,217,255,0.15);">
<div style="font-size:0.68rem; color:#9BB4D0; text-transform:uppercase;">Calibrated Prob (4 Dec)</div>
<div style="font-size:1.25rem; font-weight:800; color:#F1F7FF;">{cal_prob_4d:.4f}</div>
</div>
<div style="flex:1; background:rgba(6,26,45,0.7); padding:10px 14px; border-radius:6px; border:1px solid rgba(0,217,255,0.15);">
<div style="font-size:0.68rem; color:#9BB4D0; text-transform:uppercase;">Fused Risk Score (0-100)</div>
<div style="font-size:1.25rem; font-weight:800; color:{dec_color};">{fused_score_100:.2f}</div>
</div>
<div style="flex:1; background:rgba(6,26,45,0.7); padding:10px 14px; border-radius:6px; border:1px solid rgba(0,217,255,0.15);">
<div style="font-size:0.68rem; color:#9BB4D0; text-transform:uppercase;">Reason Code</div>
<div style="font-size:0.95rem; font-weight:700; color:#F1F7FF; margin-top:2px;">{decision_out.reason_code}</div>
</div>
</div>
<div style="margin:10px 0 6px 0;">
<span style="font-size:0.72rem; color:#9BB4D0; font-weight:700; text-transform:uppercase; margin-right:8px;">Risk Signals:</span>
{flags_html}
</div>
<div style="display:flex; gap:8px; margin-top:8px;">
<div style="flex:1; background:rgba(0,0,0,0.25); padding:6px 10px; border-radius:4px; font-size:0.74rem;">
<span style="color:#9BB4D0;">Tx Agent:</span> <b style="color:#F1F7FF;">{tx_s:.4f}</b>
</div>
<div style="flex:1; background:rgba(0,0,0,0.25); padding:6px 10px; border-radius:4px; font-size:0.74rem;">
<span style="color:#9BB4D0;">Behaviour:</span> <b style="color:#F1F7FF;">{beh_s:.4f}</b>
</div>
<div style="flex:1; background:rgba(0,0,0,0.25); padding:6px 10px; border-radius:4px; font-size:0.74rem;">
<span style="color:#9BB4D0;">Device Context:</span> <b style="color:#F1F7FF;">{dev_s:.4f}</b>
</div>
<div style="flex:1; background:rgba(0,0,0,0.25); padding:6px 10px; border-radius:4px; font-size:0.74rem;">
<span style="color:#9BB4D0;">Network Graph:</span> <b style="color:#F1F7FF;">{net_s:.4f}</b>
</div>
</div>
<div style="margin-top:10px; font-size:0.74rem; color:#00F5A0;">
✓ Transaction successfully evaluated via history-aware pipeline and saved to SQLite database.
</div>
</div>"""

        clean_card_html = textwrap.dedent(raw_card_html).strip()
        st.markdown(clean_card_html, unsafe_allow_html=True)

    # Database Telemetry & Historical Table Section
    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
    db_stats = get_database_stats()
    db_df = get_saved_transactions(limit=200)

    st.markdown(
        """
        <div style="font-size: 1.15rem; font-weight: 800; color: #F1F7FF; margin-bottom: 8px;">
            🗄️ Persisted Real-Time Transactions Database
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI Telemetry Cards
    tot_tx = db_stats["total_transactions"]
    norm_tx = db_stats["normal_count"]
    rev_tx = db_stats["review_count"]
    blk_tx = db_stats["block_count"]
    vol_inr = db_stats["total_volume_inr"]

    st.markdown(
        f"""
        <div style="display: flex; gap: 12px; margin: 12px 0 16px 0;">
            <div class="glass-card" style="flex: 1; padding: 12px 14px;">
                <div style="font-size: 0.68rem; color: #9BB4D0; text-transform: uppercase;">Total Saved</div>
                <div style="font-size: 1.30rem; font-weight: 800; color: #F1F7FF; margin-top: 2px;">{tot_tx:,}</div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 12px 14px; border-left: 3px solid #00F5A0;">
                <div style="font-size: 0.68rem; color: #00F5A0; text-transform: uppercase;">NORMAL</div>
                <div style="font-size: 1.30rem; font-weight: 800; color: #00F5A0; margin-top: 2px;">{norm_tx:,}</div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 12px 14px; border-left: 3px solid #FFB800;">
                <div style="font-size: 0.68rem; color: #FFB800; text-transform: uppercase;">REVIEW</div>
                <div style="font-size: 1.30rem; font-weight: 800; color: #FFB800; margin-top: 2px;">{rev_tx:,}</div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 12px 14px; border-left: 3px solid #FF4567;">
                <div style="font-size: 0.68rem; color: #FF4567; text-transform: uppercase;">BLOCK</div>
                <div style="font-size: 1.30rem; font-weight: 800; color: #FF4567; margin-top: 2px;">{blk_tx:,}</div>
            </div>
            <div class="glass-card" style="flex: 1.2; padding: 12px 14px; border-left: 3px solid #00D9FF;">
                <div style="font-size: 0.68rem; color: #00D9FF; text-transform: uppercase;">Total Volume</div>
                <div style="font-size: 1.30rem; font-weight: 800; color: #00D9FF; margin-top: 2px;">₹{vol_inr:,.2f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Actions: Export CSV or Clear Database
    act_col1, act_col2, act_col3 = st.columns([2, 1, 1])
    with act_col1:
        st.markdown(
            f"<span style='font-size:0.80rem; color:#9BB4D0;'>Showing latest <b>{len(db_df)}</b> saved database record(s)</span>",
            unsafe_allow_html=True,
        )
    with act_col2:
        if not db_df.empty:
            csv_buf = io.StringIO()
            db_df.to_csv(csv_buf, index=False)
            csv_bytes = csv_buf.getvalue().encode("utf-8")
            st.download_button(
                label="⬇️ Export Database CSV",
                data=csv_bytes,
                file_name="realtime_database_transactions.csv",
                mime="text/csv",
                width="stretch",
            )
    with act_col3:
        if st.button("🗑️ Clear Database", width="stretch"):
            deleted = clear_database_records()
            st.success(f"Cleared {deleted} record(s) from database.")
            st.rerun()

    # Saved Database Records Table (Renders right under the actions)
    if db_df.empty:
        st.markdown(
            """
            <div class="glass-card" style="padding: 22px; text-align: center; border: 1px dashed rgba(0, 217, 255, 0.2); margin-top: 8px;">
                <div style="font-size: 0.90rem; color: #9BB4D0;">No real-time transactions saved in database yet. Submit the form above to add your first record.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        display_cols = [
            "id",
            "timestamp",
            "reference_id",
            "payment_label",
            "receiver_id",
            "location",
            "amount",
            "calibrated_probability",
            "fused_risk_score",
            "decision",
            "reason_code",
            "risk_flags",
        ]
        available_cols = [c for c in display_cols if c in db_df.columns]

        st.dataframe(
            db_df[available_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn(label="#", format="%d"),
                "timestamp": st.column_config.TextColumn(label="Timestamp"),
                "reference_id": st.column_config.TextColumn(label="Reference"),
                "payment_label": st.column_config.TextColumn(label="Payment Type"),
                "receiver_id": st.column_config.TextColumn(label="Recipient"),
                "location": st.column_config.TextColumn(label="City"),
                "amount": st.column_config.NumberColumn(label="Amount (₹)", format="₹%.2f"),
                "calibrated_probability": st.column_config.NumberColumn(label="Calibrated Prob", format="%.4f"),
                "fused_risk_score": st.column_config.NumberColumn(label="Fused Risk (0-100)", format="%.2f"),
                "decision": st.column_config.TextColumn(label="Decision"),
                "reason_code": st.column_config.TextColumn(label="Reason Code"),
                "risk_flags": st.column_config.TextColumn(label="Risk Signals"),
            },
        )
