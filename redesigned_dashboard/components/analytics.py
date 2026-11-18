from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from redesigned_dashboard.services.history_service import (
    clear_history,
    export_history_csv,
    get_history_df,
)
from redesigned_dashboard.services.model_loader import (
    load_benchmark_test_predictions,
)


def render_analytics_page() -> None:
    """Render Page 5: Analytics and Prediction History, keeping manual predictions strictly separate from benchmark results."""
    st.markdown(
        """
        <div class="header-container">
            <div class="header-title">
                <span>📈 Analytics & Prediction History</span>
            </div>
            <div class="header-subtitle">
                Inspect and export session-based interactive predictions evaluated during the active session alongside the authoritative PaySim test benchmark.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_session, tab_benchmark = st.tabs([
        "📝 Interactive Session Predictions",
        "🔬 PaySim Benchmark Test Records (89,466 Rows)",
    ])

    # =================================================================
    # TAB 1: Session-Based Interactive Predictions
    # =================================================================
    with tab_session:
        st.markdown("### Interactive Session Prediction History")
        st.caption("Transactions submitted via the Interactive Prediction form or Quick Presets during the current session.")

        session_df = get_history_df()

        if session_df.empty:
            st.info(
                "ℹ️ No interactive transactions have been evaluated yet in this session. "
                "Go to **Page 2: Interactive Prediction** to submit payment payloads, or load a scenario from the sidebar."
            )
        else:
            # Filters
            f_col1, f_col2, f_col3 = st.columns([1.3, 1.3, 1.6])

            with f_col1:
                decision_filter = st.selectbox(
                    "Filter by Decision Tier:",
                    ["ALL", "NORMAL", "REVIEW", "BLOCK"],
                    key="hist_dec_filter",
                )

            with f_col2:
                source_filter = st.selectbox(
                    "Filter by Source:",
                    ["ALL"] + sorted(session_df["source"].unique().tolist()),
                    key="hist_src_filter",
                )

            with f_col3:
                search_query = st.text_input(
                    "Search Account / Ref ID:",
                    "",
                    key="hist_search_query",
                    placeholder="Search by ID...",
                )

            # Apply filters
            filtered_session_df: Any = session_df.copy()
            if decision_filter != "ALL":
                filtered_session_df = filtered_session_df[filtered_session_df["decision"] == decision_filter]
            if source_filter != "ALL":
                filtered_session_df = filtered_session_df[filtered_session_df["source"] == source_filter]
            if search_query.strip():
                q = search_query.strip()
                filtered_session_df = filtered_session_df[
                    filtered_session_df["sender_id"].str.contains(q, case=False, na=False, regex=False)
                    | filtered_session_df["receiver_id"].str.contains(q, case=False, na=False, regex=False)
                    | filtered_session_df["reference_id"].str.contains(q, case=False, na=False, regex=False)
                ]

            hdr_c1, hdr_c2 = st.columns([3, 1])
            with hdr_c1:
                st.markdown(
                    f"Displaying **{len(filtered_session_df):,}** of **{len(session_df):,}** session predictions:"
                )
            with hdr_c2:
                session_csv = (
                    filtered_session_df.to_csv(index=False).encode("utf-8")
                    if not filtered_session_df.empty
                    else b""
                )
                st.download_button(
                    label="📥 Export Matching CSV",
                    data=session_csv,
                    file_name="interactive_upi_prediction_history.csv",
                    mime="text/csv",
                    width="stretch",
                    disabled=filtered_session_df.empty,
                    help=f"Download all {len(filtered_session_df):,} matching session prediction records",
                )

            if filtered_session_df.empty:
                st.warning("⚠️ No session transactions match the selected filter criteria. Try adjusting your filters.")
            else:
                # Display Table
                st.dataframe(
                    filtered_session_df,
                    column_config={
                        "timestamp": st.column_config.TextColumn("Timestamp"),
                        "reference_id": st.column_config.TextColumn("Ref ID"),
                        "amount": st.column_config.NumberColumn("Amount", format="₹%.2f"),
                        "type": st.column_config.TextColumn("Type"),
                        "risk_percentage": st.column_config.NumberColumn("Calibrated Risk %", format="%.2f%%"),
                        "calibrated_probability": st.column_config.NumberColumn("Calibrated Prob", format="%.4f"),
                        "fusion_risk": st.column_config.NumberColumn("Raw Fusion", format="%.4f"),
                        "transaction_risk": st.column_config.NumberColumn("Tx Risk", format="%.4f"),
                        "behaviour_risk": st.column_config.NumberColumn("Beh Risk", format="%.4f"),
                        "device_risk": st.column_config.NumberColumn("Dev Risk", format="%.4f"),
                        "network_risk": st.column_config.NumberColumn("Net Risk", format="%.4f"),
                        "decision": st.column_config.TextColumn("Decision"),
                        "reason_code": st.column_config.TextColumn("Reason Code"),
                    },
                    width="stretch",
                    hide_index=True,
                )

            c_clear, _ = st.columns([1, 4])
            with c_clear:
                if st.button("🗑️ Clear Session History", type="secondary"):
                    clear_history()
                    st.rerun()

    # =================================================================
    # TAB 2: PaySim Benchmark Test Records (Strictly Quarantined)
    # =================================================================
    with tab_benchmark:
        st.markdown("### Quarantined PaySim Test Benchmark (Steps 632–743)")
        st.caption(
            "This table contains the complete offline evaluation partition of 89,466 PaySim transactions. "
            "These records are strictly quarantined and preserved separate from user-submitted predictions."
        )

        benchmark_df = load_benchmark_test_predictions()
        if benchmark_df is None:
            st.error("Benchmark test predictions not found at `artifacts/predictions/final_test_predictions.csv`.")
            return

        bench_cols = [
            "step",
            "nameOrig",
            "nameDest",
            "amount",
            "risk_score_pct",
            "risk_score",
            "decision",
            "reason_code",
            "transaction_risk",
            "behaviour_risk",
            "device_risk",
            "network_risk",
            "fusion_risk",
            "isFraud",
        ]
        avail_cols = [c for c in bench_cols if c in benchmark_df.columns]

        b_c1, b_c2, b_c3, b_c4 = st.columns([1.2, 1.2, 1.4, 1.0])
        with b_c1:
            bench_dec = st.selectbox(
                "Filter Benchmark by Decision:",
                ["ALL", "NORMAL", "REVIEW", "BLOCK"],
                key="bench_dec_filter",
            )
        with b_c2:
            bench_gt = st.selectbox(
                "Filter Benchmark by Ground Truth (isFraud):",
                ["ALL", "Fraud Only (isFraud=1)", "Genuine Only (isFraud=0)"],
                key="bench_gt_filter",
            )
        with b_c3:
            bench_acc = st.text_input(
                "Search Benchmark Account:",
                "",
                key="bench_acc_search",
                placeholder="nameOrig or nameDest...",
            )

        filtered_bench: Any = benchmark_df
        if bench_dec != "ALL":
            filtered_bench = filtered_bench[filtered_bench["decision"] == bench_dec]
        if bench_gt == "Fraud Only (isFraud=1)":
            filtered_bench = filtered_bench[filtered_bench["isFraud"] == 1]
        elif bench_gt == "Genuine Only (isFraud=0)":
            filtered_bench = filtered_bench[filtered_bench["isFraud"] == 0]
        if bench_acc.strip():
            acc = bench_acc.strip()
            filtered_bench = filtered_bench[
                filtered_bench["nameOrig"].str.contains(acc, case=False, na=False, regex=False)
                | filtered_bench["nameDest"].str.contains(acc, case=False, na=False, regex=False)
            ]

        total_bench = len(benchmark_df)
        match_bench = len(filtered_bench)
        visible_bench = min(500, match_bench)
        fraud_in_selection = int((filtered_bench["isFraud"] == 1).sum()) if match_bench > 0 else 0

        with b_c4:
            st.write("")
            st.write("")
            bench_csv = (
                filtered_bench[avail_cols].to_csv(index=False).encode("utf-8")
                if match_bench > 0
                else b""
            )
            st.download_button(
                label="📥 Export Matching CSV",
                data=bench_csv,
                file_name=f"paysim_benchmark_filtered_{match_bench}_records.csv",
                mime="text/csv",
                width="stretch",
                disabled=(match_bench == 0),
                help=f"Download all {match_bench:,} matching benchmark records (not just the {visible_bench} preview rows)",
            )

        st.markdown(
            f'<div style="background:var(--bg-card); border:1px solid var(--border-card); border-radius:6px; padding:8px 14px; margin-bottom:12px; font-size:0.85rem;">'
            f'<span>Quarantined Benchmark Records: <b>{total_bench:,}</b></span> &nbsp;|&nbsp; '
            f'<span>Matching Filtered: <b style="color:#00D9FF;">{match_bench:,}</b></span> &nbsp;|&nbsp; '
            f'<span>Currently Displayed: <b style="color:#00F5A0;">{visible_bench:,}</b></span> &nbsp;|&nbsp; '
            f'<span>Frauds in Filter: <b style="color:#FF4567;">{fraud_in_selection:,}</b></span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if match_bench == 0:
            st.warning("⚠️ No quarantined benchmark records match the selected filter criteria. Try adjusting your decision or search filters.")
        else:
            st.dataframe(
                filtered_bench[avail_cols].head(500),
                column_config={
                    "amount": st.column_config.NumberColumn("Amount", format="₹%.2f"),
                    "risk_score_pct": st.column_config.NumberColumn("Risk %", format="%.2f%%"),
                    "risk_score": st.column_config.NumberColumn("Calibrated Prob", format="%.4f"),
                    "fusion_risk": st.column_config.NumberColumn("Raw Fusion", format="%.4f"),
                    "transaction_risk": st.column_config.NumberColumn("Tx Risk", format="%.4f"),
                    "behaviour_risk": st.column_config.NumberColumn("Beh Risk", format="%.4f"),
                    "device_risk": st.column_config.NumberColumn("Dev Risk", format="%.4f"),
                    "network_risk": st.column_config.NumberColumn("Net Risk", format="%.4f"),
                    "isFraud": st.column_config.TextColumn("Ground Truth"),
                },
                width="stretch",
                hide_index=True,
            )
            if match_bench > 500:
                st.caption(f"Displaying top {visible_bench:,} of {match_bench:,} matching records for optimal UI rendering performance. Use 'Export Matching CSV' above to download the full {match_bench:,} dataset.")
