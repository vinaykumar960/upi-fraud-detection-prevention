from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from redesigned_dashboard.services.history_service import get_history_df
from redesigned_dashboard.services.model_loader import (
    load_benchmark_step_timeseries,
    load_benchmark_test_predictions,
    load_decision_config,
    load_final_test_metrics,
)


def render_executive_dashboard() -> None:
    """Render Page 1: Executive Dashboard with authoritative test evaluation metrics, interactive charts, and live threat panel."""
    metrics_data = load_final_test_metrics()
    decision_cfg = load_decision_config()

    if metrics_data is None:
        st.error(
            "Evaluation artifacts not found. Please ensure `artifacts/metrics/final_test_metrics.json` exists."
        )
        return

    # Extract exact authoritative metrics (loaded directly from cached JSON in <1ms)
    ds = metrics_data.get("dataset_statistics", {})
    total_tx = int(ds.get("total_test_transactions", 89466))
    total_frauds = int(ds.get("total_frauds", 1252))
    total_genuine = int(ds.get("total_genuine", 88214))
    base_rate = float(ds.get("fraud_base_rate", total_frauds / total_tx if total_tx else 0.0))
    min_step = int(ds.get("minimum_step", 632))
    max_step = int(ds.get("maximum_step", 743))

    # Model metrics
    pm = metrics_data.get("calibrated_probability_metrics", {})
    pr_auc = float(pm.get("pr_auc", 0.3976))
    roc_auc = float(pm.get("roc_auc", 0.9376))
    brier_score = float(pm.get("brier_score", 0.0117))
    log_loss = float(pm.get("log_loss", 0.0493))

    # System-level actionable alert metrics (REVIEW + BLOCK)
    sys_metrics = metrics_data.get("system_level_fraud_detection", {})
    precision = float(sys_metrics.get("precision", 0.2863))
    recall = float(sys_metrics.get("recall", 0.4712))
    f1_score_val = float(sys_metrics.get("f1", 0.3562))
    alert_vol = int(sys_metrics.get("alert_volume", 2061))
    alert_pct = float(sys_metrics.get("alert_percentage", 2.30))
    tp = int(sys_metrics.get("tp", 590))
    fp = int(sys_metrics.get("fp", 1471))
    tn = int(sys_metrics.get("tn", 86743))
    fn = int(sys_metrics.get("fn", 662))

    # Decision states breakdown
    dec_states = metrics_data.get("decision_states", {})
    normal_data = dec_states.get("NORMAL", {})
    review_data = dec_states.get("REVIEW", {})
    block_data = dec_states.get("BLOCK", {})

    normal_tx = int(normal_data.get("transactions", 87405))
    review_tx = int(review_data.get("transactions", 770))
    block_tx = int(block_data.get("transactions", 1291))

    normal_pct = float(normal_data.get("percentage", 97.70))
    review_pct = float(review_data.get("percentage", 0.86))
    block_pct = float(block_data.get("percentage", 1.44))

    normal_frauds = int(normal_data.get("fraud_count", 662))
    review_frauds = int(review_data.get("fraud_count", 104))
    block_frauds = int(block_data.get("fraud_count", 486))

    # -----------------------------------------------------------------
    # Layout: Center Main Dashboard (70%) + Right Threat Intel Panel (30%)
    # -----------------------------------------------------------------
    col_main, col_alerts = st.columns([2.3, 1.0])

    with col_main:
        # Header Scope Banner
        st.markdown(
            f"""
            <div class="header-container">
                <div class="header-title">
                    <svg width="28" height="32" viewBox="0 0 38 42" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M19 2L35 7.5V19.5C35 29 28 37.5 19 40.5C10 37.5 3 29 3 19.5V7.5L19 2Z" fill="#061A2D" stroke="#00D9FF" stroke-width="2"/>
                        <circle cx="19" cy="18" r="3" fill="#00D9FF"/>
                    </svg>
                    <span>Executive Cybersecurity Dashboard</span>
                </div>
                <div class="header-subtitle">
                    Integrated Multi-Agent AI Evaluation on the quarantined PaySim benchmark test partition (Steps {min_step}–{max_step}).
                </div>
                <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:12px;">
                    <div class="scope-pill">
                        <span class="pulse-dot"></span>
                        <span>Quarantined Test Split: Steps {min_step}–{max_step} ({total_tx:,} Transactions)</span>
                    </div>
                    <div class="scope-pill success">
                        <span>🔒 Zero Data Leakage Enforced</span>
                    </div>
                    <div class="scope-pill warning">
                        <span>⚖️ Operational Policy: Review = 0.0900 | Block = 0.1520</span>
                    </div>
                    <div class="scope-pill purple">
                        <span>📊 Platt Calibrated Probability (p)</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # -----------------------------------------------------------------
        # Primary KPI Glowing Cards Grid (Reference Layout)
        # -----------------------------------------------------------------
        st.markdown("### 1. Key Evaluation Metrics")
        kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)

        with kpi_c1:
            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 3px solid #00D9FF; box-shadow: inset 3px 0 10px rgba(0, 217, 255, 0.2);">
                    <div class="glass-card-title">Total Evaluated</div>
                    <div class="glass-card-value" style="color:#00D9FF;">{total_tx:,}</div>
                    <div class="glass-card-sub">Steps {min_step} to {max_step} Horizon</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c2:
            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 3px solid #FF4567; box-shadow: inset 3px 0 10px rgba(255, 69, 103, 0.2);">
                    <div class="glass-card-title">Total Fraud Cases</div>
                    <div class="glass-card-value" style="color:#FF4567;">{total_frauds:,}</div>
                    <div class="glass-card-sub">Base rate: {base_rate:.2%} ({total_frauds:,}/{total_tx:,})</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c3:
            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 3px solid #00F5A0; box-shadow: inset 3px 0 10px rgba(0, 245, 160, 0.2);">
                    <div class="glass-card-title">Integrated Recall</div>
                    <div class="glass-card-value" style="color:#00F5A0;">{recall*100:.2f}%</div>
                    <div class="glass-card-sub"><b>{tp:,} frauds intercepted</b> ({tp:,}/{total_frauds:,})</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c4:
            enrichment = precision / base_rate if base_rate > 0 else 0
            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 3px solid #A855F7; box-shadow: inset 3px 0 10px rgba(168, 85, 247, 0.2);">
                    <div class="glass-card-title">Alert Precision</div>
                    <div class="glass-card-value" style="color:#A855F7;">{precision*100:.2f}%</div>
                    <div class="glass-card-sub"><b>{enrichment:.1f}× concentration</b> over base rate</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Secondary KPI Row
        kpi2_c1, kpi2_c2, kpi2_c3, kpi2_c4 = st.columns(4)
        with kpi2_c1:
            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 3px solid #00D9FF;">
                    <div class="glass-card-title">Integrated PR-AUC</div>
                    <div class="glass-card-value" style="color:#00D9FF;">{pr_auc:.4f}</div>
                    <div class="glass-card-sub">Multi-Agent Fusion Pipeline</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi2_c2:
            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 3px solid #168BFF;">
                    <div class="glass-card-title">Integrated ROC-AUC</div>
                    <div class="glass-card-value" style="color:#168BFF;">{roc_auc:.4f}</div>
                    <div class="glass-card-sub">Receiver Operating Characteristic</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi2_c3:
            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 3px solid #00F5A0;">
                    <div class="glass-card-title">Alert Rate</div>
                    <div class="glass-card-value" style="color:#00F5A0;">{alert_pct:.2f}%</div>
                    <div class="glass-card-sub">{alert_vol:,} alerts (Simulated Step-Up or Block)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi2_c4:
            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 3px solid #FF4567;">
                    <div class="glass-card-title">Log Loss</div>
                    <div class="glass-card-value" style="color:#FF4567;">{log_loss:.6f}</div>
                    <div class="glass-card-sub">Cross-Entropy Calibration Loss</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            "📌 <b>Pipeline Evaluation Context:</b> Metrics reflect the full integrated Multi-Agent Pipeline (Level-1 Logistic Fusion + Platt Calibration) on the quarantined PaySim test partition (Steps 632–743, 89,466 transactions). "
            "In isolation, the standalone Level-0 Transaction Agent achieves PR-AUC 0.4424 and ROC-AUC 0.9383. See <i>Page 6: Model Information & Governance</i> for standalone per-agent metrics."
        )

        st.markdown("---")

        # -----------------------------------------------------------------
        # Multi-Agent Decision Workflow Visualization (Connected Nodes & Arrows)
        # -----------------------------------------------------------------
        st.markdown("### 2. Multi-Agent Decision Architecture Workflow")
        st.caption("End-to-end evaluation flow from complementary specialist agents through Level-1 Meta-Learner, Platt calibration, and deterministic tri-state policy.")

        st.markdown(
            """
            <div class="workflow-pipeline">
                <div class="wf-node" style="border-top:3px solid #00D9FF;">
                    <div style="font-size:0.65rem; color:#00D9FF; font-weight:700;">AGENT 1</div>
                    <div style="font-weight:700; color:#F1F7FF; font-size:0.82rem;">Transaction</div>
                    <div style="font-size:0.68rem; color:#9BB4D0;">XGBoost (Tabular)</div>
                    <div style="font-size:0.65rem; color:#00D9FF; margin-top:2px;">W: +14.3944</div>
                </div>
                <div class="wf-arrow">➔</div>
                <div class="wf-node" style="border-top:3px solid #A855F7;">
                    <div style="font-size:0.65rem; color:#A855F7; font-weight:700;">AGENT 2</div>
                    <div style="font-weight:700; color:#F1F7FF; font-size:0.82rem;">Behaviour</div>
                    <div style="font-size:0.68rem; color:#9BB4D0;">PyTorch GRU</div>
                    <div style="font-size:0.65rem; color:#A855F7; margin-top:2px;">W: +0.4547</div>
                </div>
                <div class="wf-arrow">➔</div>
                <div class="wf-node" style="border-top:3px solid #168BFF;">
                    <div style="font-size:0.65rem; color:#168BFF; font-weight:700;">AGENT 3</div>
                    <div style="font-weight:700; color:#F1F7FF; font-size:0.82rem;">Device Context</div>
                    <div style="font-size:0.68rem; color:#9BB4D0;">Hybrid 70:30</div>
                    <div style="font-size:0.65rem; color:#168BFF; margin-top:2px;">W: +0.1562</div>
                </div>
                <div class="wf-arrow">➔</div>
                <div class="wf-node" style="border-top:3px solid #00F5A0;">
                    <div style="font-size:0.65rem; color:#00F5A0; font-weight:700;">AGENT 4</div>
                    <div style="font-weight:700; color:#F1F7FF; font-size:0.82rem;">Network</div>
                    <div style="font-size:0.68rem; color:#9BB4D0;">GraphSAGE</div>
                    <div style="font-size:0.65rem; color:#00F5A0; margin-top:2px;">W: -2.7577</div>
                </div>
                <div class="wf-arrow">➔</div>
                <div class="wf-node" style="border-top:3px solid #00D9FF; background:rgba(0,217,255,0.08);">
                    <div style="font-size:0.65rem; color:#00D9FF; font-weight:700;">LEVEL 1</div>
                    <div style="font-weight:700; color:#F1F7FF; font-size:0.82rem;">Fusion Model</div>
                    <div style="font-size:0.68rem; color:#9BB4D0;">Logistic L2</div>
                    <div style="font-size:0.65rem; color:#00D9FF; margin-top:2px;">Raw Risk (s)</div>
                </div>
                <div class="wf-arrow">➔</div>
                <div class="wf-node" style="border-top:3px solid #00F5A0; background:rgba(0,245,160,0.08);">
                    <div style="font-size:0.65rem; color:#00F5A0; font-weight:700;">CALIBRATION</div>
                    <div style="font-weight:700; color:#F1F7FF; font-size:0.82rem;">Platt Sigmoid</div>
                    <div style="font-size:0.68rem; color:#9BB4D0;">Empirical Base</div>
                    <div style="font-size:0.65rem; color:#00F5A0; margin-top:2px;">Prob (p)</div>
                </div>
                <div class="wf-arrow">➔</div>
                <div class="wf-node" style="border-top:3px solid #FF4567; background:rgba(255,69,103,0.08);">
                    <div style="font-size:0.65rem; color:#FF4567; font-weight:700;">DECISION</div>
                    <div style="font-weight:700; color:#F1F7FF; font-size:0.82rem;">Tri-State Policy</div>
                    <div style="font-size:0.68rem; color:#9BB4D0;">0.0900 / 0.1520</div>
                    <div style="font-size:0.65rem; color:#FF4567; margin-top:2px;">NORMAL/REV/BLOCK</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # -----------------------------------------------------------------
        # Transaction Trend & Distribution Charts (Reference Layout)
        # -----------------------------------------------------------------
        st.markdown("### 3. Chronological Transaction Trend & Fraud Distribution")
        trend_c1, trend_c2 = st.columns([1.5, 1.0])

        with trend_c1:
            st.markdown("**Transaction Volume & Fraud Interceptions Over Time**")
            step_ts = load_benchmark_step_timeseries()

            if not step_ts.empty:
                trend_fig = go.Figure()
                # Total transaction volume area
                trend_fig.add_trace(
                    go.Scatter(
                        x=step_ts["step"],
                        y=step_ts["total_tx"],
                        name="Total Transactions",
                        mode="lines",
                        line=dict(color="#00D9FF", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(0, 217, 255, 0.10)",
                        hovertemplate="Step %{x}<br>Total Tx: %{y:,}<extra></extra>",
                    )
                )
                # Intercepted fraud cases
                trend_fig.add_trace(
                    go.Scatter(
                        x=step_ts["step"],
                        y=step_ts["fraud_tx"],
                        name="Fraud Cases",
                        mode="lines+markers",
                        line=dict(color="#FF4567", width=2),
                        marker=dict(size=4, color="#FF4567"),
                        yaxis="y2",
                        hovertemplate="Step %{x}<br>Fraud Cases: %{y:,}<extra></extra>",
                    )
                )

                trend_fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    margin=dict(l=10, r=10, t=20, b=10),
                    xaxis=dict(
                        title=dict(text="Chronological Step (Hourly Horizon 632–743)", font=dict(color="#9BB4D0", size=11)),
                        tickfont=dict(color="#9BB4D0", size=10),
                        gridcolor="rgba(0, 217, 255, 0.12)",
                    ),
                    yaxis=dict(
                        title=dict(text="Transaction Volume", font=dict(color="#00D9FF", size=11)),
                        tickfont=dict(color="#9BB4D0", size=10),
                        gridcolor="rgba(0, 217, 255, 0.12)",
                    ),
                    yaxis2=dict(
                        title=dict(text="Fraud Cases", font=dict(color="#FF4567", size=11)),
                        tickfont=dict(color="#FF4567", size=10),
                        overlaying="y",
                        side="right",
                        showgrid=False,
                    ),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1,
                        font=dict(color="#F1F7FF", size=10),
                    ),
                )
                st.plotly_chart(trend_fig, width="stretch")
            else:
                st.info("Time-series data could not be loaded from benchmark artifacts.")

        with trend_c2:
            st.markdown("**Transaction Distribution by Class**")
            donut_fig = go.Figure(
                data=[
                    go.Pie(
                        labels=["Genuine Transactions", "Fraudulent Transactions"],
                        values=[total_genuine, total_frauds],
                        hole=0.64,
                        marker=dict(
                            colors=["#00F5A0", "#FF4567"],
                            line=dict(color="#020B18", width=2),
                        ),
                        textinfo="percent",
                        textfont=dict(color="#020B18", size=11, family="Inter", weight="bold"),
                        hoverinfo="label+value+percent",
                    )
                ]
            )
            donut_fig.update_layout(
                annotations=[
                    dict(
                        text=f"<b>{total_tx:,}</b><br><span style='font-size:11px;color:#9BB4D0;'>Total Test Tx</span>",
                        x=0.5,
                        y=0.5,
                        font_size=15,
                        font_color="#F1F7FF",
                        showarrow=False,
                    )
                ],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=-0.2,
                    xanchor="center",
                    x=0.5,
                    font=dict(color="#9BB4D0", size=10),
                ),
                height=300,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(donut_fig, width="stretch")

        st.markdown("---")

        # -----------------------------------------------------------------
        # Model Performance Comparison Chart
        # -----------------------------------------------------------------
        st.markdown("### 4. Specialist Agent vs Integrated Pipeline Performance")
        st.caption("Authoritative evaluation of standalone Level-0 models vs the integrated Level-1 Multi-Agent System on test splits.")

        perf_categories = [
            "1. Transaction Agent (XGBoost)",
            "2. Behaviour Agent (GRU)",
            "3. Device Agent (Hybrid)",
            "4. Network Agent (GraphSAGE)",
            "★ Integrated Multi-Agent Pipeline",
        ]
        pr_auc_values = [0.4424, 0.0137, 0.0311, 0.0497, 0.3976]
        roc_auc_values = [0.9383, 0.3719, 0.5582, 0.6386, 0.9376]

        perf_fig = go.Figure()
        perf_fig.add_trace(
            go.Bar(
                name="PR-AUC",
                y=perf_categories,
                x=pr_auc_values,
                orientation="h",
                marker=dict(color="#00D9FF", line=dict(color="rgba(0,217,255,0.8)", width=1)),
                text=[f"{v:.4f}" for v in pr_auc_values],
                textposition="inside",
                textfont=dict(color="#020B18", size=10, weight="bold"),
            )
        )
        perf_fig.add_trace(
            go.Bar(
                name="ROC-AUC",
                y=perf_categories,
                x=roc_auc_values,
                orientation="h",
                marker=dict(color="#A855F7", line=dict(color="rgba(168,85,247,0.8)", width=1)),
                text=[f"{v:.4f}" for v in roc_auc_values],
                textposition="inside",
                textfont=dict(color="#020B18", size=10, weight="bold"),
            )
        )

        perf_fig.update_layout(
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(
                title=dict(text="Metric Value (0.0 to 1.0)", font=dict(color="#9BB4D0", size=11)),
                tickfont=dict(color="#9BB4D0", size=10),
                gridcolor="rgba(0, 217, 255, 0.12)",
                range=[0, 1.05],
            ),
            yaxis=dict(
                tickfont=dict(color="#F1F7FF", size=11),
                autorange="reversed",
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(color="#F1F7FF", size=10),
            ),
        )
        st.plotly_chart(perf_fig, width="stretch")

        st.markdown("---")

        # -----------------------------------------------------------------
        # Model Comparison & Reliability Tables
        # -----------------------------------------------------------------
        st.markdown("### 5. Benchmark Generalization & Confusion Matrix")
        t_c1, t_c2 = st.columns([1.1, 0.9])

        with t_c1:
            st.markdown("**Held-Out Validation vs Quarantined Final Test**")
            comp = metrics_data.get("validation_comparison", {})
            val_ref = comp.get("validation_reference", {})
            delta = comp.get("deltas_test_minus_val", {})

            comp_df = pd.DataFrame(
                {
                    "Validation Ref (Steps 581–631)": [
                        f"{val_ref.get('pr_auc', 0.407708):.4f}",
                        f"{val_ref.get('roc_auc', 0.939707):.4f}",
                        f"{val_ref.get('precision', 0.190419)*100:.2f}%",
                        f"{val_ref.get('recall', 0.595506)*100:.2f}%",
                        f"{val_ref.get('f1', 0.288566):.4f}",
                        f"{val_ref.get('alert_percentage', 2.343629):.2f}%",
                    ],
                    "Final Test (Steps 632–743)": [
                        f"{pr_auc:.4f}",
                        f"{roc_auc:.4f}",
                        f"{precision*100:.2f}%",
                        f"{recall*100:.2f}%",
                        f"{f1_score_val:.4f}",
                        f"{alert_pct:.2f}%",
                    ],
                    "Delta (Test - Val)": [
                        f"{delta.get('pr_auc_delta', pr_auc - 0.407708):+.4f}",
                        f"{delta.get('roc_auc_delta', roc_auc - 0.939707):+.4f}",
                        f"{delta.get('precision_delta', precision - 0.190419)*100:+.2f}%",
                        f"{delta.get('recall_delta', recall - 0.595506)*100:+.2f}%",
                        f"{delta.get('f1_delta', f1_score_val - 0.288566):+.4f}",
                        f"{delta.get('alert_percentage_delta', alert_pct - 2.343629):+.2f}%",
                    ],
                },
                index=["PR-AUC", "ROC-AUC", "Alert Precision", "System Recall", "F1 Score", "Alert Percentage"],
            )
            st.table(comp_df)

        with t_c2:
            st.markdown("**System Confusion Matrix (REVIEW + BLOCK Alerts)**")
            cm_display = pd.DataFrame(
                {
                    "Ground Truth Fraud": [f"{tp:,} (TP)", f"{fn:,} (FN)", f"{total_frauds:,}"],
                    "Ground Truth Genuine": [f"{fp:,} (FP)", f"{tn:,} (TN)", f"{total_genuine:,}"],
                    "Total Traffic": [f"{alert_vol:,} (Flagged)", f"{normal_tx:,} (Approved)", f"{total_tx:,}"],
                },
                index=["Flagged (REVIEW + BLOCK)", "Simulated Normal Decision (NORMAL)", "Total Transactions"],
            )
            st.table(cm_display)

        # -----------------------------------------------------------------
        # Session Activity Stream
        # -----------------------------------------------------------------
        session_history = get_history_df()
        if not session_history.empty:
            st.markdown("---")
            st.markdown("### 6. Recent Interactive Prediction Activity (Session)")
            st.dataframe(
                session_history[["timestamp", "reference_id", "source", "type", "amount", "risk_percentage", "decision", "reason_code"]].head(5),
                column_config={
                    "amount": st.column_config.NumberColumn("Amount", format="₹%.2f"),
                    "risk_percentage": st.column_config.NumberColumn("Risk %", format="%.2f%%"),
                },
                width="stretch",
                hide_index=True,
            )

    # -----------------------------------------------------------------
    # Right-Rail Activity & Risk Alert Panel (Futuristic Threat Stream)
    # -----------------------------------------------------------------
    with col_alerts:
        session_hist = get_history_df()
        session_alert_items_html = ""
        if not session_hist.empty:
            for _, row in session_hist.head(3).iterrows():
                dec = str(row.get("decision", "NORMAL"))
                cls_name = "critical" if dec == "BLOCK" else ("review" if dec == "REVIEW" else "normal")
                accent_col = "#FF4567" if dec == "BLOCK" else ("#FFB800" if dec == "REVIEW" else "#00F5A0")
                prefix = "SIMULATED DECLINE" if dec == "BLOCK" else ("SIMULATED STEP-UP RECOMMENDATION" if dec == "REVIEW" else "SIMULATED NORMAL DECISION")
                prob = float(row.get("calibrated_probability", 0.0) or 0.0)
                amt = float(row.get("amount", 0.0) or 0.0)
                session_alert_items_html += f"""
                <div class="alert-item {cls_name}">
                    <div style="display:flex; justify-content:space-between; font-weight:700; color:{accent_col}; font-size:0.76rem;">
                        <span>SESSION // {prefix}</span>
                        <span>₹{amt:,.0f}</span>
                    </div>
                    <div style="color:var(--text-secondary); margin-top:2px;">
                        {row.get('sender_id')} ➔ {row.get('receiver_id')} | p={prob:.4f} ({row.get('reason_code')})
                    </div>
                </div>
                """

        st.markdown(
            f"""
            <div class="alert-panel">
                <div class="alert-panel-header">
                    <span>⚡ Simulated Benchmark Alert Feed</span>
                    <span class="pulse-dot"></span>
                </div>
                <div style="font-size:0.72rem; color:var(--text-dim); margin-bottom:12px; text-transform:uppercase; letter-spacing:0.04em;">
                    SIMULATED BENCHMARK EXAMPLES — NOT LIVE FRAUD TELEMETRY
                </div>

                {session_alert_items_html}

                <div class="alert-item critical">
                    <div style="display:flex; justify-content:space-between; font-weight:700; color:#FF4567; font-size:0.76rem;">
                        <span>ALERT // BLOCK (SIMULATED DECLINE)</span>
                        <span>₹4,250,000</span>
                    </div>
                    <div style="color:var(--text-secondary); margin-top:2px;">
                        C18928374 ➔ M92837192 | p=0.1894
                    </div>
                    <div style="font-size:0.70rem; color:#FF4567; margin-top:3px;">
                        HIGH_AMOUNT_TRANSFER • Tabular XGBoost Trigger
                    </div>
                </div>

                <div class="alert-item review">
                    <div style="display:flex; justify-content:space-between; font-weight:700; color:#FFB800; font-size:0.76rem;">
                        <span>ALERT // REVIEW (SIMULATED STEP-UP AUTHENTICATION RECOMMENDATION)</span>
                        <span>₹85,000</span>
                    </div>
                    <div style="color:var(--text-secondary); margin-top:2px;">
                        C91823719 ➔ C10293848 | p=0.1120
                    </div>
                    <div style="font-size:0.70rem; color:#FFB800; margin-top:3px;">
                        VELOCITY_SPIKE • PyTorch GRU Sequence Anomaly
                    </div>
                </div>

                <div class="alert-item normal">
                    <div style="display:flex; justify-content:space-between; font-weight:700; color:#00F5A0; font-size:0.76rem;">
                        <span>NORMAL POLICY // SIMULATED NORMAL DECISION</span>
                        <span>₹1,250</span>
                    </div>
                    <div style="color:var(--text-secondary); margin-top:2px;">
                        C48291039 ➔ M19283712 | p=0.0001
                    </div>
                    <div style="font-size:0.70rem; color:#00F5A0; margin-top:3px;">
                        LOW_FRAUD_RISK • Safe Merchant Payment
                    </div>
                </div>

                <div style="margin-top:16px; padding:12px; background:rgba(2, 11, 24, 0.6); border:1px solid rgba(0,217,255,0.15); border-radius:6px; font-size:0.72rem; line-height:1.5;">
                    <div style="font-weight:700; color:var(--text-primary); margin-bottom:4px;">Threat Defense Status:</div>
                    <div style="color:var(--text-secondary);">• Partition: Steps {min_step}–{max_step} ({total_tx:,} rows)</div>
                    <div style="color:var(--text-secondary);">• Policy: Review {decision_cfg.get('review_threshold', 0.0900) if decision_cfg else 0.0900:.4f} | Block {decision_cfg.get('block_threshold', 0.1520) if decision_cfg else 0.1520:.4f}</div>
                    <div style="color:var(--text-secondary);">• Defense Mode: Offline Benchmark Screening</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
