from __future__ import annotations

import math
from typing import Any

import networkx as nx
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from redesigned_dashboard.services.database_service import get_network_transactions


def build_network_graph_data(
    transactions: list[dict[str, Any]],
    top_n: int = 40,
    show_only_flagged: bool = False,
    anonymize: bool = True,
) -> dict[str, Any]:
    """
    Construct relational transaction network data from transaction records:
      - Aggregates by counterparty (tx_count, total_amount, max_risk, decisions).
      - Anonymizes names consistently to P001, P002... if anonymize=True.
      - Filters by show_only_flagged and top_n (always preserving all flagged counterparties).
      - Builds networkx graph with center node 'You' and calculates spring layout coordinates.
    """
    cp_data: dict[str, dict[str, Any]] = {}

    for tx in transactions:
        cp = str(tx.get("counterparty", "")).strip()
        if not cp or cp.lower() in {"you", "user_primary_account", "user_account", "user_primary", "unknown counterparty", "n/a"}:
            continue

        if cp not in cp_data:
            cp_data[cp] = {
                "tx_count": 0,
                "total_amount": 0.0,
                "max_prob": 0.0,
                "has_flagged": False,
                "decisions": set(),
            }

        amt = float(tx.get("amount", 0.0))
        prob = float(tx.get("calibrated_probability", 0.0))
        decision = str(tx.get("decision", "NORMAL")).upper()

        cp_data[cp]["tx_count"] += 1
        cp_data[cp]["total_amount"] += amt
        if prob > cp_data[cp]["max_prob"]:
            cp_data[cp]["max_prob"] = prob
        cp_data[cp]["decisions"].add(decision)
        if decision in {"REVIEW", "BLOCK"} or prob >= 0.09:
            cp_data[cp]["has_flagged"] = True

    total_counterparties = len(cp_data)
    total_transactions = sum(d["tx_count"] for d in cp_data.values())
    total_flagged = sum(1 for d in cp_data.values() if d["has_flagged"])

    if not cp_data:
        return {
            "total_counterparties": 0,
            "total_transactions": 0,
            "total_flagged": 0,
            "graph": nx.Graph(),
            "pos": {},
            "nodes": [],
            "edges": [],
            "anon_map": {},
        }

    # Deterministic alphabetical anonymization map: P001, P002...
    sorted_all_cps = sorted(cp_data.keys())
    anon_map = {cp: f"P{idx + 1:03d}" for idx, cp in enumerate(sorted_all_cps)}

    # Filtering logic
    candidate_cps = list(cp_data.keys())
    if show_only_flagged:
        candidate_cps = [cp for cp in candidate_cps if cp_data[cp]["has_flagged"]]

    flagged_cps = [cp for cp in candidate_cps if cp_data[cp]["has_flagged"]]
    normal_cps = [cp for cp in candidate_cps if not cp_data[cp]["has_flagged"]]

    # Sort normal counterparties by total volume descending
    normal_cps.sort(key=lambda c: cp_data[c]["total_amount"], reverse=True)

    # Top N selection: flagged counterparties are ALWAYS included
    if len(candidate_cps) > top_n:
        remaining_slots = max(0, top_n - len(flagged_cps))
        selected_cps = set(flagged_cps) | set(normal_cps[:remaining_slots])
    else:
        selected_cps = set(candidate_cps)

    # Build NetworkX graph
    G = nx.Graph()
    G.add_node("You", is_center=True)

    node_records = []
    edge_records = []

    for cp in sorted(selected_cps):
        d = cp_data[cp]
        disp_name = anon_map[cp] if anonymize else cp
        highest_dec = (
            "BLOCK"
            if "BLOCK" in d["decisions"]
            else ("REVIEW" if "REVIEW" in d["decisions"] else "NORMAL")
        )

        node_info = {
            "id": cp,
            "display_name": disp_name,
            "is_center": False,
            "tx_count": d["tx_count"],
            "total_amount": d["total_amount"],
            "max_prob": d["max_prob"],
            "has_flagged": d["has_flagged"],
            "highest_decision": highest_dec,
        }
        node_records.append(node_info)
        G.add_node(cp, **node_info)

        edge_info = {
            "source": "You",
            "target": cp,
            "tx_count": d["tx_count"],
            "has_flagged": d["has_flagged"],
        }
        edge_records.append(edge_info)
        G.add_edge("You", cp, **edge_info)

    # Calculate layout: pin 'You' strictly at origin (0, 0)
    if len(G.nodes()) <= 1:
        pos = {"You": np.array([0.0, 0.0])}
    else:
        fixed_pos = {"You": np.array([0.0, 0.0])}
        k_val = 1.0 / math.sqrt(max(1, len(G.nodes())))
        pos = nx.spring_layout(G, pos=fixed_pos, fixed=["You"], k=k_val, seed=42)

    return {
        "total_counterparties": total_counterparties,
        "total_transactions": total_transactions,
        "total_flagged": total_flagged,
        "graph": G,
        "pos": pos,
        "nodes": node_records,
        "edges": edge_records,
        "anon_map": anon_map,
    }


def render_network_plotly_figure(graph_data: dict[str, Any]) -> go.Figure:
    """
    Render publication-quality Plotly graph with dark transparent background,
    cyan center node 'You', sized counterparty nodes, risk-colored edges, and tooltips.
    """
    fig = go.Figure()
    pos = graph_data.get("pos", {})
    edges = graph_data.get("edges", [])
    nodes = graph_data.get("nodes", [])

    if not pos or "You" not in pos:
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        )
        return fig

    # 1. Draw Edges (Separated into Normal and Flagged for distinct hover & styling)
    normal_edge_x, normal_edge_y = [], []
    flagged_edge_x, flagged_edge_y = [], []

    for edge in edges:
        u, v = edge["source"], edge["target"]
        if u not in pos or v not in pos:
            continue
        x0, y0 = pos[u]
        x1, y1 = pos[v]

        if edge["has_flagged"]:
            flagged_edge_x.extend([x0, x1, None])
            flagged_edge_y.extend([y0, y1, None])
        else:
            normal_edge_x.extend([x0, x1, None])
            normal_edge_y.extend([y0, y1, None])

    if normal_edge_x:
        fig.add_trace(
            go.Scatter(
                x=normal_edge_x,
                y=normal_edge_y,
                mode="lines",
                line=dict(color="rgba(0, 245, 160, 0.40)", width=1.5),
                hoverinfo="none",
                showlegend=False,
            )
        )

    if flagged_edge_x:
        fig.add_trace(
            go.Scatter(
                x=flagged_edge_x,
                y=flagged_edge_y,
                mode="lines",
                line=dict(color="rgba(255, 69, 103, 0.75)", width=2.5),
                hoverinfo="none",
                showlegend=False,
            )
        )

    # 2. Draw Normal Counterparty Nodes
    # Show text labels only for top 10 by total amount; other normal nodes show name on hover only
    sorted_by_amt = sorted(nodes, key=lambda n: n["total_amount"], reverse=True)
    top_10_ids = set(n["id"] for n in sorted_by_amt[:10])

    normal_nodes = [n for n in nodes if not n["has_flagged"]]
    if normal_nodes:
        x_norm = [pos[n["id"]][0] for n in normal_nodes if n["id"] in pos]
        y_norm = [pos[n["id"]][1] for n in normal_nodes if n["id"] in pos]
        labels_norm = [
            n["display_name"] if n["id"] in top_10_ids else ""
            for n in normal_nodes if n["id"] in pos
        ]
        text_norm = [
            f"<b>{n['display_name']}</b><br>Tx Count: {n['tx_count']}<br>Total: ₹{n['total_amount']:,.2f}<br>Highest Risk: {n['highest_decision']} ({n['max_prob']:.4f})"
            for n in normal_nodes if n["id"] in pos
        ]
        amounts = [n["total_amount"] for n in normal_nodes if n["id"] in pos]
        min_a, max_a = min(amounts), max(amounts)
        sizes = [
            12.0 + 20.0 * (math.sqrt(max(1.0, a)) - math.sqrt(max(1.0, min_a))) / (math.sqrt(max(1.0, max_a)) - math.sqrt(max(1.0, min_a)) + 1e-5)
            for a in amounts
        ]

        fig.add_trace(
            go.Scatter(
                x=x_norm,
                y=y_norm,
                mode="markers+text",
                marker=dict(
                    color="#00F5A0",
                    size=sizes,
                    line=dict(color="#020B18", width=1.5),
                    opacity=0.9,
                ),
                text=labels_norm,
                textposition="top center",
                textfont=dict(color="#9BB4D0", size=10),
                hoverinfo="text",
                hovertext=text_norm,
                name="Normal",
            )
        )

    # 3. Draw Flagged Counterparty Nodes (Flagged nodes always show text labels)
    flagged_nodes = [n for n in nodes if n["has_flagged"]]
    if flagged_nodes:
        x_flag = [pos[n["id"]][0] for n in flagged_nodes if n["id"] in pos]
        y_flag = [pos[n["id"]][1] for n in flagged_nodes if n["id"] in pos]
        labels_flag = [n["display_name"] for n in flagged_nodes if n["id"] in pos]
        text_flag = [
            f"<b>{n['display_name']}</b><br>Tx Count: {n['tx_count']}<br>Total: ₹{n['total_amount']:,.2f}<br>Highest Risk: {n['highest_decision']} ({n['max_prob']:.4f})"
            for n in flagged_nodes if n["id"] in pos
        ]
        amounts = [n["total_amount"] for n in flagged_nodes if n["id"] in pos]
        min_a, max_a = min(amounts), max(amounts)
        sizes = [
            14.0 + 24.0 * (math.sqrt(max(1.0, a)) - math.sqrt(max(1.0, min_a))) / (math.sqrt(max(1.0, max_a)) - math.sqrt(max(1.0, min_a)) + 1e-5)
            for a in amounts
        ]

        fig.add_trace(
            go.Scatter(
                x=x_flag,
                y=y_flag,
                mode="markers+text",
                marker=dict(
                    color="#FF4567",
                    size=sizes,
                    line=dict(color="#FFE6B3", width=2.0),
                    opacity=0.95,
                ),
                text=labels_flag,
                textposition="top center",
                textfont=dict(color="#FF8A9E", size=10, family="monospace"),
                hoverinfo="text",
                hovertext=text_flag,
                name="Flagged (REVIEW/BLOCK)",
            )
        )

    # 4. Draw Center Node 'You'
    you_x, you_y = pos["You"][0], pos["You"][1]
    fig.add_trace(
        go.Scatter(
            x=[you_x],
            y=[you_y],
            mode="markers+text",
            marker=dict(
                color="#00D9FF",
                size=32,
                symbol="diamond",
                line=dict(color="#F1F7FF", width=2.5),
            ),
            text=["You"],
            textposition="bottom center",
            textfont=dict(color="#00D9FF", size=13, family="sans-serif"),
            hoverinfo="text",
            hovertext=["<b>You</b><br>Primary UPI Account<br>Center Network Hub"],
            name="You",
        )
    )

    # Layout styling (Dark transparent background, zero axes, zero borders, horizontal legend under title on left)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=20, b=10),
        height=540,
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(color="#F1F7FF", size=11),
            bgcolor="rgba(6, 26, 45, 0.8)",
            bordercolor="rgba(0, 217, 255, 0.2)",
            borderwidth=1,
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            showline=False,
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            showline=False,
        ),
    )

    return fig


def render_network_page() -> None:
    """
    Render the 4th tab: Transaction Network interface.
    Features:
      - Three counters: Counterparties, Transactions, Flagged.
      - Three controls: Top N slider (default 40), Show only flagged toggle, Anonymize toggle (default True).
      - Relational graph rendered via NetworkX & Plotly.
      - Friendly empty-state display when no transactions exist.
    """
    st.markdown(
        """
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.45rem; font-weight: 800; color: #F1F7FF; letter-spacing: -0.02em;">
                🕸️ Relational Transaction Network
            </div>
            <div style="font-size: 0.82rem; color: #9BB4D0; margin-top: 4px;">
                Interactive Counterparty Graph &bull; Center-Ego Network Layout &bull; Anomaly Flag Highlighting
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Retrieve transaction records from statement and real-time history
    transactions = get_network_transactions()

    if not transactions:
        st.markdown(
            """
            <div class="glass-card" style="padding: 32px 24px; text-align: center; border: 1px dashed rgba(0, 217, 255, 0.3); margin-top: 10px;">
                <div style="font-size: 2.4rem; margin-bottom: 12px;">🕸️</div>
                <div style="font-size: 1.05rem; font-weight: 700; color: #F1F7FF;">No Transaction Network Available Yet</div>
                <div style="font-size: 0.82rem; color: #9BB4D0; max-width: 580px; margin: 8px auto 0 auto; line-height: 1.5;">
                    Upload a <b>PhonePe Statement</b> (PDF or CSV) or evaluate transactions in the <b>Real-Time Entry</b> tab to view your interactive counterparty network graph.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # 2. Render the Three Top Counters
    # Compute initial counts
    raw_data = build_network_graph_data(transactions, top_n=1000, show_only_flagged=False, anonymize=False)
    tot_cp = raw_data["total_counterparties"]
    tot_tx = raw_data["total_transactions"]
    flagged_cp = raw_data["total_flagged"]

    flagged_color = "#FF4567" if flagged_cp > 0 else "#00F5A0"

    st.markdown(
        f"""
        <div style="display: flex; gap: 14px; margin: 10px 0 16px 0;">
            <div class="glass-card" style="flex: 1; padding: 14px 18px; border-left: 3px solid #00D9FF;">
                <div style="font-size: 0.70rem; color: #00D9FF; text-transform: uppercase; letter-spacing: 0.06em;">Counterparties</div>
                <div style="font-size: 1.45rem; font-weight: 800; color: #F1F7FF; margin-top: 2px;">{tot_cp:,}</div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 14px 18px; border-left: 3px solid #168BFF;">
                <div style="font-size: 0.70rem; color: #168BFF; text-transform: uppercase; letter-spacing: 0.06em;">Transactions</div>
                <div style="font-size: 1.45rem; font-weight: 800; color: #F1F7FF; margin-top: 2px;">{tot_tx:,}</div>
            </div>
            <div class="glass-card" style="flex: 1; padding: 14px 18px; border-left: 3px solid {flagged_color};">
                <div style="font-size: 0.70rem; color: {flagged_color}; text-transform: uppercase; letter-spacing: 0.06em;">Flagged (REVIEW/BLOCK)</div>
                <div style="font-size: 1.45rem; font-weight: 800; color: {flagged_color}; margin-top: 2px;">{flagged_cp:,}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3. Exactly Three Controls
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.6, 1.2, 1.2])

    with ctrl_col1:
        max_slider_val = max(40, min(150, tot_cp))
        top_n = st.slider(
            label="Top N counterparties",
            min_value=5,
            max_value=max_slider_val,
            value=40,
            step=5,
            help="Limit display to top N counterparties by transaction volume (flagged counterparties are always included).",
        )

    with ctrl_col2:
        show_only_flagged = st.toggle(
            label="Show only flagged",
            value=False,
            help="Filter network graph to only display counterparties with REVIEW or BLOCK risk decisions.",
        )

    with ctrl_col3:
        anonymize = st.toggle(
            label="Anonymize names",
            value=True,
            help="Consistently map payee names to anonymized identifiers (P001, P002...).",
        )

    # 4. Build Filtered Graph and Render Plotly Figure
    filtered_data = build_network_graph_data(
        transactions=transactions,
        top_n=top_n,
        show_only_flagged=show_only_flagged,
        anonymize=anonymize,
    )

    fig = render_network_plotly_figure(filtered_data)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
