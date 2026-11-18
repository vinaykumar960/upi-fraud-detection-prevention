from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest

from redesigned_dashboard.components.network_processor import (
    build_network_graph_data,
    render_network_plotly_figure,
)
from redesigned_dashboard.services.database_service import (
    get_network_transactions,
    init_database,
    save_phonepe_history,
    save_transaction,
    update_phonepe_history_scores,
)


def test_build_network_graph_empty() -> None:
    """Verify builder handles empty transaction list gracefully."""
    data = build_network_graph_data([])
    assert data["total_counterparties"] == 0
    assert data["total_transactions"] == 0
    assert data["total_flagged"] == 0
    assert len(data["nodes"]) == 0
    assert len(data["edges"]) == 0

    fig = render_network_plotly_figure(data)
    assert fig is not None


def test_build_network_graph_nodes_and_edges() -> None:
    """Verify nodes, edges, amounts, and center 'You' connectivity."""
    transactions = [
        {"counterparty": "Alice", "amount": 100.0, "decision": "NORMAL", "calibrated_probability": 0.01},
        {"counterparty": "Alice", "amount": 250.0, "decision": "NORMAL", "calibrated_probability": 0.02},
        {"counterparty": "Bob", "amount": 5000.0, "decision": "NORMAL", "calibrated_probability": 0.03},
    ]

    data = build_network_graph_data(transactions, top_n=10, show_only_flagged=False, anonymize=False)
    assert data["total_counterparties"] == 2
    assert data["total_transactions"] == 3
    assert data["total_flagged"] == 0

    # Graph has 3 nodes: "You", "Alice", "Bob"
    G = data["graph"]
    assert "You" in G.nodes
    assert "Alice" in G.nodes
    assert "Bob" in G.nodes

    # Check Alice node aggregates
    alice_node = G.nodes["Alice"]
    assert alice_node["tx_count"] == 2
    assert alice_node["total_amount"] == 350.0
    assert alice_node["has_flagged"] is False
    assert alice_node["highest_decision"] == "NORMAL"

    # Check edges
    assert G.has_edge("You", "Alice")
    assert G.has_edge("You", "Bob")
    assert not G.has_edge("Alice", "Bob")  # Ego network connects through 'You'


def test_network_graph_anonymization() -> None:
    """Verify consistent mapping of counterparty names to P001, P002..."""
    transactions = [
        {"counterparty": "Charlie", "amount": 300.0, "decision": "NORMAL", "calibrated_probability": 0.01},
        {"counterparty": "Alice", "amount": 100.0, "decision": "NORMAL", "calibrated_probability": 0.01},
        {"counterparty": "Bob", "amount": 200.0, "decision": "NORMAL", "calibrated_probability": 0.01},
    ]

    # Alphabetical order: Alice (P001), Bob (P002), Charlie (P003)
    data = build_network_graph_data(transactions, anonymize=True)
    assert data["anon_map"]["Alice"] == "P001"
    assert data["anon_map"]["Bob"] == "P002"
    assert data["anon_map"]["Charlie"] == "P003"

    nodes_by_id = {n["id"]: n for n in data["nodes"]}
    assert nodes_by_id["Alice"]["display_name"] == "P001"
    assert nodes_by_id["Bob"]["display_name"] == "P002"
    assert nodes_by_id["Charlie"]["display_name"] == "P003"


def test_network_graph_flagged_coloring_and_inclusion() -> None:
    """Verify flagged (REVIEW/BLOCK) counterparty tagging and top N priority inclusion."""
    transactions = [
        {"counterparty": "Legit1", "amount": 10000.0, "decision": "NORMAL", "calibrated_probability": 0.01},
        {"counterparty": "Legit2", "amount": 9000.0, "decision": "NORMAL", "calibrated_probability": 0.02},
        {"counterparty": "Legit3", "amount": 8000.0, "decision": "NORMAL", "calibrated_probability": 0.02},
        {"counterparty": "SuspiciousMerchant", "amount": 50.0, "decision": "REVIEW", "calibrated_probability": 0.12},
        {"counterparty": "MuleAccount", "amount": 10.0, "decision": "BLOCK", "calibrated_probability": 0.25},
    ]

    # Request Top 2 counterparties only.
    # Normally, Legit1 ($10,000) and Legit2 ($9,000) would take the top 2 spots by amount.
    # BUT flagged counterparties ("SuspiciousMerchant" and "MuleAccount") MUST always be included!
    data = build_network_graph_data(transactions, top_n=2, show_only_flagged=False, anonymize=False)

    node_ids = {n["id"] for n in data["nodes"]}
    assert "SuspiciousMerchant" in node_ids
    assert "MuleAccount" in node_ids

    nodes_by_id = {n["id"]: n for n in data["nodes"]}
    assert nodes_by_id["SuspiciousMerchant"]["has_flagged"] is True
    assert nodes_by_id["SuspiciousMerchant"]["highest_decision"] == "REVIEW"

    assert nodes_by_id["MuleAccount"]["has_flagged"] is True
    assert nodes_by_id["MuleAccount"]["highest_decision"] == "BLOCK"

    # Edge checks
    edges_by_target = {e["target"]: e for e in data["edges"]}
    assert edges_by_target["SuspiciousMerchant"]["has_flagged"] is True
    assert edges_by_target["MuleAccount"]["has_flagged"] is True

    # Render figure check
    fig = render_network_plotly_figure(data)
    trace_names = [t.name for t in fig.data if hasattr(t, "name")]
    assert "Flagged (REVIEW/BLOCK)" in trace_names
    # Assert label is never "phishing"
    for t in fig.data:
        if hasattr(t, "name") and t.name:
            assert "phishing" not in t.name.lower()


def test_database_phonepe_history_scores_and_network_query() -> None:
    """Verify phonepe_history migration, score updates, and get_network_transactions integration."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_db = Path(tmp_dir) / "test_tx.db"
        init_database(test_db)

        # 1. Insert statement record
        records = [
            {
                "datetime": "Nov 12, 2026 10:00 AM",
                "direction": "DEBIT",
                "counterparty": "ShopX",
                "amount": 450.0,
                "transaction_id": "TXN_TEST_001",
                "utr": "123456",
                "account_masked": "XXXX1234",
            }
        ]
        inserted = save_phonepe_history(records, db_path=test_db)
        assert inserted == 1

        # 2. Update scored result
        scored_records = [
            {
                "transaction_id": "TXN_TEST_001",
                "decision": "REVIEW",
                "calibrated_probability": 0.1145,
            }
        ]
        updated = update_phonepe_history_scores(scored_records, db_path=test_db)
        assert updated == 1

        # 3. Add a real-time transaction
        save_transaction(
            amount=1500.0,
            transaction_type="PAYMENT",
            payment_label="Pay a shop / merchant",
            sender_id="User_Primary",
            receiver_id="ShopY",
            payee_is_new=True,
            location="Bengaluru",
            tx_datetime="2026-11-12T10:30:00",
            sender_prev_balance=10000.0,
            sender_new_balance=8500.0,
            step=1,
            risk_flags=[],
            calibrated_probability=0.02,
            fused_risk_score=2.0,
            decision="NORMAL",
            reason_code="RC_NORMAL",
            reference_id="RT_TEST_001",
            db_path=test_db,
        )

        # 4. Fetch unified network transactions
        net_txs = get_network_transactions(db_path=test_db)
        assert len(net_txs) == 2

        cps = {t["counterparty"]: t for t in net_txs}
        assert "ShopX" in cps
        assert cps["ShopX"]["decision"] == "REVIEW"
        assert cps["ShopX"]["calibrated_probability"] == 0.1145

        assert "ShopY" in cps
        assert cps["ShopY"]["decision"] == "NORMAL"
        assert cps["ShopY"]["amount"] == 1500.0


def test_network_graph_top10_labels_and_legend_left() -> None:
    """Verify that only top 10 by total amount and flagged counterparties have canvas text labels."""
    # Create 15 normal counterparties and 2 flagged counterparties
    txs = []
    for i in range(1, 16):
        txs.append({
            "counterparty": f"NormalMerchant_{i:02d}",
            "amount": float(i * 100),  # 100, 200, ... 1500 (15 has highest, 1 has lowest)
            "decision": "NORMAL",
            "calibrated_probability": 0.01,
        })
    txs.append({
        "counterparty": "FlaggedAccount_1",
        "amount": 25.0,  # Small amount, but flagged
        "decision": "REVIEW",
        "calibrated_probability": 0.11,
    })
    txs.append({
        "counterparty": "FlaggedAccount_2",
        "amount": 15.0,  # Small amount, but flagged
        "decision": "BLOCK",
        "calibrated_probability": 0.22,
    })

    data = build_network_graph_data(txs, top_n=40, show_only_flagged=False, anonymize=False)
    fig = render_network_plotly_figure(data)

    # Check legend position on left under title
    assert fig.layout.legend.x == 0.0
    assert fig.layout.legend.xanchor == "left"
    assert fig.layout.legend.orientation == "h"

    # Find the Normal and Flagged scatter traces
    normal_trace = next(t for t in fig.data if getattr(t, "name", None) == "Normal")
    flagged_trace = next(t for t in fig.data if getattr(t, "name", None) == "Flagged (REVIEW/BLOCK)")

    # All flagged nodes have non-empty text labels
    for lbl in flagged_trace.text:
        assert lbl != ""

    # In normal trace (15 nodes total), exactly 10 nodes (top 10 by amount) have non-empty labels, 5 have ""
    non_empty_normal_labels = [lbl for lbl in normal_trace.text if lbl != ""]
    empty_normal_labels = [lbl for lbl in normal_trace.text if lbl == ""]
    assert len(non_empty_normal_labels) == 10
    assert len(empty_normal_labels) == 5

    # Top 10 by amount should be NormalMerchant_06 through NormalMerchant_15
    for i in range(6, 16):
        assert f"NormalMerchant_{i:02d}" in non_empty_normal_labels
    # Low amounts (NormalMerchant_01 to 05) should have empty canvas text labels
    for i in range(1, 6):
        assert f"NormalMerchant_{i:02d}" not in non_empty_normal_labels

