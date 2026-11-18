from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------
# Dynamic Path Resolution (Ensures compatibility when launched from any directory)
# ---------------------------------------------------------------------
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import streamlit as st

# ---------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="UPI FRAUD INTELLIGENCE | Multi-Agent AI Defense Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Load Custom Modern Styling (assets/style.css)
# ---------------------------------------------------------------------
CSS_PATH = CURRENT_DIR / "assets" / "style.css"
if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Import UI Components
# ---------------------------------------------------------------------
from redesigned_dashboard.components.network_processor import render_network_page
from redesigned_dashboard.components.phonepe_processor import render_phonepe_upload_page
from redesigned_dashboard.components.realtime_processor import render_realtime_entry_page
from redesigned_dashboard.components.sidebar import render_sidebar

# ---------------------------------------------------------------------
# Top Cybersecurity Status Ribbon
# ---------------------------------------------------------------------
st.markdown(
    """
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; padding:6px 12px; background:rgba(6,26,45,0.7); border:1px solid rgba(0,217,255,0.18); border-radius:8px;">
        <div style="display:flex; align-items:center; gap:10px;">
            <span class="pulse-dot"></span>
            <span style="font-size:0.75rem; font-weight:700; letter-spacing:0.06em; color:#00D9FF;">UPI DEFENSE PLATFORM // TRANSACTION STATEMENT EVALUATOR</span>
            <span style="color:var(--border-subtle);">&bull;</span>
            <span style="font-size:0.73rem; color:var(--text-secondary);">Quarantined PaySim Test Horizon (Steps 632–743)</span>
        </div>
        <div>
            <span style="font-size:0.70rem; color:#FFE6B3; background:rgba(255,184,0,0.12); border:1px solid rgba(255,184,0,0.4); padding:2px 8px; border-radius:4px; font-weight:600;">
                ⚠️ ACADEMIC RESEARCH PROTOTYPE • OFFLINE EVALUATION ONLY
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
render_sidebar()

# ---------------------------------------------------------------------
# Dashboard Navigation Tabs (Real-Time Entry & DB vs Statement vs Network)
# ---------------------------------------------------------------------
tab_realtime, tab_phonepe, tab_network = st.tabs([
    "⚡ Real-Time Transaction Entry",
    "📱 PhonePe Statement (PDF / CSV)",
    "🕸️ Transaction Network",
])

with tab_realtime:
    render_realtime_entry_page()

with tab_phonepe:
    render_phonepe_upload_page()

with tab_network:
    render_network_page()
