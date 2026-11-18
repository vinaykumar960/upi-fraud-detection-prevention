from __future__ import annotations

import streamlit as st

from redesigned_dashboard.services.model_loader import (
    load_decision_config,
)


def render_sidebar() -> None:
    """Render the futuristic cybersecurity sidebar with system branding and policy thresholds."""
    decision_cfg = load_decision_config()
    review_threshold = 0.0900
    block_threshold = 0.1520
    if decision_cfg:
        review_threshold = float(decision_cfg.get("review_threshold", 0.0900))
        block_threshold = float(decision_cfg.get("block_threshold", 0.1520))

    with st.sidebar:
        # Futuristic Cyber Shield Branding & Logo
        st.markdown(
            """
            <div style="padding: 12px 6px 14px 6px; display: flex; align-items: center; gap: 12px;">
                <div style="flex-shrink: 0; filter: drop-shadow(0 0 8px rgba(0, 217, 255, 0.5));">
                    <svg width="38" height="42" viewBox="0 0 38 42" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M19 2L35 7.5V19.5C35 29 28 37.5 19 40.5C10 37.5 3 29 3 19.5V7.5L19 2Z" fill="#061A2D" stroke="#00D9FF" stroke-width="2"/>
                        <path d="M19 10V18M19 18L12 24M19 18L26 24" stroke="#168BFF" stroke-width="1.6" stroke-linecap="round"/>
                        <circle cx="19" cy="10" r="2.4" fill="#00D9FF"/>
                        <circle cx="12" cy="24" r="2.2" fill="#00F5A0"/>
                        <circle cx="26" cy="24" r="2.2" fill="#A855F7"/>
                        <circle cx="19" cy="18" r="3.2" fill="#020B18" stroke="#00D9FF" stroke-width="1.5"/>
                    </svg>
                </div>
                <div>
                    <div style="font-size: 0.96rem; font-weight: 800; color: #F1F7FF; letter-spacing: -0.01em; line-height: 1.2;">
                        UPI FRAUD DEFENSE
                    </div>
                    <div style="font-size: 0.68rem; color: #00D9FF; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 3px;">
                        Multi-Agent AI Platform
                    </div>
                </div>
            </div>
            <div style="margin: 0 0 12px 6px;">
                <span class="scope-pill" style="font-size: 0.68rem; padding: 2px 8px;">
                    🛡️ PAY-SIM BENCHMARK PROTOTYPE
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:1px; background:rgba(0, 217, 255, 0.2); margin: 4px 0 14px 0;'></div>", unsafe_allow_html=True)

        # Operational Policy Thresholds
        st.markdown(
            "<p style='font-size: 0.70rem; text-transform: uppercase; letter-spacing: 0.08em; color: #9BB4D0; font-weight: 700; margin-bottom: 8px;'>Policy Thresholds</p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div style="background: rgba(6, 26, 45, 0.85); border: 1px solid rgba(0, 217, 255, 0.2); border-radius: 8px; padding: 12px 14px; font-size: 0.74rem; line-height: 1.6; box-shadow: 0 4px 15px rgba(0,0,0,0.4);">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                    <span style="color:#00F5A0; font-weight:700;">NORMAL</span>
                    <code style="color:#9BB4D0; font-size:0.72rem; background:transparent;">p &lt; {review_threshold:.4f}</code>
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                    <span style="color:#FFB800; font-weight:700;">REVIEW</span>
                    <code style="color:#9BB4D0; font-size:0.72rem; background:transparent;">{review_threshold:.4f} &le; p &lt; {block_threshold:.4f}</code>
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="color:#FF4567; font-weight:700;">BLOCK</span>
                    <code style="color:#9BB4D0; font-size:0.72rem; background:transparent;">p &ge; {block_threshold:.4f}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:1px; background:rgba(0, 217, 255, 0.2); margin: 14px 0 8px 0;'></div>", unsafe_allow_html=True)
        st.caption("Offline Academic Research Prototype — Zero live bank API connectivity.")

        st.markdown("<div style='height:1px; background:rgba(0, 217, 255, 0.2); margin: 14px 0 8px 0;'></div>", unsafe_allow_html=True)
        st.caption("Offline Academic Research Prototype — Zero live bank API connectivity.")
