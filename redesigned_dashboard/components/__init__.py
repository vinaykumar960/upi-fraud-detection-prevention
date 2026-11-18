from __future__ import annotations

from redesigned_dashboard.components.csv_processor import render_csv_upload_page
from redesigned_dashboard.components.phonepe_processor import render_phonepe_upload_page
from redesigned_dashboard.components.realtime_processor import render_realtime_entry_page
from redesigned_dashboard.components.sidebar import render_sidebar

__all__ = [
    "render_sidebar",
    "render_csv_upload_page",
    "render_phonepe_upload_page",
    "render_realtime_entry_page",
]
