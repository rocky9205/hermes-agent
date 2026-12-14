"""Vendor-owned external agent CLIs behind one adapter interface.

Two external agents are integrated today — OpenAI Codex (``codex``) and Google
Antigravity (``agy``). They expose the same *kinds* of operations under
different names, so Hermes talks to both through this package instead of
growing a parallel command family per vendor.

The adapters are deliberately thin: they invoke the vendor command (or the ACP
method) and interpret its exit code / stdout. They never read, copy or inspect
vendor credential files — a vendor's token stays the vendor's.
"""

from __future__ import annotations

from .base import Unsupported, VendorCLI, VendorStatus, get_vendor, vendor_names

__all__ = ["Unsupported", "VendorCLI", "VendorStatus", "get_vendor", "vendor_names"]
