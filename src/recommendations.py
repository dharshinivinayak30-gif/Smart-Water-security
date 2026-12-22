"""Rule-based maintenance recommendations separated from ML predictions."""

from __future__ import annotations


class MaintenanceRecommender:
    """Generates human-readable system status and advisory maintenance actions.

    Note: This module is intentionally advisory only and does NOT control
    physical pumps, valves, or actuators.
    """

    def determine_system_status(
        self,
        anomaly_status: int,
        fault_type: str,
        risk_level: str,
    ) -> str:
        """Map ML outputs to a concise operational status."""
        if fault_type == "Burst" or risk_level == "High":
            return "Critical"
        if fault_type in {"Small Leak", "Blockage", "Low Tank"} or risk_level == "Medium":
            return "Warning"
        if anomaly_status == 1 or risk_level == "Low":
            return "Attention"
        return "Normal"

    def recommend(
        self,
        fault_type: str,
        risk_level: str,
        leak_section: str = "None",
        anomaly_status: int = 0,
    ) -> str:
        """Return a rule-based advisory maintenance recommendation."""
        location_note = (
            f" near {leak_section}" if leak_section and leak_section != "None" else ""
        )

        if fault_type == "Burst":
            return (
                f"Immediate inspection required{location_note}. "
                "Verify burst severity on-site and alert maintenance team to consider manual isolation."
            )
        if fault_type == "Small Leak":
            if risk_level == "Medium":
                return (
                    f"Schedule prompt leak inspection{location_note} within 24 hours. "
                    "Monitor flow and pressure trends closely for escalation."
                )
            return (
                f"Plan routine leak inspection{location_note}. "
                "Continue monitoring sensor readings for increasing vibration or pressure drop."
            )
        if fault_type == "Blockage":
            return (
                "Inspect pipeline for partial obstruction or sediment buildup. "
                "Check pressure gauge upstream and verify flow sensor calibration."
            )
        if fault_type == "Low Tank":
            return (
                "Check storage tank water level and refill supply manually or verify inlet source. "
                "Confirm float switch operation and inspect for unexpected draw."
            )
        if anomaly_status == 1:
            return (
                "Unusual sensor pattern detected without a specific fault class. "
                "Inspect sensor wiring and observe next several readings."
            )
        return "System operating normally. Continue routine automated monitoring."
