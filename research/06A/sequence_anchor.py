"""Offline check for sequence anchoring, exercised on synthetic messages only."""

from dataclasses import dataclass
from decimal import Decimal


@dataclass
class SequenceAnchor:
    snapshot_receipt: float | None = None
    sequence: int | None = None
    gaps: int = 0
    resets: int = 0
    stale: int = 0

    def observe(self, receipt, message):
        if message is None:
            self.resets += 1
            self.sequence = self.snapshot_receipt = None
            return

        sequence = message["sequence"]
        if message["type"] == "full_snapshot":
            bids = message["bids"]
            asks = message["asks"]
            ids = [order_id for _, _, order_id in bids + asks]
            positive = all(Decimal(price) > 0 and Decimal(size) > 0 for price, size, _ in bids + asks)
            uncrossed = bool(bids and asks) and (
                max(Decimal(price) for price, _, _ in bids)
                < min(Decimal(price) for price, _, _ in asks)
            )
            if positive and uncrossed and len(ids) == len(set(ids)):
                self.sequence = sequence
                self.snapshot_receipt = receipt
            else:
                self.sequence = self.snapshot_receipt = None
            return

        if self.sequence is None:
            return
        if sequence <= self.sequence:
            self.stale += 1
            return
        if sequence != self.sequence + 1:
            self.gaps += 1
            self.sequence = self.snapshot_receipt = None
            return
        self.sequence = sequence

    def snapshot_age_at(self, receipt):
        """Call before consuming events after the boundary being assessed."""
        if self.snapshot_receipt is None or self.snapshot_receipt > receipt:
            return None
        return receipt - self.snapshot_receipt
