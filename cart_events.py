"""Product catalog, line-crossing events, and an in-memory shopping basket.

Two important invariants:
1. We count *confirmed crossings*, not raw frame-by-frame detections.
2. Removal cannot make a product's quantity negative.

This is a prototype approximation, not a transaction-safe point-of-sale system.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from grocery_detector import Detection


@dataclass(frozen=True)
class Product:
    category_id: int
    name: str
    sku: str = ""
    price_cents: int | None = None


class ProductCatalog:
    def __init__(self, products: dict[int, Product] | None = None):
        self.products = products or {}

    @classmethod
    def from_json(cls, path: str | Path | None) -> "ProductCatalog":
        """Use a locally verified catalog; never invent a SKU or price."""
        if not path:
            return cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        products: dict[int, Product] = {}
        for key, row in raw.items():
            category_id = int(key)
            if not isinstance(row, dict) or not row.get("name"):
                raise ValueError(f"Catalog category {key} needs a nonempty name")
            price_cents = row.get("price_cents")
            if price_cents is not None and (type(price_cents) is not int or price_cents < 0):
                raise ValueError(f"Catalog category {key} price_cents must be a nonnegative integer")
            products[category_id] = Product(
                category_id, str(row["name"]), str(row.get("sku", "")), price_cents
            )
        return cls(products)

    def get(self, category_id: int) -> Product:
        """An unknown class remains unidentified rather than being assigned a fake price."""
        return self.products.get(category_id, Product(category_id, f"Unmapped ID {category_id}"))


@dataclass(frozen=True)
class CartEvent:
    action: str  # ADD or REMOVE
    track_id: int | None
    category_id: int
    quantity_after: int
    source: str  # automatic or manual


class CartLedger:
    """Store quantities by grocery class, not by persistent track IDs.

    Track IDs can change under occlusion; they should never themselves be
    treated as unique purchased items. A quantity is changed only on an event.
    """
    def __init__(self, catalog: ProductCatalog | None = None):
        self.catalog = catalog or ProductCatalog()
        self.quantities: Counter[int] = Counter()

    def apply(self, action: str, category_id: int, track_id: int | None = None,
              source: str = "automatic") -> CartEvent | None:
        if action not in {"ADD", "REMOVE"}:
            raise ValueError("action must be ADD or REMOVE")
        if action == "REMOVE" and self.quantities[category_id] <= 0:
            # An exit crossing without an earlier addition is not a negative sale.
            return None
        self.quantities[category_id] += 1 if action == "ADD" else -1
        return CartEvent(action, track_id, category_id, self.quantities[category_id], source)

    @property
    def total_known_cents(self) -> int:
        return sum(
            qty * product.price_cents
            for cid, qty in self.quantities.items()
            if qty > 0 and (product := self.catalog.get(cid)).price_cents is not None
        )

    @property
    def unpriced_count(self) -> int:
        return sum(
            qty for cid, qty in self.quantities.items()
            if qty > 0 and self.catalog.get(cid).price_cents is None
        )

    def snapshot(self) -> list[dict]:
        """Return a sorted shopping list usable by the UI and JSON exporter."""
        rows = []
        for cid, qty in sorted(self.quantities.items()):
            if qty <= 0:
                continue
            p = self.catalog.get(cid)
            rows.append({
                "category_id": cid, "name": p.name, "sku": p.sku,
                "quantity": qty, "unit_price_cents": p.price_cents,
                "subtotal_cents": qty * p.price_cents if p.price_cents is not None else None,
            })
        return rows


@dataclass
class _SideState:
    # A state starts uninitialized: a product already inside the frame should
    # NOT be added just because the camera sees it for the first time.
    stable_side: str | None = None
    candidate_side: str | None = None
    consecutive: int = 0
    last_seen_step: int = 0


class LineCrossingCounter:
    """Detect outside->inside and inside->outside motion across a virtual line.

    Axis = 'y' is a horizontal line; 'x' is a vertical line.
    Direction = 'positive' means down/right enters; 'negative' means up/left enters.
    A deadband and repeated sightings reduce jitter around the line.
    """
    def __init__(self, *, axis: str = "y", position: float = 0.5,
                 entry_direction: str = "positive", deadband: float = 0.06,
                 dwell: int = 2, max_stale_steps: int = 40):
        if axis not in ("x", "y") or entry_direction not in ("positive", "negative"):
            raise ValueError("axis must be x/y and direction positive/negative")
        if not 0.05 <= position <= 0.95 or not 0 <= deadband < 0.4:
            raise ValueError("position or deadband out of range")
        if dwell < 1 or max_stale_steps < 1:
            raise ValueError("dwell and max_stale_steps must be positive")
        self.axis = axis
        self.position = position
        self.entry_direction = entry_direction
        self.deadband = deadband
        self.dwell = dwell
        self.max_stale_steps = max_stale_steps
        self.states: dict[int, _SideState] = {}
        self.step = 0

    def side_for(self, det: Detection, frame_shape: tuple[int, int]) -> str | None:
        """Classify center into an OUT or IN zone, excluding ambiguous line band."""
        height, width = frame_shape
        x1, y1, x2, y2 = det.xyxy
        position = ((y1 + y2) / 2 / height) if self.axis == "y" else ((x1 + x2) / 2 / width)
        if position < self.position - self.deadband / 2:
            geometric_side = "negative"
        elif position > self.position + self.deadband / 2:
            geometric_side = "positive"
        else:
            return None  # Don't flip cart count on noisy detections at the line.
        return "IN" if geometric_side == self.entry_direction else "OUT"

    def update(self, detections: list[Detection], frame_shape: tuple[int, int],
               ledger: CartLedger) -> list[CartEvent]:
        """Call once for each INFERRED frame (not for repeated held boxes)."""
        self.step += 1
        events: list[CartEvent] = []
        # A tracked object normally appears once per frame; defensive set
        # prevents accidental duplicate events if a detector repeats a track.
        seen: set[int] = set()
        for det in detections:
            if not det.confirmed or det.track_id is None or det.track_id in seen:
                continue
            seen.add(det.track_id)
            side = self.side_for(det, frame_shape)
            state = self.states.setdefault(det.track_id, _SideState())
            state.last_seen_step = self.step
            if side is None:
                # Reset evidence when the object sits in the ambiguous band.
                state.candidate_side = None
                state.consecutive = 0
                continue
            if state.stable_side == side:
                state.candidate_side = None
                state.consecutive = 0
                continue  # Still on the same side, so don't count again.
            if state.candidate_side == side:
                state.consecutive += 1
            else:
                state.candidate_side = side
                state.consecutive = 1
            if state.consecutive < self.dwell:
                continue
            # Require two stable zones before the first event. A product
            # appearing for the first time on the IN side is not proof of ADD.
            previous = state.stable_side
            state.stable_side = side
            state.candidate_side = None
            state.consecutive = 0
            if previous is not None:
                action = "ADD" if previous == "OUT" and side == "IN" else "REMOVE"
                event = ledger.apply(action, det.category_id, det.track_id)
                if event is not None:
                    events.append(event)

        # Memory bounded for long-running camera sessions. A newly assigned
        # track ID starts uninitialized; we never 're-add' based on time alone.
        for track_id, state in list(self.states.items()):
            if self.step - state.last_seen_step > self.max_stale_steps:
                del self.states[track_id]
        return events
