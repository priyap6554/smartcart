"""Optional SQLite audit trail for product mappings and checkout events.

A new session ID is generated for every program run. Database events are a
history for debugging; in-memory cart quantities start empty each new run.
"""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from cart_events import CartEvent, ProductCatalog


class CartDatabase:
    def __init__(self, path: str | Path, catalog: ProductCatalog):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS products (
                category_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                sku TEXT NOT NULL DEFAULT '',
                price_cents INTEGER
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                started_utc TEXT NOT NULL
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS cart_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                event_time_sec REAL NOT NULL,
                frame_number INTEGER NOT NULL,
                track_id INTEGER,
                category_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                quantity_after INTEGER NOT NULL,
                source TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id)
            )
        """)
        self.session_id = uuid.uuid4().hex
        self.conn.execute(
            "INSERT INTO sessions VALUES (?, ?)",
            (self.session_id, datetime.now(timezone.utc).isoformat()),
        )
        for p in catalog.products.values():
            # Explicit user-supplied mappings are the only source of prices.
            self.conn.execute(
                "INSERT OR REPLACE INTO products (category_id, name, sku, price_cents) "
                "VALUES (?, ?, ?, ?)",
                (p.category_id, p.name, p.sku, p.price_cents),
            )
        self.conn.commit()

    def write(self, event: CartEvent, frame: int, seconds: float):
        self.conn.execute(
            "INSERT INTO cart_events "
            "(session_id, event_time_sec, frame_number, track_id, category_id, action, quantity_after, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (self.session_id, seconds, frame, event.track_id, event.category_id,
             event.action, event.quantity_after, event.source),
        )
        self.conn.commit()  # Save events immediately in case the Pi loses power.

    def close(self):
        self.conn.close()
