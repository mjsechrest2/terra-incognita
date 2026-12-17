"""Thread-safe SQLite spatial state store with migrations, retryable failures, and review history."""
import os
import sqlite3
import threading
import time

DEFAULT_DB_PATH = os.path.join("data", "state", "terra_state.db")
SCHEMA_VERSION = 2

VALID_TILE_STATUSES = {"SUCCESS", "FAILED", "INCOMPLETE"}


class SpatialRegistryDB:
    """Synchronized SQLite WAL spatial state store for tile deduplication and candidate review history."""

    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA foreign_keys=ON;")
            self._init_and_migrate()

    def _init_and_migrate(self):
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at REAL NOT NULL
                )
                """
            )
            cur = self.conn.execute("SELECT MAX(version) FROM schema_migrations")
            current = cur.fetchone()[0] or 0

            if current < 1:
                self.conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS scanned_tiles (
                        source TEXT NOT NULL,
                        z INTEGER NOT NULL,
                        x INTEGER NOT NULL,
                        y INTEGER NOT NULL,
                        dataset_version TEXT NOT NULL,
                        sector_id TEXT,
                        status TEXT NOT NULL CHECK (status IN ('SUCCESS', 'FAILED', 'INCOMPLETE')),
                        checksum_sha256 TEXT,
                        attempts INTEGER NOT NULL DEFAULT 1,
                        error_message TEXT,
                        scanned_at REAL NOT NULL,
                        PRIMARY KEY (source, z, x, y, dataset_version)
                    );
                    CREATE INDEX IF NOT EXISTS idx_tiles_status ON scanned_tiles(status);
                    CREATE TABLE IF NOT EXISTS candidates (
                        id TEXT PRIMARY KEY,
                        batch_id TEXT,
                        sector_id TEXT,
                        sector_name TEXT,
                        channel TEXT,
                        lat REAL NOT NULL,
                        lng REAL NOT NULL,
                        z INTEGER,
                        mpp REAL,
                        score REAL,
                        meta_json TEXT,
                        status TEXT NOT NULL DEFAULT 'HUMAN_REVIEW_PENDING',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_cand_latlng ON candidates(lat, lng);
                    """
                )
                self.conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (1, ?)",
                    (time.time(),),
                )

            if current < 2:
                self.conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS review_history (
                        review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        candidate_id TEXT NOT NULL,
                        reviewer TEXT NOT NULL,
                        previous_status TEXT,
                        new_status TEXT NOT NULL,
                        comments TEXT,
                        reviewed_at REAL NOT NULL,
                        FOREIGN KEY (candidate_id) REFERENCES candidates(id) ON DELETE CASCADE
                    );
                    CREATE INDEX IF NOT EXISTS idx_review_cand ON review_history(candidate_id);
                    """
                )
                self.conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (2, ?)",
                    (time.time(),),
                )

    def filter_unscanned(self, tile_coords, source="arcgis_world_imagery", dataset_version="v1"):
        """Return tiles that have NOT been marked SUCCESS (failed/incomplete tiles are retryable)."""
        if not tile_coords:
            return []
        with self._lock:
            unscanned = []
            cur = self.conn.cursor()
            for z, x, y in tile_coords:
                cur.execute(
                    """
                    SELECT status FROM scanned_tiles
                    WHERE source=? AND z=? AND x=? AND y=? AND dataset_version=?
                    LIMIT 1
                    """,
                    (source, z, x, y, dataset_version),
                )
                row = cur.fetchone()
                if row is None or row["status"] != "SUCCESS":
                    unscanned.append((z, x, y))
            return unscanned

    def mark_tiles(self, rows):
        """Record tile scan outcomes with explicit SUCCESS/FAILED/INCOMPLETE status.

        Each row: (source, z, x, y, dataset_version, sector_id, status, checksum_sha256, error_message)
        """
        now = time.time()
        with self._lock, self.conn:
            for row in rows:
                source, z, x, y, dver, sid, status, checksum, err = row
                if status not in VALID_TILE_STATUSES:
                    raise ValueError(f"Invalid tile status: {status!r}")
                self.conn.execute(
                    """
                    INSERT INTO scanned_tiles
                        (source, z, x, y, dataset_version, sector_id, status, checksum_sha256, attempts, error_message, scanned_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(source, z, x, y, dataset_version) DO UPDATE SET
                        status=excluded.status,
                        checksum_sha256=COALESCE(excluded.checksum_sha256, scanned_tiles.checksum_sha256),
                        attempts=scanned_tiles.attempts + 1,
                        error_message=excluded.error_message,
                        scanned_at=excluded.scanned_at
                    """,
                    (source, z, x, y, dver, sid, status, checksum, err, now),
                )

    def upsert_candidate(self, cand_id, batch_id, sector_id, sector_name, channel, lat, lng, z=None, mpp=None, score=None, meta_json="{}", status="HUMAN_REVIEW_PENDING"):
        now = time.time()
        with self._lock, self.conn:
            self.conn.execute(
                """
                INSERT INTO candidates
                    (id, batch_id, sector_id, sector_name, channel, lat, lng, z, mpp, score, meta_json, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    score=excluded.score,
                    meta_json=excluded.meta_json,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (cand_id, batch_id, sector_id, sector_name, channel, lat, lng, z, mpp, score, meta_json, status, now, now),
            )

    def add_review(self, candidate_id, reviewer, new_status, comments=""):
        now = time.time()
        with self._lock, self.conn:
            row = self.conn.execute("SELECT status FROM candidates WHERE id=?", (candidate_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown candidate_id: {candidate_id}")
            prev_status = row["status"]
            self.conn.execute(
                "INSERT INTO review_history (candidate_id, reviewer, previous_status, new_status, comments, reviewed_at) VALUES (?, ?, ?, ?, ?, ?)",
                (candidate_id, reviewer, prev_status, new_status, comments, now),
            )
            self.conn.execute(
                "UPDATE candidates SET status=?, updated_at=? WHERE id=?",
                (new_status, now, candidate_id),
            )

    def integrity_check(self):
        with self._lock:
            res = self.conn.execute("PRAGMA integrity_check;").fetchall()
            return [r[0] for r in res]

    def stats(self):
        with self._lock:
            total = self.conn.execute("SELECT COUNT(*) FROM scanned_tiles").fetchone()[0]
            ok = self.conn.execute("SELECT COUNT(*) FROM scanned_tiles WHERE status='SUCCESS'").fetchone()[0]
            failed = self.conn.execute("SELECT COUNT(*) FROM scanned_tiles WHERE status='FAILED'").fetchone()[0]
            incomplete = self.conn.execute("SELECT COUNT(*) FROM scanned_tiles WHERE status='INCOMPLETE'").fetchone()[0]
            cands = self.conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
            reviews = self.conn.execute("SELECT COUNT(*) FROM review_history").fetchone()[0]
            return {
                "tiles_total": total,
                "tiles_success": ok,
                "tiles_failed": failed,
                "tiles_incomplete": incomplete,
                "candidates_in_db": cands,
                "reviews_in_db": reviews,
                "schema_version": SCHEMA_VERSION,
            }

    def close(self):
        with self._lock:
            self.conn.close()
