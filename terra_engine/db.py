import math
import sqlite3
import time


class SpatialRegistryDB:
    """SQLite WAL spatial state store for tile deduplication and candidate tracking."""

    def __init__(self, db_path='/tmp/terra_b5/terra_state.db'):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute('PRAGMA journal_mode=WAL;')
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript('''
            CREATE TABLE IF NOT EXISTS scanned_tiles (
                z INTEGER, x INTEGER, y INTEGER,
                sector_id TEXT, status TEXT, scanned_at REAL,
                PRIMARY KEY (z, x, y)
            );
            CREATE TABLE IF NOT EXISTS candidates (
                id TEXT PRIMARY KEY,
                batch_id TEXT,
                sector_id TEXT,
                sector_name TEXT,
                channel TEXT,
                lat REAL, lng REAL,
                z INTEGER, mpp REAL,
                score REAL,
                meta_json TEXT,
                status TEXT DEFAULT 'PENDING_AUDIT',
                created_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_cand_latlng ON candidates(lat, lng);
        ''')
        self.conn.commit()

    def filter_unscanned(self, tile_coords):
        if not tile_coords:
            return []
        cur = self.conn.cursor()
        unscanned = []
        for z, x, y in tile_coords:
            cur.execute('SELECT 1 FROM scanned_tiles WHERE z=? AND x=? AND y=? LIMIT 1', (z, x, y))
            if cur.fetchone() is None:
                unscanned.append((z, x, y))
        return unscanned

    def mark_tiles_scanned(self, rows):
        now = time.time()
        self.conn.executemany(
            'INSERT OR IGNORE INTO scanned_tiles (z, x, y, sector_id, status, scanned_at) VALUES (?, ?, ?, ?, ?, ?)',
            [(z, x, y, sid, st, now) for (z, x, y, sid, st) in rows]
        )
        self.conn.commit()

    def stats(self):
        t = self.conn.execute('SELECT COUNT(*) FROM scanned_tiles').fetchone()[0]
        c = self.conn.execute('SELECT COUNT(*) FROM candidates').fetchone()[0]
        return {'tiles_in_db': t, 'candidates_in_db': c}
