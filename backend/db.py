"""Lưu trữ (PH1): SQLite, một file. Người dùng ẩn danh: chỉ có mã ngẫu nhiên do trình duyệt giữ.

users(id, created)
scans(id, user_id, created, image, width, height, on_treatment, quality, vision, dialogue, comparison)
  - image: đường dẫn ảnh đã bỏ EXIF trong DATA_DIR/images
  - quality / vision / dialogue / comparison: JSON (kết quả cổng chất lượng, /vision/predict, hội thoại, so với lần đầu)
"""
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (id TEXT PRIMARY KEY, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scans (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, created TEXT NOT NULL,
  image TEXT NOT NULL, width INTEGER, height INTEGER, on_treatment INTEGER NOT NULL DEFAULT 0,
  quality TEXT, vision TEXT, dialogue TEXT, comparison TEXT);
CREATE INDEX IF NOT EXISTS scans_user ON scans(user_id, created);
"""
JSON_COLS = ("quality", "vision", "dialogue", "comparison")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.lock = threading.Lock()

    def _row(self, r):
        if r is None:
            return None
        d = dict(r)
        for k in JSON_COLS:
            d[k] = json.loads(d[k]) if d.get(k) else None
        d["on_treatment"] = bool(d["on_treatment"])
        return d

    def add_user(self, uid: str):
        with self.lock, self.conn:
            self.conn.execute("INSERT INTO users VALUES (?, ?)", (uid, now()))

    def user_exists(self, uid: str) -> bool:
        return self.conn.execute("SELECT 1 FROM users WHERE id = ?", (uid,)).fetchone() is not None

    def delete_user(self, uid: str) -> list[str]:
        """Xóa người dùng và mọi lần chụp; trả danh sách file ảnh cần xóa."""
        with self.lock, self.conn:
            images = [r[0] for r in self.conn.execute("SELECT image FROM scans WHERE user_id = ?", (uid,))]
            self.conn.execute("DELETE FROM scans WHERE user_id = ?", (uid,))
            self.conn.execute("DELETE FROM users WHERE id = ?", (uid,))
        return images

    def add_scan(self, scan: dict):
        cols = ["id", "user_id", "created", "image", "width", "height", "on_treatment", "quality", "vision"]
        vals = [json.dumps(scan[c], ensure_ascii=False) if c in JSON_COLS else scan[c] for c in cols]
        with self.lock, self.conn:
            self.conn.execute(f"INSERT INTO scans ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals)

    def scan(self, sid: str, uid: str) -> dict | None:
        return self._row(self.conn.execute("SELECT * FROM scans WHERE id = ? AND user_id = ?", (sid, uid)).fetchone())

    def scans(self, uid: str) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM scans WHERE user_id = ? ORDER BY created, rowid", (uid,))
        return [self._row(r) for r in rows]

    def update(self, sid: str, **fields):
        sets = ", ".join(f"{k} = ?" for k in fields)
        vals = [json.dumps(v, ensure_ascii=False) if k in JSON_COLS and v is not None else v for k, v in fields.items()]
        with self.lock, self.conn:
            self.conn.execute(f"UPDATE scans SET {sets} WHERE id = ?", [*vals, sid])

    def delete_scan(self, sid: str, uid: str) -> str | None:
        with self.lock, self.conn:
            r = self.conn.execute("SELECT image FROM scans WHERE id = ? AND user_id = ?", (sid, uid)).fetchone()
            if r is None:
                return None
            self.conn.execute("DELETE FROM scans WHERE id = ?", (sid,))
            self.conn.execute("UPDATE scans SET comparison = NULL WHERE user_id = ?", (uid,))  # mốc có thể đã đổi
        return r[0]
