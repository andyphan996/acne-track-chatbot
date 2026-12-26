"""Lưu trữ (PH1): SQLite, một file. Người dùng ẩn danh: chỉ có mã ngẫu nhiên do trình duyệt giữ.

users(id, created), sessions(token_hash, user_id)
scans(id, user_id, created, image, width, height, on_treatment, quality, vision, dialogue, comparison, demo, revision)
  - image: đường dẫn ảnh đã bỏ EXIF trong DATA_DIR/images. Ảnh má trái / phải (nếu có) nằm cạnh,
    tên suy ra từ image (backend/views.py), kết quả của chúng ở vision.views
  - quality / vision / dialogue / comparison: JSON (kết quả cổng chất lượng, /vision/predict, hội thoại, so với lần đầu)
"""

import json
import logging
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

from .views import image_paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (id TEXT PRIMARY KEY, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS recovery (
  user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
  code_hash TEXT UNIQUE NOT NULL, expires INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS scans (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, created TEXT NOT NULL,
  image TEXT NOT NULL, width INTEGER, height INTEGER, on_treatment INTEGER NOT NULL DEFAULT 0,
  quality TEXT, vision TEXT, dialogue TEXT, comparison TEXT,
  revision INTEGER NOT NULL DEFAULT 0, demo INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS scans_user ON scans(user_id, created);
"""
JSON_COLS = ("quality", "vision", "dialogue", "comparison")


def now() -> str:
    return datetime.now().isoformat(timespec="microseconds")


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA secure_delete = ON")
        self.conn.executescript(SCHEMA)
        # Nâng cấp CSDL của main tại chỗ. Không ghi đè ảnh hay hội thoại đã có.
        columns = {r[1] for r in self.conn.execute("PRAGMA table_info(scans)")}
        session_columns = {r[1] for r in self.conn.execute("PRAGMA table_info(sessions)")}
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            if "expires" not in session_columns:
                self.conn.execute("ALTER TABLE sessions ADD COLUMN expires INTEGER")
                self.conn.execute("UPDATE sessions SET expires=?", (int(time.time()) + 90 * 86400,))
            if "purge_after" not in columns:
                # Chỉ áp dụng lịch xóa cho lần chụp mới đã có thông báo về thời hạn lưu.
                self.conn.execute("ALTER TABLE scans ADD COLUMN purge_after INTEGER")
            self.conn.execute("CREATE INDEX IF NOT EXISTS expiry ON scans(purge_after)")
            if "treatment_start_date" not in columns:
                self.conn.execute("ALTER TABLE scans ADD COLUMN treatment_start_date TEXT")
                self.conn.execute("UPDATE scans SET comparison=NULL")
            if "revision" not in columns:
                self.conn.execute(
                    "ALTER TABLE scans ADD COLUMN revision INTEGER NOT NULL DEFAULT 0"
                )
            if "demo" not in columns:
                self.conn.execute("ALTER TABLE scans ADD COLUMN demo INTEGER NOT NULL DEFAULT 0")
                self.conn.execute("""UPDATE scans SET
                    demo = COALESCE(json_extract(vision, '$.mock'), 0)
                           OR COALESCE(json_extract(vision, '$.demo'), 0),
                    comparison = NULL""")
        self.lock = threading.Lock()

    def _row(self, r):
        if r is None:
            return None
        d = dict(r)
        for k in JSON_COLS:
            d[k] = json.loads(d[k]) if d.get(k) else None
        d["on_treatment"] = bool(d["on_treatment"])
        d["demo"] = bool(d["demo"])
        return d

    def open_session(self, token_hash, uid, expires, legacy=None):
        """Đổi mã cũ đúng một lần, thay khóa người dùng và giữ nguyên các lần chụp."""
        with self.lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            if legacy is not None:
                old = self.conn.execute(
                    "SELECT created FROM users WHERE id=? AND NOT EXISTS "
                    "(SELECT 1 FROM sessions WHERE user_id=users.id)",
                    (legacy,),
                ).fetchone()
                if old is None:
                    return False
            self.conn.execute(
                "INSERT INTO users VALUES (?, ?)", (uid, old[0] if legacy is not None else now())
            )
            if legacy is not None:
                self.conn.execute("UPDATE scans SET user_id=? WHERE user_id=?", (uid, legacy))
                self.conn.execute("DELETE FROM users WHERE id=?", (legacy,))
            self.conn.execute(
                "INSERT INTO sessions(token_hash,user_id,expires) VALUES (?,?,?)",
                (token_hash, uid, expires),
            )
            return True

    def session_user(self, token_hash):
        with self.lock:
            row = self.conn.execute(
                "SELECT user_id FROM sessions WHERE token_hash=? AND expires>?",
                (token_hash, int(time.time())),
            ).fetchone()
            return row[0] if row else None

    def save_recovery(self, uid, code_hash, expires):
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO recovery(user_id,code_hash,expires) VALUES (?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET code_hash=excluded.code_hash,expires=excluded.expires",
                (uid, code_hash, expires),
            )

    def recover(self, current, code_hash, token_hash, expires):
        """Đổi mã một lần, hủy cookie cũ. Chỉ chuyển từ một phiên trống."""
        with self.lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            if self.conn.execute("SELECT 1 FROM scans WHERE user_id=?", (current,)).fetchone():
                raise ValueError("Hãy dùng trình duyệt có lịch sử trống để khôi phục.")
            row = self.conn.execute(
                "SELECT user_id FROM recovery WHERE code_hash=? AND expires>?",
                (code_hash, int(time.time())),
            ).fetchone()
            if row is None:
                return False
            uid = row[0]
            if current != uid:
                self.conn.execute("DELETE FROM users WHERE id=?", (current,))
            self.conn.execute("DELETE FROM recovery WHERE user_id=?", (uid,))
            self.conn.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
            self.conn.execute(
                "INSERT INTO sessions(token_hash,user_id,expires) VALUES (?,?,?)",
                (token_hash, uid, expires),
            )
            return True

    def purge_expired(self, data_dir, timestamp):
        """Chỉ dọn ảnh có hạn lưu cụ thể. Nếu xóa tệp thất bại, lần sau có thể thử lại."""
        with self.lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            rows = self.conn.execute(
                "SELECT id,user_id,image FROM scans WHERE purge_after<=?", (timestamp,)
            ).fetchall()
            changed = set()
            deleted = 0
            for sid, uid, image in rows:
                if image != f"images/{sid}.jpg" or Path(sid).name != sid:
                    logging.warning("Bỏ qua một bản ghi hết hạn có đường dẫn không hợp lệ.")
                    continue
                try:
                    for name in image_paths(image):
                        (data_dir / name).unlink(missing_ok=True)
                except OSError:
                    logging.warning("Một ảnh hết hạn chưa xóa được. Sẽ thử lại khi dọn dữ liệu.")
                    continue
                deleted += 1
                self.conn.execute("DELETE FROM scans WHERE id=?", (sid,))
                changed.add(uid)
            for uid in changed:
                self.conn.execute("UPDATE scans SET comparison=NULL WHERE user_id=?", (uid,))
            self.conn.execute("DELETE FROM recovery WHERE expires<=?", (timestamp,))
            # Giữ liên kết phiên đã hết hạn với các hồ sơ cũ chưa đăng ký thời hạn lưu.
            self.conn.execute(
                """DELETE FROM users WHERE id IN (
                SELECT user_id FROM sessions GROUP BY user_id HAVING max(expires)<=?
                ) AND NOT EXISTS (SELECT 1 FROM scans WHERE user_id=users.id)
                  AND NOT EXISTS (SELECT 1 FROM recovery WHERE user_id=users.id)""",
                (timestamp,),
            )
            return deleted

    def delete_user(self, uid: str) -> list[str]:
        """Xóa người dùng và mọi lần chụp; trả danh sách file ảnh cần xóa."""
        with self.lock, self.conn:
            images = [
                r[0] for r in self.conn.execute("SELECT image FROM scans WHERE user_id = ?", (uid,))
            ]
            self.conn.execute("DELETE FROM scans WHERE user_id = ?", (uid,))
            self.conn.execute("DELETE FROM users WHERE id = ?", (uid,))
        return images

    def add_scan(self, scan: dict):
        cols = [
            "id",
            "user_id",
            "created",
            "image",
            "width",
            "height",
            "on_treatment",
            "treatment_start_date",
            "purge_after",
            "quality",
            "vision",
            "demo",
            "dialogue",
        ]
        vals = [
            json.dumps(scan[c], ensure_ascii=False) if c in JSON_COLS else scan[c] for c in cols
        ]
        with self.lock, self.conn:
            self.conn.execute(
                f"INSERT INTO scans ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals
            )

    def scan(self, sid: str, uid: str) -> dict | None:
        with self.lock:
            return self._row(
                self.conn.execute(
                    "SELECT rowid AS sequence, * FROM scans WHERE id = ? AND user_id = ?",
                    (sid, uid),
                ).fetchone()
            )

    def scans(self, uid: str, demo: bool | None = None) -> list[dict]:
        sql = "SELECT * FROM scans WHERE user_id = ?"
        params = [uid]
        if demo is not None:
            sql += " AND demo = ?"
            params.append(demo)
        with self.lock:
            return [
                self._row(r) for r in self.conn.execute(sql + " ORDER BY created, rowid", params)
            ]

    def save_chat(self, sid, uid, revision, dialogue):
        with self.lock, self.conn:
            return (
                self.conn.execute(
                    "UPDATE scans SET dialogue=?, revision=revision+1 WHERE id=? AND user_id=? AND revision=?",
                    (json.dumps(dialogue, ensure_ascii=False), sid, uid, revision),
                ).rowcount
                == 1
            )

    def set_treatment(self, sid, uid, enabled, start):
        with self.lock, self.conn:
            return (
                self.conn.execute(
                    "UPDATE scans SET on_treatment=?, treatment_start_date=?, comparison=NULL "
                    "WHERE id=? AND user_id=?",
                    (enabled, start, sid, uid),
                ).rowcount
                == 1
            )

    def cache_comparison(self, sid, uid, cache):
        with self.lock, self.conn:
            self.conn.execute(
                "UPDATE scans SET comparison=? WHERE id=? AND user_id=? AND on_treatment=? "
                "AND treatment_start_date IS ?",
                (
                    json.dumps(cache, ensure_ascii=False),
                    sid,
                    uid,
                    cache["treatment"],
                    cache["start"],
                ),
            )

    def delete_scan(self, sid: str, uid: str) -> str | None:
        with self.lock, self.conn:
            r = self.conn.execute(
                "SELECT image FROM scans WHERE id = ? AND user_id = ?", (sid, uid)
            ).fetchone()
            if r is None:
                return None
            self.conn.execute("DELETE FROM scans WHERE id = ?", (sid,))
            self.conn.execute(
                "UPDATE scans SET comparison = NULL WHERE user_id = ?", (uid,)
            )  # mốc có thể đã đổi
        return r[0]
