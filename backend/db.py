"""Lưu trữ (PH1): SQLite, một file. Người dùng ẩn danh: chỉ có mã ngẫu nhiên do trình duyệt giữ.

users(id, created), sessions(token_hash, user_id)
scans(id, user_id, created, image, width, height, on_treatment, quality, vision, dialogue, comparison, demo, revision)
  - image: đường dẫn ảnh đã bỏ EXIF trong DATA_DIR/images. Ảnh má trái / phải (nếu có) nằm cạnh,
    tên suy ra từ image (backend/views.py), kết quả của chúng ở vision.views
  - quality / vision / dialogue / comparison: JSON (kết quả cổng chất lượng, /vision/predict, hội thoại, so với lần đầu)
"""

import json
import logging
import secrets
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

from . import config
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
  revision INTEGER NOT NULL DEFAULT 0, demo INTEGER NOT NULL DEFAULT 0,
  source TEXT NOT NULL DEFAULT 'b2c');
CREATE INDEX IF NOT EXISTS scans_user ON scans(user_id, created);
CREATE TABLE IF NOT EXISTS quota_grants (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  code TEXT NOT NULL,
  extra_scans INTEGER NOT NULL,
  created TEXT NOT NULL,
  expires INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS quota_grants_user ON quota_grants(user_id, expires);
CREATE TABLE IF NOT EXISTS quota_resets (
  user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
  reset_at TEXT NOT NULL,
  reset_after_rowid INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS partner_products (
  id TEXT PRIMARY KEY,
  partner_id TEXT NOT NULL,
  payload TEXT NOT NULL,
  vetting TEXT NOT NULL,
  status TEXT NOT NULL,
  created TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS partner_products_partner ON partner_products(partner_id, created);
CREATE TABLE IF NOT EXISTS bookings (
  id TEXT PRIMARY KEY,
  partner_id TEXT NOT NULL,
  user_id TEXT,
  source TEXT NOT NULL,
  scan_id TEXT,
  patient_name TEXT NOT NULL,
  contact TEXT NOT NULL,
  service TEXT NOT NULL,
  slot TEXT NOT NULL,
  note TEXT,
  ai_summary TEXT,
  status TEXT NOT NULL DEFAULT 'moi',
  created TEXT NOT NULL,
  purge_after INTEGER);
CREATE INDEX IF NOT EXISTS bookings_partner ON bookings(partner_id, created);
CREATE INDEX IF NOT EXISTS bookings_expiry ON bookings(purge_after);
CREATE TABLE IF NOT EXISTS product_checks (
  id TEXT PRIMARY KEY,
  user_id TEXT,
  scan_id TEXT,
  product_name TEXT,
  source TEXT NOT NULL,
  extracted_text TEXT,
  vetting TEXT NOT NULL,
  compatibility TEXT NOT NULL,
  created TEXT NOT NULL,
  purge_after INTEGER);
CREATE INDEX IF NOT EXISTS product_checks_user ON product_checks(user_id, created);
CREATE INDEX IF NOT EXISTS product_checks_expiry ON product_checks(purge_after);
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
        booking_columns = {r[1] for r in self.conn.execute("PRAGMA table_info(bookings)")}
        check_columns = {r[1] for r in self.conn.execute("PRAGMA table_info(product_checks)")}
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
            if "source" not in columns:
                self.conn.execute(
                    "ALTER TABLE scans ADD COLUMN source TEXT NOT NULL DEFAULT 'b2c'"
                )
            if "purge_after" not in booking_columns:
                self.conn.execute("ALTER TABLE bookings ADD COLUMN purge_after INTEGER")
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS bookings_expiry ON bookings(purge_after)"
            )
            if "purge_after" not in check_columns:
                self.conn.execute("ALTER TABLE product_checks ADD COLUMN purge_after INTEGER")
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS product_checks_expiry ON product_checks(purge_after)"
            )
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
                    "SELECT created FROM users WHERE id=? AND id NOT LIKE 'embed\\_%' ESCAPE '\\' "
                    "AND NOT EXISTS (SELECT 1 FROM sessions WHERE user_id=users.id)",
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
            self.conn.execute(
                "DELETE FROM bookings WHERE purge_after IS NOT NULL AND purge_after<=?",
                (timestamp,),
            )
            self.conn.execute(
                "DELETE FROM product_checks WHERE purge_after IS NOT NULL AND purge_after<=?",
                (timestamp,),
            )
            self.conn.execute("DELETE FROM quota_grants WHERE expires<=?", (timestamp,))
            # Giữ liên kết phiên đã hết hạn với các hồ sơ cũ chưa đăng ký thời hạn lưu.
            self.conn.execute(
                """DELETE FROM users WHERE id IN (
                SELECT user_id FROM sessions GROUP BY user_id HAVING max(expires)<=?
                ) AND NOT EXISTS (SELECT 1 FROM scans WHERE user_id=users.id)
                  AND NOT EXISTS (SELECT 1 FROM recovery WHERE user_id=users.id)""",
                (timestamp,),
            )
            try:
                embed_cutoff_iso = datetime.fromtimestamp(
                    max(0, int(timestamp) - config.EMBED_TTL_SECONDS)
                ).isoformat(timespec="microseconds")
            except (OSError, OverflowError, ValueError):
                embed_cutoff_iso = "9999-12-31T23:59:59.999999"
            self.conn.execute(
                """DELETE FROM users
                   WHERE id LIKE 'embed\\_%' ESCAPE '\\'
                     AND created<=?
                     AND NOT EXISTS (SELECT 1 FROM scans WHERE user_id=users.id)""",
                (embed_cutoff_iso,),
            )
            return deleted

    def delete_user(self, uid: str) -> list[str]:
        """Xóa người dùng và mọi lần chụp; trả danh sách file ảnh cần xóa."""
        with self.lock, self.conn:
            images = [
                r[0] for r in self.conn.execute("SELECT image FROM scans WHERE user_id = ?", (uid,))
            ]
            self.conn.execute("UPDATE bookings SET user_id = NULL WHERE user_id = ?", (uid,))
            self.conn.execute("DELETE FROM product_checks WHERE user_id = ?", (uid,))
            self.conn.execute("DELETE FROM scans WHERE user_id = ?", (uid,))
            self.conn.execute("DELETE FROM users WHERE id = ?", (uid,))
        return images

    def ensure_user(self, uid: str) -> None:
        """Tạo sẵn hồ sơ ẩn danh cho phiên widget nhúng nếu chưa có."""
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO users(id, created) VALUES (?, ?)", (uid, now())
            )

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
            "source",
        ]
        vals = [
            json.dumps(scan[c], ensure_ascii=False)
            if c in JSON_COLS
            else (scan.get("source", "b2c") if c == "source" else scan[c])
            for c in cols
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

    def latest_scan(self, uid: str) -> dict | None:
        with self.lock:
            return self._row(
                self.conn.execute(
                    "SELECT rowid AS sequence, * FROM scans WHERE user_id = ? "
                    "ORDER BY created DESC, rowid DESC LIMIT 1",
                    (uid,),
                ).fetchone()
            )

    # ---------- Quota B2C & mã đối tác tài trợ ----------
    def count_b2c_scans_since(self, uid: str, cutoff_iso: str) -> int:
        with self.lock:
            reset = self.conn.execute(
                "SELECT reset_after_rowid FROM quota_resets WHERE user_id = ?", (uid,)
            ).fetchone()
            after_rowid = int(reset[0]) if reset else 0
            row = self.conn.execute(
                "SELECT COUNT(*) FROM scans "
                "WHERE user_id = ? AND source = 'b2c' AND created >= ? AND rowid > ?",
                (uid, cutoff_iso, after_rowid),
            ).fetchone()
            return int(row[0]) if row else 0

    def active_quota_grants(self, uid: str, now_ts: int | None = None) -> list[dict]:
        ts = int(time.time()) if now_ts is None else now_ts
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, user_id, code, extra_scans, created, expires "
                "FROM quota_grants WHERE user_id = ? AND expires > ? ORDER BY created ASC",
                (uid, ts),
            ).fetchall()
            return [dict(r) for r in rows]

    def has_redeemed_code(self, uid: str, code: str, now_ts: int | None = None) -> bool:
        ts = int(time.time()) if now_ts is None else now_ts
        with self.lock:
            row = self.conn.execute(
                "SELECT 1 FROM quota_grants WHERE user_id = ? AND code = ? AND expires > ? LIMIT 1",
                (uid, code, ts),
            ).fetchone()
            return row is not None

    def redeem_quota_grant(
        self,
        uid: str,
        code: str,
        extra_scans: int,
        created: str,
        expires: int,
        *,
        grant_id: str | None = None,
        now_ts: int | None = None,
    ) -> bool:
        """Kiểm tra và ghi nhận mã tài trợ nguyên tử trong một giao dịch BEGIN IMMEDIATE."""
        ts = int(time.time()) if now_ts is None else now_ts
        gid = grant_id or secrets.token_hex(12)
        with self.lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            existing = self.conn.execute(
                "SELECT 1 FROM quota_grants WHERE user_id = ? AND code = ? AND expires > ? LIMIT 1",
                (uid, code, ts),
            ).fetchone()
            if existing is not None:
                return False
            self.conn.execute(
                "INSERT INTO quota_grants(id, user_id, code, extra_scans, created, expires) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (gid, uid, code, extra_scans, created, expires),
            )
            return True

    def add_quota_grant(
        self, grant_id: str, uid: str, code: str, extra_scans: int, expires: int
    ) -> dict:
        created = now()
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO quota_grants(id, user_id, code, extra_scans, created, expires) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (grant_id, uid, code, extra_scans, created, expires),
            )
        return {
            "id": grant_id,
            "user_id": uid,
            "code": code,
            "extra_scans": extra_scans,
            "created": created,
            "expires": expires,
        }

    def count_code_redemptions(self, code: str) -> int:
        with self.lock:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM quota_grants WHERE code = ?", (code,)
            ).fetchone()
            return int(row[0]) if row else 0

    def reset_demo_quota(self, uid: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            row = self.conn.execute(
                "SELECT COALESCE(MAX(rowid), 0) FROM scans WHERE user_id = ?", (uid,)
            ).fetchone()
            max_rowid = int(row[0]) if row else 0
            self.conn.execute(
                "INSERT INTO quota_resets(user_id, reset_at, reset_after_rowid) VALUES (?, ?, ?) "
                "ON CONFLICT(user_id) DO UPDATE SET reset_at = excluded.reset_at, "
                "reset_after_rowid = excluded.reset_after_rowid",
                (uid, now(), max_rowid),
            )
            self.conn.execute("DELETE FROM quota_grants WHERE user_id = ?", (uid,))

    # ---------- Đặt lịch & Đối tác B2B ----------
    @staticmethod
    def _booking_row(r) -> dict | None:
        if r is None:
            return None
        d = dict(r)
        d["ai_summary"] = json.loads(d["ai_summary"]) if d.get("ai_summary") else None
        return d

    def add_booking(self, booking: dict) -> dict:
        created = booking.get("created") or now()
        purge_after = (
            booking["purge_after"]
            if "purge_after" in booking
            else int(time.time()) + config.RETENTION_SECONDS
        )
        ai_json = (
            json.dumps(booking["ai_summary"], ensure_ascii=False)
            if booking.get("ai_summary") is not None
            else None
        )
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO bookings(id, partner_id, user_id, source, scan_id, patient_name, "
                "contact, service, slot, note, ai_summary, status, created, purge_after) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    booking["id"],
                    booking["partner_id"],
                    booking.get("user_id"),
                    booking["source"],
                    booking.get("scan_id"),
                    booking["patient_name"],
                    booking["contact"],
                    booking["service"],
                    booking["slot"],
                    booking.get("note"),
                    ai_json,
                    booking.get("status", "moi"),
                    created,
                    purge_after,
                ),
            )
        return {
            "id": booking["id"],
            "partner_id": booking["partner_id"],
            "source": booking["source"],
            "scan_id": booking.get("scan_id"),
            "patient_name": booking["patient_name"],
            "contact": booking["contact"],
            "service": booking["service"],
            "slot": booking["slot"],
            "note": booking.get("note"),
            "ai_summary": booking.get("ai_summary"),
            "status": booking.get("status", "moi"),
            "created": created,
        }

    def list_bookings(self, partner_id: str) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, partner_id, source, scan_id, patient_name, contact, service, slot, "
                "note, ai_summary, status, created FROM bookings WHERE partner_id = ? "
                "ORDER BY created DESC, rowid DESC",
                (partner_id,),
            ).fetchall()
            return [self._booking_row(r) for r in rows]

    def update_booking_status(self, partner_id: str, booking_id: str, status: str) -> dict | None:
        with self.lock, self.conn:
            cur = self.conn.execute(
                "UPDATE bookings SET status = ? WHERE id = ? AND partner_id = ?",
                (status, booking_id, partner_id),
            )
            if cur.rowcount != 1:
                return None
            row = self.conn.execute(
                "SELECT id, partner_id, source, scan_id, patient_name, contact, service, slot, "
                "note, ai_summary, status, created FROM bookings WHERE id = ? AND partner_id = ?",
                (booking_id, partner_id),
            ).fetchone()
            return self._booking_row(row)

    @staticmethod
    def _partner_product_row(r) -> dict | None:
        if r is None:
            return None
        d = dict(r)
        d["payload"] = json.loads(d["payload"]) if d.get("payload") else {}
        d["vetting"] = json.loads(d["vetting"]) if d.get("vetting") else {}
        return d

    def add_partner_product(self, record: dict) -> dict:
        created = record.get("created") or now()
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO partner_products(id, partner_id, payload, vetting, status, created) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    record["id"],
                    record["partner_id"],
                    json.dumps(record["payload"], ensure_ascii=False),
                    json.dumps(record["vetting"], ensure_ascii=False),
                    record["status"],
                    created,
                ),
            )
        return {
            "id": record["id"],
            "partner_id": record["partner_id"],
            "payload": record["payload"],
            "vetting": record["vetting"],
            "status": record["status"],
            "created": created,
        }

    def list_partner_products(self, partner_id: str) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, partner_id, payload, vetting, status, created "
                "FROM partner_products WHERE partner_id = ? ORDER BY created DESC, rowid DESC",
                (partner_id,),
            ).fetchall()
            return [self._partner_product_row(r) for r in rows]

    def add_product_check(self, record: dict) -> dict:
        created = record.get("created") or now()
        purge_after = (
            record["purge_after"]
            if "purge_after" in record
            else int(time.time()) + config.RETENTION_SECONDS
        )
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO product_checks(id, user_id, scan_id, product_name, source, "
                "extracted_text, vetting, compatibility, created, purge_after) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record["id"],
                    record.get("user_id"),
                    record.get("scan_id"),
                    record.get("product_name"),
                    record.get("source", "manual"),
                    record.get("extracted_text"),
                    json.dumps(record["vetting"], ensure_ascii=False),
                    json.dumps(record["compatibility"], ensure_ascii=False),
                    created,
                    purge_after,
                ),
            )
        return record | {"created": created}

    def partner_scan_count(self, partner_id: str) -> int:
        with self.lock:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM scans WHERE source = ?", (f"embed:{partner_id}",)
            ).fetchone()
            return int(row[0]) if row else 0
