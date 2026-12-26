"""
DeepGuard AI v2 - Authentication System
========================================
Purpose : Full authentication backend using SQLite + bcrypt.
          Handles user registration, login, password reset (OTP),
          session management, and analysis history persistence.
Input   : Function-level (see each function docstring).
Output  : Function-level (see each function docstring).
Working : All user data is stored in a local SQLite database (deepguard.db).
          Passwords are hashed with bcrypt (cost factor 12).
          OTP codes are 6-digit, expire after 10 minutes.
          Sessions are stored in st.session_state keyed by session token.
"""

import sqlite3
import hashlib
import secrets
import string
import time
import re
import os
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Tuple, List

logger = logging.getLogger(__name__)

DB_PATH = "deepguard.db"
SESSION_DURATION_HOURS = 24
OTP_EXPIRY_MINUTES = 10


# ──────────────────────────────────────────────────────────────────────────────
# DATABASE SETUP
# ──────────────────────────────────────────────────────────────────────────────

def get_connection() -> sqlite3.Connection:
    """
    Purpose : Return a thread-safe SQLite connection to deepguard.db.
    Input   : None.
    Output  : sqlite3.Connection with row_factory = sqlite3.Row.
    Working : Opens (or creates) deepguard.db and enables WAL journal mode
              for better concurrent read performance.
    """
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_database() -> None:
    """
    Purpose : Create all required tables if they do not exist.
    Input   : None.
    Output  : None (side-effect: tables created in deepguard.db).
    Working : Executes CREATE TABLE IF NOT EXISTS for users, sessions,
              otp_codes, and analysis_history. Called once at app startup.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name       TEXT    NOT NULL,
            username        TEXT    NOT NULL UNIQUE,
            email           TEXT    NOT NULL UNIQUE,
            password_hash   TEXT    NOT NULL,
            avatar_color    TEXT    NOT NULL DEFAULT '#58A6FF',
            created_at      TEXT    NOT NULL,
            last_login      TEXT,
            is_active       INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS sessions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL,
            token           TEXT    NOT NULL UNIQUE,
            created_at      TEXT    NOT NULL,
            expires_at      TEXT    NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS otp_codes (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            email           TEXT    NOT NULL,
            code            TEXT    NOT NULL,
            created_at      TEXT    NOT NULL,
            expires_at      TEXT    NOT NULL,
            used            INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS analysis_history (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL,
            video_name      TEXT    NOT NULL,
            prediction      TEXT    NOT NULL,
            confidence      REAL    NOT NULL,
            fake_prob       REAL    NOT NULL,
            real_prob       REAL    NOT NULL,
            resolution      TEXT,
            fps             REAL,
            duration        REAL,
            file_size_mb    REAL,
            created_at      TEXT    NOT NULL,
            report_path     TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
    """)

    conn.commit()
    conn.close()
    logger.info("Database initialised at %s", DB_PATH)


# ──────────────────────────────────────────────────────────────────────────────
# PASSWORD UTILITIES
# ──────────────────────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    """
    Purpose : Hash a plaintext password using bcrypt with cost factor 12,
              falling back to PBKDF2-HMAC-SHA256 if bcrypt is unavailable.
    Input   : password (str) — plaintext password.
    Output  : str — hashed password string safe for DB storage.
    Working : Tries to import bcrypt and use bcrypt.hashpw. If ImportError,
              falls back to hashlib.pbkdf2_hmac with a random 32-byte salt,
              encoding as 'pbkdf2$salt_hex$hash_hex'.
    """
    try:
        import bcrypt
        salt = bcrypt.gensalt(rounds=12)
        return bcrypt.hashpw(password.encode(), salt).decode()
    except ImportError:
        salt = secrets.token_hex(32)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 260000)
        return f"pbkdf2${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """
    Purpose : Verify a plaintext password against a stored hash.
    Input   : password (str), stored_hash (str).
    Output  : bool — True if password matches.
    Working : Detects hash type by prefix. Uses bcrypt.checkpw for bcrypt hashes
              and PBKDF2 re-derivation for fallback hashes.
    """
    try:
        if stored_hash.startswith("pbkdf2$"):
            _, salt, dk_hex = stored_hash.split("$")
            dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 260000)
            return secrets.compare_digest(dk.hex(), dk_hex)
        import bcrypt
        return bcrypt.checkpw(password.encode(), stored_hash.encode())
    except Exception:
        return False


def validate_password_strength(password: str) -> Tuple[bool, List[str]]:
    """
    Purpose : Check that a password meets minimum security requirements.
    Input   : password (str).
    Output  : Tuple[bool, List[str]] — (is_valid, list_of_failed_rules).
    Working : Tests length >= 8, presence of uppercase, lowercase, digit,
              and special character. Returns all failing rules so the UI
              can display specific feedback.
    """
    errors = []
    if len(password) < 8:
        errors.append("At least 8 characters")
    if not re.search(r"[A-Z]", password):
        errors.append("At least one uppercase letter")
    if not re.search(r"[a-z]", password):
        errors.append("At least one lowercase letter")
    if not re.search(r"\d", password):
        errors.append("At least one digit")
    if not re.search(r"[!@#$%^&*(),.?\":{}|<>_\-]", password):
        errors.append("At least one special character")
    return len(errors) == 0, errors


def validate_email(email: str) -> bool:
    """
    Purpose : Basic RFC-5322 email format validation.
    Input   : email (str).
    Output  : bool — True if email looks valid.
    Working : Uses a regex pattern matching local@domain.tld format.
    """
    pattern = r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email.strip()))


# ──────────────────────────────────────────────────────────────────────────────
# USER MANAGEMENT
# ──────────────────────────────────────────────────────────────────────────────

def register_user(full_name: str, username: str, email: str, password: str
                  ) -> Tuple[bool, str]:
    """
    Purpose : Register a new user account in the database.
    Input   : full_name, username, email, password (all str).
    Output  : Tuple[bool, str] — (success, message).
    Working : Validates email format, checks for existing username/email,
              hashes the password, assigns a random avatar colour, and
              inserts the record. Returns descriptive error messages on failure.
    """
    if not validate_email(email):
        return False, "Invalid email address format."

    ok, errs = validate_password_strength(password)
    if not ok:
        return False, "Weak password: " + "; ".join(errs)

    avatar_colors = ["#58A6FF", "#2ECC71", "#E74C3C", "#F39C12",
                     "#9B59B6", "#1ABC9C", "#E91E63", "#FF5722"]
    color = secrets.choice(avatar_colors)
    now = datetime.utcnow().isoformat()

    conn = get_connection()
    try:
        conn.execute(
            """INSERT INTO users (full_name, username, email, password_hash,
                                  avatar_color, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (full_name.strip(), username.strip().lower(),
             email.strip().lower(), hash_password(password), color, now)
        )
        conn.commit()
        return True, "Account created successfully!"
    except sqlite3.IntegrityError as e:
        if "username" in str(e):
            return False, "Username already taken."
        if "email" in str(e):
            return False, "Email already registered."
        return False, f"Registration error: {e}"
    finally:
        conn.close()


def authenticate_user(identifier: str, password: str) -> Tuple[bool, Optional[Dict]]:
    """
    Purpose : Authenticate a user by username or email and password.
    Input   : identifier (str) — username or email; password (str).
    Output  : Tuple[bool, Optional[Dict]] — (success, user_dict or None).
    Working : Queries the DB for the identifier, verifies the password hash,
              updates last_login on success, and returns the user row as a dict.
    """
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE (username=? OR email=?) AND is_active=1",
            (identifier.strip().lower(), identifier.strip().lower())
        ).fetchone()

        if not row:
            return False, None
        if not verify_password(password, row["password_hash"]):
            return False, None

        conn.execute("UPDATE users SET last_login=? WHERE id=?",
                     (datetime.utcnow().isoformat(), row["id"]))
        conn.commit()
        return True, dict(row)
    finally:
        conn.close()


def get_user_by_id(user_id: int) -> Optional[Dict]:
    """
    Purpose : Fetch a user record by primary key.
    Input   : user_id (int).
    Output  : Optional[Dict] — user row or None.
    Working : Simple SELECT by id; returns None if not found.
    """
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def update_profile(user_id: int, full_name: str, email: str) -> Tuple[bool, str]:
    """
    Purpose : Update a user's full name and email address.
    Input   : user_id (int), full_name (str), email (str).
    Output  : Tuple[bool, str] — (success, message).
    Working : Validates email, checks uniqueness for the new email (excluding
              current user), then updates the record.
    """
    if not validate_email(email):
        return False, "Invalid email format."
    conn = get_connection()
    try:
        existing = conn.execute(
            "SELECT id FROM users WHERE email=? AND id!=?",
            (email.strip().lower(), user_id)
        ).fetchone()
        if existing:
            return False, "Email already in use by another account."
        conn.execute(
            "UPDATE users SET full_name=?, email=? WHERE id=?",
            (full_name.strip(), email.strip().lower(), user_id)
        )
        conn.commit()
        return True, "Profile updated."
    finally:
        conn.close()


def change_password(user_id: int, old_password: str, new_password: str
                    ) -> Tuple[bool, str]:
    """
    Purpose : Change a logged-in user's password after verifying the old one.
    Input   : user_id (int), old_password (str), new_password (str).
    Output  : Tuple[bool, str] — (success, message).
    Working : Fetches current hash, verifies old password, validates new
              password strength, then stores new hash.
    """
    conn = get_connection()
    try:
        row = conn.execute("SELECT password_hash FROM users WHERE id=?",
                           (user_id,)).fetchone()
        if not row or not verify_password(old_password, row["password_hash"]):
            return False, "Current password is incorrect."
        ok, errs = validate_password_strength(new_password)
        if not ok:
            return False, "New password too weak: " + "; ".join(errs)
        conn.execute("UPDATE users SET password_hash=? WHERE id=?",
                     (hash_password(new_password), user_id))
        conn.commit()
        return True, "Password changed successfully."
    finally:
        conn.close()


# ──────────────────────────────────────────────────────────────────────────────
# SESSION MANAGEMENT
# ──────────────────────────────────────────────────────────────────────────────

def create_session(user_id: int) -> str:
    """
    Purpose : Create a new authenticated session for a user.
    Input   : user_id (int).
    Output  : str — 64-character hex session token.
    Working : Generates a cryptographically random token, computes expiry
              as now + SESSION_DURATION_HOURS, inserts into sessions table.
    """
    token = secrets.token_hex(32)
    now = datetime.utcnow()
    expires = (now + timedelta(hours=SESSION_DURATION_HOURS)).isoformat()
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO sessions (user_id, token, created_at, expires_at) VALUES (?,?,?,?)",
            (user_id, token, now.isoformat(), expires)
        )
        conn.commit()
    finally:
        conn.close()
    return token


def validate_session(token: str) -> Optional[Dict]:
    """
    Purpose : Validate a session token and return the associated user.
    Input   : token (str).
    Output  : Optional[Dict] — user dict if session is valid and not expired.
    Working : Joins sessions + users, checks expires_at > now. Returns None
              for invalid, expired, or nonexistent tokens.
    """
    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT u.* FROM sessions s
               JOIN users u ON s.user_id = u.id
               WHERE s.token=? AND s.expires_at > ? AND u.is_active=1""",
            (token, datetime.utcnow().isoformat())
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def delete_session(token: str) -> None:
    """
    Purpose : Invalidate (delete) a session token — used for logout.
    Input   : token (str).
    Output  : None.
    Working : Deletes the session row matching the token.
    """
    conn = get_connection()
    try:
        conn.execute("DELETE FROM sessions WHERE token=?", (token,))
        conn.commit()
    finally:
        conn.close()


# ──────────────────────────────────────────────────────────────────────────────
# OTP / FORGOT PASSWORD
# ──────────────────────────────────────────────────────────────────────────────

def generate_otp(email: str) -> str:
    """
    Purpose : Generate and store a 6-digit OTP for password reset.
    Input   : email (str).
    Output  : str — 6-digit OTP code (also stored in DB).
    Working : Invalidates any existing unused OTPs for this email, generates
              a new 6-digit code, stores with expiry = now + OTP_EXPIRY_MINUTES.
    """
    code = "".join(secrets.choice(string.digits) for _ in range(6))
    now = datetime.utcnow()
    expires = (now + timedelta(minutes=OTP_EXPIRY_MINUTES)).isoformat()
    conn = get_connection()
    try:
        conn.execute("UPDATE otp_codes SET used=1 WHERE email=? AND used=0",
                     (email.strip().lower(),))
        conn.execute(
            "INSERT INTO otp_codes (email, code, created_at, expires_at) VALUES (?,?,?,?)",
            (email.strip().lower(), code, now.isoformat(), expires)
        )
        conn.commit()
    finally:
        conn.close()
    return code


def verify_otp(email: str, code: str) -> bool:
    """
    Purpose : Verify that an OTP code is valid for a given email.
    Input   : email (str), code (str).
    Output  : bool — True if the code matches, is unused, and not expired.
    Working : Queries the latest matching OTP, marks it as used on success,
              returns False for any mismatch or expiry.
    """
    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT id FROM otp_codes
               WHERE email=? AND code=? AND used=0 AND expires_at > ?
               ORDER BY id DESC LIMIT 1""",
            (email.strip().lower(), code.strip(), datetime.utcnow().isoformat())
        ).fetchone()
        if not row:
            return False
        conn.execute("UPDATE otp_codes SET used=1 WHERE id=?", (row["id"],))
        conn.commit()
        return True
    finally:
        conn.close()


def reset_password_with_otp(email: str, new_password: str) -> Tuple[bool, str]:
    """
    Purpose : Set a new password for an account after OTP has been verified.
    Input   : email (str), new_password (str).
    Output  : Tuple[bool, str] — (success, message).
    Working : Validates password strength, fetches user by email, updates hash.
    """
    ok, errs = validate_password_strength(new_password)
    if not ok:
        return False, "Password too weak: " + "; ".join(errs)
    conn = get_connection()
    try:
        row = conn.execute("SELECT id FROM users WHERE email=?",
                           (email.strip().lower(),)).fetchone()
        if not row:
            return False, "Email not found."
        conn.execute("UPDATE users SET password_hash=? WHERE id=?",
                     (hash_password(new_password), row["id"]))
        conn.commit()
        return True, "Password reset successfully."
    finally:
        conn.close()


def email_exists(email: str) -> bool:
    """
    Purpose : Check whether an email address is registered in the system.
    Input   : email (str).
    Output  : bool.
    Working : SELECT COUNT query; returns True if count > 0.
    """
    conn = get_connection()
    try:
        row = conn.execute("SELECT COUNT(*) as c FROM users WHERE email=?",
                           (email.strip().lower(),)).fetchone()
        return row["c"] > 0
    finally:
        conn.close()


# ──────────────────────────────────────────────────────────────────────────────
# ANALYSIS HISTORY
# ──────────────────────────────────────────────────────────────────────────────

def save_analysis(user_id: int, video_name: str, prediction: str,
                  confidence: float, fake_prob: float, real_prob: float,
                  resolution: str = "", fps: float = 0.0,
                  duration: float = 0.0, file_size_mb: float = 0.0,
                  report_path: str = "") -> int:
    """
    Purpose : Persist a completed video analysis result to the database.
    Input   : user_id (int), video_name, prediction (str), confidence,
              fake_prob, real_prob (float), metadata fields, report_path (str).
    Output  : int — new analysis record id.
    Working : Inserts a row into analysis_history and returns the lastrowid.
    """
    conn = get_connection()
    try:
        cur = conn.execute(
            """INSERT INTO analysis_history
               (user_id, video_name, prediction, confidence, fake_prob, real_prob,
                resolution, fps, duration, file_size_mb, created_at, report_path)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (user_id, video_name, prediction, confidence, fake_prob, real_prob,
             resolution, fps, duration, file_size_mb,
             datetime.utcnow().isoformat(), report_path)
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_user_history(user_id: int, limit: int = 50) -> List[Dict]:
    """
    Purpose : Retrieve the analysis history for a specific user.
    Input   : user_id (int), limit (int, default 50).
    Output  : List[Dict] — list of analysis records ordered newest first.
    Working : SELECT with ORDER BY created_at DESC LIMIT; returns list of dicts.
    """
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT * FROM analysis_history WHERE user_id=?
               ORDER BY created_at DESC LIMIT ?""",
            (user_id, limit)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_analysis_by_id(analysis_id: int, user_id: int) -> Optional[Dict]:
    """
    Purpose : Fetch a single analysis record ensuring it belongs to the user.
    Input   : analysis_id (int), user_id (int).
    Output  : Optional[Dict] — record dict or None if not found/not owned.
    Working : SELECT with both id AND user_id in WHERE to prevent data leakage.
    """
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM analysis_history WHERE id=? AND user_id=?",
            (analysis_id, user_id)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def delete_analysis(analysis_id: int, user_id: int) -> bool:
    """
    Purpose : Delete a specific analysis record (user must own it).
    Input   : analysis_id (int), user_id (int).
    Output  : bool — True if a row was deleted.
    Working : DELETE with both id and user_id; checks rowcount for confirmation.
    """
    conn = get_connection()
    try:
        cur = conn.execute(
            "DELETE FROM analysis_history WHERE id=? AND user_id=?",
            (analysis_id, user_id)
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def get_user_stats(user_id: int) -> Dict:
    """
    Purpose : Aggregate statistics across all analyses for a user.
    Input   : user_id (int).
    Output  : Dict with keys: total, fake_count, real_count, avg_confidence.
    Working : Uses SQL aggregate functions (COUNT, AVG) grouped by prediction.
    """
    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT
                 COUNT(*) as total,
                 SUM(CASE WHEN prediction='FAKE' THEN 1 ELSE 0 END) as fake_count,
                 SUM(CASE WHEN prediction='REAL' THEN 1 ELSE 0 END) as real_count,
                 AVG(confidence) as avg_confidence
               FROM analysis_history WHERE user_id=?""",
            (user_id,)
        ).fetchone()
        return dict(row) if row else {"total": 0, "fake_count": 0,
                                      "real_count": 0, "avg_confidence": 0}
    finally:
        conn.close()
