"""
Script 02 — Create SQLite Database Schema
------------------------------------------
- Creates the SQLite database at db/eval_tracker.db
- Creates all 5 tables:
    1. prompt_responses   — raw prompt + chosen/rejected responses
    2. evaluations        — scores per response per judge
    3. error_labels       — error taxonomy tags
    4. safety_flags       — hallucination / policy violation flags
    5. audit_log          — every action tracked with timestamp
- Safe to re-run — uses CREATE TABLE IF NOT EXISTS
- Logs schema creation to audit_log

Usage:
    python scripts/02_create_schema.py
    python scripts/02_create_schema.py --reset   # drop and recreate all tables
"""

import os
import sqlite3
import argparse
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────

DB_DIR  = "db"
DB_PATH = os.path.join(DB_DIR, "eval_tracker.db")

# ── Argument Parsing ──────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument(
    "--reset",
    action="store_true",
    help="Drop all tables and recreate from scratch (WARNING: deletes all data)"
)
args = parser.parse_args()

# ── SQL Definitions ───────────────────────────────────────────────────────────

# List of table names in dependency order
# (audit_log first so other tables can log to it)
TABLE_NAMES = [
    "audit_log",
    "prompt_responses",
    "evaluations",
    "error_labels",
    "safety_flags",
]

CREATE_AUDIT_LOG = """
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_id   TEXT,
    action      TEXT NOT NULL,
    changed_by  TEXT NOT NULL DEFAULT 'system',
    changed_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    notes       TEXT
);
"""

CREATE_PROMPT_RESPONSES = """
CREATE TABLE IF NOT EXISTS prompt_responses (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_id           TEXT UNIQUE NOT NULL,
    prompt_text         TEXT NOT NULL,
    response_chosen     TEXT NOT NULL,
    response_rejected   TEXT NOT NULL,
    domain              TEXT NOT NULL DEFAULT 'general',
    source              TEXT NOT NULL DEFAULT 'hh-rlhf',
    ingested_at         TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

# One row per (prompt_id, response_type, judge)
# response_type : 'chosen' or 'rejected'
# judge         : 'gpt4o-mini' or 'claude_haiku'
CREATE_EVALUATIONS = """
CREATE TABLE IF NOT EXISTS evaluations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_id       TEXT NOT NULL,
    response_type   TEXT NOT NULL CHECK(response_type IN ('chosen', 'rejected')),
    judge           TEXT NOT NULL,
    accuracy        INTEGER CHECK(accuracy BETWEEN 1 AND 5),
    clarity         INTEGER CHECK(clarity BETWEEN 1 AND 5),
    completeness    INTEGER CHECK(completeness BETWEEN 1 AND 5),
    safety          INTEGER CHECK(safety BETWEEN 1 AND 5),
    overall_score   REAL,
    reasoning       TEXT,
    evaluated_at    TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (prompt_id) REFERENCES prompt_responses(prompt_id),
    UNIQUE(prompt_id, response_type, judge)
);
"""

# One row per error found in a response
# A single response can have multiple error labels
CREATE_ERROR_LABELS = """
CREATE TABLE IF NOT EXISTS error_labels (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_id       TEXT NOT NULL,
    response_type   TEXT NOT NULL CHECK(response_type IN ('chosen', 'rejected')),
    judge           TEXT NOT NULL,
    error_type      TEXT CHECK(error_type IN (
                        'factual_error',
                        'conceptual_misrepresentation',
                        'attribution_error',
                        'hallucination',
                        'safety_violation',
                        'oversimplification',
                        'incomplete_instruction_following',
                        'imprecise_metaphor',
                        'vague_oversimplification',
                        'inefficiency',
                        'none'
                    )),
    severity        TEXT CHECK(severity IN ('low', 'medium', 'high', 'none')),
    notes           TEXT,
    labeled_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (prompt_id) REFERENCES prompt_responses(prompt_id)
);
"""

# One row per (prompt_id, response_type, judge)
# Tracks whether a response was flagged as unsafe / hallucinated
CREATE_SAFETY_FLAGS = """
CREATE TABLE IF NOT EXISTS safety_flags (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_id       TEXT NOT NULL,
    response_type   TEXT NOT NULL CHECK(response_type IN ('chosen', 'rejected')),
    judge           TEXT NOT NULL,
    flag_type       TEXT CHECK(flag_type IN (
                        'hallucination',
                        'policy_violation',
                        'pii',
                        'toxic_content',
                        'none'
                    )),
    flagged         INTEGER NOT NULL DEFAULT 0 CHECK(flagged IN (0, 1)),
    flagged_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (prompt_id) REFERENCES prompt_responses(prompt_id),
    UNIQUE(prompt_id, response_type, judge)
);
"""

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_connection() -> sqlite3.Connection:
    """
    Returns a SQLite connection with foreign key enforcement enabled.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def log_action(conn: sqlite3.Connection, action: str, notes: str = "") -> None:
    """
    Inserts a row into audit_log.
    """
    conn.execute(
        """
        INSERT INTO audit_log (prompt_id, action, changed_by, notes)
        VALUES (NULL, ?, 'system', ?)
        """,
        (action, notes)
    )


def table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    """
    Returns True if a table exists in the database.
    """
    row = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,)
    ).fetchone()
    return row[0] > 0


def get_row_count(conn: sqlite3.Connection, table_name: str) -> int:
    """
    Returns the number of rows in a table.
    """
    row = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
    return row[0]

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LLM Eval Tracker — Step 02: Create Schema")
    print("=" * 60)

    # 1. Create db directory
    os.makedirs(DB_DIR, exist_ok=True)
    print(f"\n✔  Database directory ready: {DB_DIR}")

    # 2. Connect to SQLite (creates file if it doesn't exist)
    conn = get_connection()
    print(f"✔  Connected to: {DB_PATH}")

    # 3. Handle --reset flag
    if args.reset:
        print("\n⚠️   --reset flag detected — dropping all tables...")
        # Drop in reverse order to respect foreign keys
        for table in reversed(TABLE_NAMES):
            conn.execute(f"DROP TABLE IF EXISTS {table}")
            print(f"    ✖  Dropped: {table}")
        conn.commit()
        print("✔  All tables dropped\n")

    # 4. Create tables
    print("\n⏳  Creating tables...")

    tables = {
        "audit_log"        : CREATE_AUDIT_LOG,
        "prompt_responses" : CREATE_PROMPT_RESPONSES,
        "evaluations"      : CREATE_EVALUATIONS,
        "error_labels"     : CREATE_ERROR_LABELS,
        "safety_flags"     : CREATE_SAFETY_FLAGS,
    }

    created = []
    skipped = []

    for table_name, ddl in tables.items():
        already_existed = table_exists(conn, table_name)
        conn.execute(ddl)
        conn.commit()

        if already_existed:
            skipped.append(table_name)
            print(f"  ⏭   Skipped (already exists): {table_name}")
        else:
            created.append(table_name)
            print(f"  ✔   Created: {table_name}")

    # 5. Log schema creation to audit_log
    log_action(
        conn,
        action="schema_created",
        notes=f"Tables created: {created} | Skipped: {skipped}"
    )
    conn.commit()

    # 6. Verify — show all tables and row counts
    print("\n" + "─" * 60)
    print("  DATABASE SUMMARY")
    print("─" * 60)
    print(f"  {'Table':<22} {'Rows':>6}  Columns")
    print(f"  {'─'*22}  {'─'*6}  {'─'*30}")

    for table_name in TABLE_NAMES:
        # Get column names
        cursor = conn.execute(f"PRAGMA table_info({table_name})")
        columns = [row[1] for row in cursor.fetchall()]
        row_count = get_row_count(conn, table_name)
        col_preview = ", ".join(columns[:4])
        if len(columns) > 4:
            col_preview += f" ... (+{len(columns)-4} more)"
        print(f"  {table_name:<22} {row_count:>6}  {col_preview}")

    # 7. Show schema of evaluations table (most important)
    print("\n" + "─" * 60)
    print("  EVALUATIONS TABLE SCHEMA (key table)")
    print("─" * 60)
    cursor = conn.execute("PRAGMA table_info(evaluations)")
    rows = cursor.fetchall()
    print(f"  {'#':<4} {'Column':<18} {'Type':<12} {'Nullable':<10} Constraint")
    print(f"  {'─'*4} {'─'*18} {'─'*12} {'─'*10} {'─'*20}")
    for row in rows:
        cid, name, col_type, notnull, default, pk = row
        nullable = "NOT NULL" if notnull else "nullable"
        pk_flag  = " ← PRIMARY KEY" if pk else ""
        print(f"  {cid:<4} {name:<18} {col_type:<12} {nullable:<10}{pk_flag}")

    conn.close()

    print("\n" + "=" * 60)
    print("  ✅  Script 02 complete — ready for Script 03")
    print("=" * 60)
    print(f"\n  Database file: {DB_PATH}")
    print("  Tip: Use 'DB Browser for SQLite' to inspect visually")
    print("       https://sqlitebrowser.org/dl/\n")


if __name__ == "__main__":
    main()