"""
Script 03 — Ingest Data into SQLite
-------------------------------------
- Reads data/processed/sampled_data.csv
- Inserts all rows into prompt_responses table
- Skips duplicates safely (INSERT OR IGNORE)
- Logs every insert to audit_log
- Prints ingestion summary report

Usage:
    python scripts/03_ingest_data.py
"""

import os
import sqlite3
import pandas as pd
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────

DB_PATH    = os.path.join("db", "eval_tracker.db")
CSV_PATH   = os.path.join("data", "processed", "sampled_data.csv")
BATCH_SIZE = 50   # insert rows in batches, log progress every N rows

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def log_action(
    conn: sqlite3.Connection,
    action: str,
    prompt_id: str = None,
    notes: str = ""
) -> None:
    conn.execute(
        """
        INSERT INTO audit_log (prompt_id, action, changed_by, notes)
        VALUES (?, ?, 'script_03', ?)
        """,
        (prompt_id, action, notes)
    )


def get_existing_prompt_ids(conn: sqlite3.Connection) -> set:
    """
    Returns set of prompt_ids already in the database.
    Used to detect duplicates before inserting.
    """
    rows = conn.execute("SELECT prompt_id FROM prompt_responses").fetchall()
    return {row[0] for row in rows}


def validate_row(row: pd.Series) -> list[str]:
    """
    Validates a single row before inserting.
    Returns list of error messages (empty = valid).
    """
    errors = []

    if not isinstance(row["prompt_id"], str) or not row["prompt_id"].strip():
        errors.append("prompt_id is empty or invalid")

    if not isinstance(row["prompt_text"], str) or len(row["prompt_text"]) < 5:
        errors.append("prompt_text too short or invalid")

    if not isinstance(row["response_chosen"], str) or len(row["response_chosen"]) < 5:
        errors.append("response_chosen too short or invalid")

    if not isinstance(row["response_rejected"], str) or len(row["response_rejected"]) < 5:
        errors.append("response_rejected too short or invalid")

    if row["response_chosen"] == row["response_rejected"]:
        errors.append("chosen and rejected responses are identical")

    valid_domains = {
        "safety", "code", "health", "finance",
        "creative", "factual", "opinion", "advice", "general"
    }
    if row["domain"] not in valid_domains:
        errors.append(f"unknown domain: {row['domain']}")

    return errors


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LLM Eval Tracker — Step 03: Ingest Data")
    print("=" * 60)

    # 1. Check CSV exists
    if not os.path.exists(CSV_PATH):
        print(f"\n❌  CSV not found at: {CSV_PATH}")
        print("    Please run Script 01 first.")
        return

    # 2. Check DB exists
    if not os.path.exists(DB_PATH):
        print(f"\n❌  Database not found at: {DB_PATH}")
        print("    Please run Script 02 first.")
        return

    # 3. Load CSV
    df = pd.read_csv(CSV_PATH)
    print(f"\n✔  Loaded CSV: {len(df):,} rows from {CSV_PATH}")

    # 4. Connect to DB
    conn = get_connection()
    print(f"✔  Connected to: {DB_PATH}")

    # 5. Check what's already in the DB
    existing_ids = get_existing_prompt_ids(conn)
    if existing_ids:
        print(f"\n⚠️   Found {len(existing_ids)} existing rows in prompt_responses")
        print("    Duplicate prompt_ids will be skipped automatically")
    else:
        print("\n✔  prompt_responses table is empty — inserting all rows")

    # 6. Ingest rows
    print(f"\n⏳  Ingesting {len(df):,} rows (batch size = {BATCH_SIZE})...\n")

    inserted  = 0
    skipped   = 0
    invalid   = 0
    errors    = []

    for i, row in df.iterrows():

        # 6a. Validate row
        row_errors = validate_row(row)
        if row_errors:
            invalid += 1
            errors.append({
                "prompt_id": row.get("prompt_id", f"row_{i}"),
                "errors"   : row_errors
            })
            log_action(
                conn,
                action    = "ingest_skipped_invalid",
                prompt_id = str(row.get("prompt_id", "")),
                notes     = "; ".join(row_errors)
            )
            continue

        # 6b. Skip if already exists
        if row["prompt_id"] in existing_ids:
            skipped += 1
            continue

        # 6c. Insert into prompt_responses
        conn.execute(
            """
            INSERT OR IGNORE INTO prompt_responses
                (prompt_id, prompt_text, response_chosen,
                 response_rejected, domain, source)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                row["prompt_id"],
                row["prompt_text"],
                row["response_chosen"],
                row["response_rejected"],
                row["domain"],
                "hh-rlhf"
            )
        )

        # 6d. Log the insert
        log_action(
            conn,
            action    = "prompt_ingested",
            prompt_id = row["prompt_id"],
            notes     = f"domain={row['domain']}"
        )

        inserted += 1
        existing_ids.add(row["prompt_id"])

        # 6e. Commit and print progress every BATCH_SIZE rows
        if inserted % BATCH_SIZE == 0:
            conn.commit()
            print(f"  ↳  {inserted} rows inserted...")

    # 7. Final commit
    conn.commit()

    # 8. Log ingestion summary to audit_log
    log_action(
        conn,
        action = "ingestion_complete",
        notes  = (
            f"inserted={inserted}, "
            f"skipped_duplicates={skipped}, "
            f"skipped_invalid={invalid}"
        )
    )
    conn.commit()

    # 9. Verify counts in DB
    total_in_db = conn.execute(
        "SELECT COUNT(*) FROM prompt_responses"
    ).fetchone()[0]

    # 10. Domain breakdown from DB
    domain_rows = conn.execute(
        """
        SELECT domain, COUNT(*) as count
        FROM prompt_responses
        GROUP BY domain
        ORDER BY count DESC
        """
    ).fetchall()

    # 11. Print summary report
    print("\n" + "─" * 60)
    print("  INGESTION SUMMARY")
    print("─" * 60)
    print(f"  Rows in CSV          : {len(df):,}")
    print(f"  Successfully inserted: {inserted:,}")
    print(f"  Skipped (duplicates) : {skipped:,}")
    print(f"  Skipped (invalid)    : {invalid:,}")
    print(f"  Total in DB now      : {total_in_db:,}")

    if errors:
        print(f"\n  ⚠️   Invalid rows ({len(errors)}):")
        for e in errors[:5]:   # show max 5
            print(f"       {e['prompt_id']}: {e['errors']}")
        if len(errors) > 5:
            print(f"       ... and {len(errors)-5} more")

    print("\n" + "─" * 60)
    print("  DOMAIN BREAKDOWN (in database)")
    print("─" * 60)
    for row in domain_rows:
        domain, count = row[0], row[1]
        bar = "█" * (count // 5)
        pct = (count / total_in_db) * 100
        print(f"  {domain:<12} {count:>4} rows  {pct:>5.1f}%  {bar}")

    # 12. Sample row from DB to confirm data looks right
    sample = conn.execute(
        """
        SELECT prompt_id, domain,
               substr(prompt_text, 1, 80)      as prompt_preview,
               substr(response_chosen, 1, 80)  as chosen_preview,
               substr(response_rejected, 1, 80) as rejected_preview
        FROM prompt_responses
        LIMIT 1
        """
    ).fetchone()

    print("\n" + "─" * 60)
    print("  SAMPLE ROW FROM DATABASE")
    print("─" * 60)
    print(f"\n  prompt_id : {sample['prompt_id']}")
    print(f"  domain    : {sample['domain']}")
    print(f"\n  prompt    : {sample['prompt_preview']}...")
    print(f"\n  chosen    : {sample['chosen_preview']}...")
    print(f"\n  rejected  : {sample['rejected_preview']}...")

    # 13. Audit log count
    audit_count = conn.execute(
        "SELECT COUNT(*) FROM audit_log"
    ).fetchone()[0]
    print(f"\n  audit_log entries    : {audit_count:,}")

    conn.close()

    print("\n" + "=" * 60)
    print("  ✅  Script 03 complete — ready for Script 04")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()