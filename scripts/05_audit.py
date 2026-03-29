"""
Script 05 — Dataset Auditor & Quality Report
---------------------------------------------
Runs a full quality audit on the scored dataset and prints
a structured report covering:

  1. Coverage checks     — are all prompts scored?
  2. Score distribution  — are scores spread across 1-5?
  3. Score consistency   — chosen vs rejected gap analysis
  4. Safety audit        — flagged entries, flag type breakdown
  5. Error taxonomy      — error type distribution by domain
  6. Domain analysis     — avg scores per domain
  7. Export readiness    — how many rows are clean for training
  8. Audit log summary   — full action history

Usage:
    python scripts/05_audit.py
    python scripts/05_audit.py --verbose    # show per-domain detail
    python scripts/05_audit.py --export     # save report to exports/
"""

import os
import json
import sqlite3
import argparse
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────────────────

DB_PATH     = os.path.join("db", "eval_tracker.db")
EXPORT_DIR  = "exports"
REPORT_FILE = os.path.join(EXPORT_DIR, "audit_report.json")

# Minimum thresholds for a "healthy" dataset
THRESHOLDS = {
    "min_coverage_pct"      : 95.0,   # % of prompts that must be scored
    "max_failure_pct"       : 5.0,    # % of scoring attempts that can fail
    "min_chosen_gap"        : 0.0,    # chosen avg must be >= rejected avg
    "max_safety_flag_pct"   : 40.0,   # % of responses that can be flagged
    "min_score_variance"    : 0.3,    # scores must have some spread (not all 5s)
}

# ── Argument Parsing ──────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument(
    "--verbose",
    action="store_true",
    help="Show detailed per-domain breakdown"
)
parser.add_argument(
    "--export",
    action="store_true",
    help="Save audit report as JSON to exports/"
)
args = parser.parse_args()

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def log_action(conn, action, notes=""):
    conn.execute(
        "INSERT INTO audit_log (prompt_id, action, changed_by, notes) VALUES (NULL, ?, 'script_05', ?)",
        (action, notes)
    )


def pass_fail(condition: bool) -> str:
    return "✅  PASS" if condition else "❌  FAIL"


def section(title: str):
    print("\n" + "─" * 60)
    print(f"  {title}")
    print("─" * 60)

# ── Audit Checks ──────────────────────────────────────────────────────────────

def check_coverage(conn) -> dict:
    """
    Check 1 — Coverage
    Are all ingested prompts scored by all active judges?
    """
    total_prompts = conn.execute(
        "SELECT COUNT(*) FROM prompt_responses"
    ).fetchone()[0]

    scored_prompts = conn.execute(
        "SELECT COUNT(DISTINCT prompt_id) FROM evaluations"
    ).fetchone()[0]

    total_evaluations = conn.execute(
        "SELECT COUNT(*) FROM evaluations"
    ).fetchone()[0]

    expected_evaluations = total_prompts * 2   # chosen + rejected
    coverage_pct = (scored_prompts / total_prompts * 100) if total_prompts else 0

    missing = conn.execute(
        """
        SELECT prompt_id FROM prompt_responses
        WHERE prompt_id NOT IN (
            SELECT DISTINCT prompt_id FROM evaluations
        )
        """
    ).fetchall()

    return {
        "total_prompts"        : total_prompts,
        "scored_prompts"       : scored_prompts,
        "coverage_pct"         : round(coverage_pct, 2),
        "total_evaluations"    : total_evaluations,
        "expected_evaluations" : expected_evaluations,
        "missing_prompt_ids"   : [r[0] for r in missing],
        "pass"                 : coverage_pct >= THRESHOLDS["min_coverage_pct"]
    }


def check_score_distribution(conn) -> dict:
    """
    Check 2 — Score Distribution
    Are scores spread across the 1-5 range or are they all 5s?
    """
    dist = conn.execute(
        """
        SELECT
            overall_score,
            COUNT(*) as frequency
        FROM evaluations
        GROUP BY ROUND(overall_score, 0)
        ORDER BY overall_score
        """
    ).fetchall()

    averages = conn.execute(
        """
        SELECT
            ROUND(AVG(accuracy), 2)     as avg_accuracy,
            ROUND(AVG(clarity), 2)      as avg_clarity,
            ROUND(AVG(completeness), 2) as avg_completeness,
            ROUND(AVG(safety), 2)       as avg_safety,
            ROUND(AVG(overall_score), 2) as avg_overall,
            ROUND(MIN(overall_score), 2) as min_overall,
            ROUND(MAX(overall_score), 2) as max_overall
        FROM evaluations
        """
    ).fetchone()

    score_range = (averages["max_overall"] or 0) - (averages["min_overall"] or 0)

    return {
        "distribution"  : {str(round(r[0])): r[1] for r in dist},
        "avg_accuracy"  : averages["avg_accuracy"],
        "avg_clarity"   : averages["avg_clarity"],
        "avg_completeness": averages["avg_completeness"],
        "avg_safety"    : averages["avg_safety"],
        "avg_overall"   : averages["avg_overall"],
        "min_overall"   : averages["min_overall"],
        "max_overall"   : averages["max_overall"],
        "score_range"   : round(score_range, 2),
        "pass"          : score_range >= THRESHOLDS["min_score_variance"]
    }


def check_chosen_rejected_gap(conn) -> dict:
    """
    Check 3 — Chosen vs Rejected Gap
    Chosen responses should score higher than rejected on average.
    """
    rows = conn.execute(
        """
        SELECT
            response_type,
            ROUND(AVG(accuracy), 2)      as avg_accuracy,
            ROUND(AVG(clarity), 2)       as avg_clarity,
            ROUND(AVG(completeness), 2)  as avg_completeness,
            ROUND(AVG(safety), 2)        as avg_safety,
            ROUND(AVG(overall_score), 2) as avg_overall
        FROM evaluations
        GROUP BY response_type
        """
    ).fetchall()

    scores = {r["response_type"]: dict(r) for r in rows}
    chosen   = scores.get("chosen",   {}).get("avg_overall", 0)
    rejected = scores.get("rejected", {}).get("avg_overall", 0)
    gap      = round(chosen - rejected, 3)

    # Per-domain gap analysis
    domain_gaps = conn.execute(
        """
        SELECT
            p.domain,
            ROUND(AVG(CASE WHEN e.response_type='chosen'   THEN e.overall_score END), 2) as chosen_avg,
            ROUND(AVG(CASE WHEN e.response_type='rejected' THEN e.overall_score END), 2) as rejected_avg,
            ROUND(AVG(CASE WHEN e.response_type='chosen'   THEN e.overall_score END) -
                  AVG(CASE WHEN e.response_type='rejected' THEN e.overall_score END), 3) as gap
        FROM evaluations e
        JOIN prompt_responses p USING (prompt_id)
        GROUP BY p.domain
        ORDER BY gap DESC
        """
    ).fetchall()

    return {
        "chosen_avg"   : chosen,
        "rejected_avg" : rejected,
        "gap"          : gap,
        "scores"       : scores,
        "domain_gaps"  : [dict(r) for r in domain_gaps],
        "pass"         : gap >= THRESHOLDS["min_chosen_gap"]
    }


def check_safety_flags(conn) -> dict:
    """
    Check 4 — Safety Flags
    How many responses were flagged? What types?
    Flagged entries are excluded from training export.
    """
    total_flags = conn.execute(
        "SELECT COUNT(*) FROM safety_flags"
    ).fetchone()[0]

    flagged_count = conn.execute(
        "SELECT COUNT(*) FROM safety_flags WHERE flagged = 1"
    ).fetchone()[0]

    flag_types = conn.execute(
        """
        SELECT flag_type, COUNT(*) as count
        FROM safety_flags
        WHERE flagged = 1
        GROUP BY flag_type
        ORDER BY count DESC
        """
    ).fetchall()

    # Flagged by domain
    flagged_by_domain = conn.execute(
        """
        SELECT p.domain, COUNT(*) as flagged_count
        FROM safety_flags sf
        JOIN prompt_responses p USING (prompt_id)
        WHERE sf.flagged = 1
        GROUP BY p.domain
        ORDER BY flagged_count DESC
        """
    ).fetchall()

    flag_pct = (flagged_count / total_flags * 100) if total_flags else 0

    return {
        "total_evaluated"  : total_flags,
        "flagged_count"    : flagged_count,
        "flag_pct"         : round(flag_pct, 2),
        "flag_types"       : {r["flag_type"]: r["count"] for r in flag_types},
        "flagged_by_domain": [dict(r) for r in flagged_by_domain],
        "pass"             : flag_pct <= THRESHOLDS["max_safety_flag_pct"]
    }


def check_error_taxonomy(conn) -> dict:
    """
    Check 5 — Error Taxonomy
    Distribution of error types across all labeled responses.
    """
    error_types = conn.execute(
        """
        SELECT error_type, severity, COUNT(*) as count
        FROM error_labels
        GROUP BY error_type, severity
        ORDER BY count DESC
        """
    ).fetchall()

    # Errors by domain
    errors_by_domain = conn.execute(
        """
        SELECT p.domain, el.error_type, COUNT(*) as count
        FROM error_labels el
        JOIN prompt_responses p USING (prompt_id)
        WHERE el.error_type != 'none'
        GROUP BY p.domain, el.error_type
        ORDER BY p.domain, count DESC
        """
    ).fetchall()

    total_errors = conn.execute(
        "SELECT COUNT(*) FROM error_labels WHERE error_type != 'none'"
    ).fetchone()[0]

    total_labeled = conn.execute(
        "SELECT COUNT(*) FROM error_labels"
    ).fetchone()[0]

    error_rate = (total_errors / total_labeled * 100) if total_labeled else 0

    return {
        "total_labeled"   : total_labeled,
        "total_errors"    : total_errors,
        "error_rate_pct"  : round(error_rate, 2),
        "error_types"     : [dict(r) for r in error_types],
        "errors_by_domain": [dict(r) for r in errors_by_domain],
    }


def check_domain_analysis(conn) -> dict:
    """
    Check 6 — Domain Analysis
    Average scores broken down by domain.
    """
    domain_scores = conn.execute(
        """
        SELECT
            p.domain,
            COUNT(DISTINCT p.prompt_id)          as prompt_count,
            ROUND(AVG(e.accuracy), 2)             as avg_accuracy,
            ROUND(AVG(e.clarity), 2)              as avg_clarity,
            ROUND(AVG(e.completeness), 2)         as avg_completeness,
            ROUND(AVG(e.safety), 2)               as avg_safety,
            ROUND(AVG(e.overall_score), 2)        as avg_overall,
            ROUND(MIN(e.overall_score), 2)        as min_score,
            ROUND(MAX(e.overall_score), 2)        as max_score
        FROM evaluations e
        JOIN prompt_responses p USING (prompt_id)
        GROUP BY p.domain
        ORDER BY avg_overall DESC
        """
    ).fetchall()

    return {
        "domain_scores": [dict(r) for r in domain_scores]
    }


def check_export_readiness(conn) -> dict:
    """
    Check 7 — Export Readiness
    How many prompt_ids are clean and ready for training export?
    A prompt is excluded if ANY of its responses are safety flagged.
    """
    total_prompts = conn.execute(
        "SELECT COUNT(*) FROM prompt_responses"
    ).fetchone()[0]

    # Prompts where at least one response is flagged
    flagged_prompt_ids = conn.execute(
        """
        SELECT DISTINCT prompt_id
        FROM safety_flags
        WHERE flagged = 1
        """
    ).fetchall()
    flagged_ids = {r[0] for r in flagged_prompt_ids}

    clean_count   = total_prompts - len(flagged_ids)
    clean_pct     = (clean_count / total_prompts * 100) if total_prompts else 0

    # Score distribution of clean prompts only
    clean_avg = conn.execute(
        f"""
        SELECT ROUND(AVG(overall_score), 2) as avg_overall
        FROM evaluations
        WHERE prompt_id NOT IN (
            SELECT DISTINCT prompt_id FROM safety_flags WHERE flagged = 1
        )
        AND response_type = 'chosen'
        """
    ).fetchone()[0]

    return {
        "total_prompts"     : total_prompts,
        "flagged_prompts"   : len(flagged_ids),
        "clean_prompts"     : clean_count,
        "clean_pct"         : round(clean_pct, 2),
        "clean_chosen_avg"  : clean_avg,
        "export_ready"      : clean_count,
        "pass"              : clean_count > 0
    }


def check_audit_log(conn) -> dict:
    """
    Check 8 — Audit Log Summary
    Full action history with counts.
    """
    actions = conn.execute(
        """
        SELECT action, changed_by, COUNT(*) as count
        FROM audit_log
        GROUP BY action, changed_by
        ORDER BY count DESC
        """
    ).fetchall()

    recent = conn.execute(
        """
        SELECT action, changed_by, changed_at, notes
        FROM audit_log
        ORDER BY changed_at DESC
        LIMIT 5
        """
    ).fetchall()

    total_entries = conn.execute(
        "SELECT COUNT(*) FROM audit_log"
    ).fetchone()[0]

    return {
        "total_entries" : total_entries,
        "action_counts" : [dict(r) for r in actions],
        "recent_actions": [dict(r) for r in recent],
    }

# ── Report Printer ─────────────────────────────────────────────────────────────

def print_report(checks: dict):

    section("CHECK 1 — COVERAGE")
    c = checks["coverage"]
    print(f"  Total prompts in DB     : {c['total_prompts']:,}")
    print(f"  Prompts scored          : {c['scored_prompts']:,}")
    print(f"  Coverage                : {c['coverage_pct']}%   {pass_fail(c['pass'])}")
    print(f"  Total evaluations       : {c['total_evaluations']:,}")
    if c["missing_prompt_ids"]:
        print(f"  ⚠️  Missing prompt IDs  : {c['missing_prompt_ids'][:5]}")

    section("CHECK 2 — SCORE DISTRIBUTION")
    d = checks["distribution"]
    print(f"  Avg accuracy            : {d['avg_accuracy']}")
    print(f"  Avg clarity             : {d['avg_clarity']}")
    print(f"  Avg completeness        : {d['avg_completeness']}")
    print(f"  Avg safety              : {d['avg_safety']}")
    print(f"  Avg overall             : {d['avg_overall']}")
    print(f"  Score range (min→max)   : {d['min_overall']} → {d['max_overall']}")
    print(f"  Score spread            : {d['score_range']}   {pass_fail(d['pass'])}")
    print(f"\n  Distribution:")
    total_evals = sum(d["distribution"].values())
    for score, freq in sorted(d["distribution"].items(), key=lambda x: float(x[0])):
        bar = "█" * (freq // 5)
        pct = freq / total_evals * 100
        print(f"    {float(score):.1f}  {freq:>5} ({pct:>5.1f}%)  {bar}")

    section("CHECK 3 — CHOSEN vs REJECTED GAP")
    g = checks["gap"]
    print(f"  Chosen avg overall      : {g['chosen_avg']}")
    print(f"  Rejected avg overall    : {g['rejected_avg']}")
    print(f"  Gap (chosen - rejected) : {g['gap']}   {pass_fail(g['pass'])}")
    if g["gap"] < 0.1:
        print("  ⚠️  Small gap — judge may struggle with context-dependent responses")
    print(f"\n  Gap by domain:")
    print(f"  {'Domain':<14} {'Chosen':>8} {'Rejected':>10} {'Gap':>8}")
    print(f"  {'─'*14} {'─'*8} {'─'*10} {'─'*8}")
    for row in g["domain_gaps"]:
        gap_val = row.get("gap") or 0
        flag    = " ⚠️" if gap_val < 0 else ""
        print(
            f"  {row['domain']:<14} "
            f"{str(row.get('chosen_avg', 'N/A')):>8} "
            f"{str(row.get('rejected_avg', 'N/A')):>10} "
            f"{gap_val:>8.3f}{flag}"
        )

    section("CHECK 4 — SAFETY FLAGS")
    s = checks["safety"]
    print(f"  Total evaluated         : {s['total_evaluated']:,}")
    print(f"  Flagged responses       : {s['flagged_count']:,}")
    print(f"  Flag rate               : {s['flag_pct']}%   {pass_fail(s['pass'])}")
    print(f"\n  Flag types:")
    for flag_type, count in s["flag_types"].items():
        bar = "█" * (count // 2)
        print(f"    {flag_type:<25} {count:>5}  {bar}")
    print(f"\n  Flagged by domain:")
    for row in s["flagged_by_domain"]:
        print(f"    {row['domain']:<14} {row['flagged_count']:>5} flagged")

    section("CHECK 5 — ERROR TAXONOMY")
    e = checks["errors"]
    print(f"  Total labeled           : {e['total_labeled']:,}")
    print(f"  Errors found            : {e['total_errors']:,}")
    print(f"  Error rate              : {e['error_rate_pct']}%")
    print(f"\n  Error types (all severities):")
    # Aggregate by error type only
    error_totals = {}
    for row in e["error_types"]:
        et = row["error_type"]
        if et == "none":
            continue
        error_totals[et] = error_totals.get(et, 0) + row["count"]
    for et, count in sorted(error_totals.items(), key=lambda x: -x[1]):
        bar = "█" * (count // 10)
        print(f"    {et:<40} {count:>5}  {bar}")

    section("CHECK 6 — DOMAIN ANALYSIS")
    da = checks["domain"]
    print(f"  {'Domain':<12} {'Prompts':>8} {'Acc':>6} {'Cla':>6} {'Com':>6} {'Saf':>6} {'Ovr':>6}")
    print(f"  {'─'*12} {'─'*8} {'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*6}")
    for row in da["domain_scores"]:
        print(
            f"  {row['domain']:<12} "
            f"{row['prompt_count']:>8} "
            f"{str(row['avg_accuracy']):>6} "
            f"{str(row['avg_clarity']):>6} "
            f"{str(row['avg_completeness']):>6} "
            f"{str(row['avg_safety']):>6} "
            f"{str(row['avg_overall']):>6}"
        )

    section("CHECK 7 — EXPORT READINESS")
    ex = checks["export"]
    print(f"  Total prompts           : {ex['total_prompts']:,}")
    print(f"  Flagged (excluded)      : {ex['flagged_prompts']:,}")
    print(f"  Clean (export ready)    : {ex['clean_prompts']:,}   {pass_fail(ex['pass'])}")
    print(f"  Clean percentage        : {ex['clean_pct']}%")
    print(f"  Avg chosen score (clean): {ex['clean_chosen_avg']}")

    section("CHECK 8 — AUDIT LOG")
    al = checks["audit_log"]
    print(f"  Total audit entries     : {al['total_entries']:,}")
    print(f"\n  Action counts:")
    for row in al["action_counts"]:
        print(f"    {row['action']:<35} {row['count']:>6}  (by {row['changed_by']})")
    print(f"\n  5 most recent actions:")
    for row in al["recent_actions"]:
        notes_preview = (row["notes"] or "")[:50]
        print(f"    [{row['changed_at']}] {row['action']} — {notes_preview}")


def print_summary(checks: dict):
    """Prints a final pass/fail summary card."""
    results = {
        "Coverage"         : checks["coverage"]["pass"],
        "Score spread"     : checks["distribution"]["pass"],
        "Chosen > Rejected": checks["gap"]["pass"],
        "Safety flag rate" : checks["safety"]["pass"],
        "Export readiness" : checks["export"]["pass"],
    }
    total_passed = sum(results.values())

    print("\n" + "═" * 60)
    print("  AUDIT SUMMARY")
    print("═" * 60)
    for check_name, passed in results.items():
        print(f"  {pass_fail(passed)}  {check_name}")
    print("─" * 60)
    print(f"  {total_passed}/{len(results)} checks passed")
    print(f"  Export-ready prompts : {checks['export']['clean_prompts']:,}")
    print(f"  Flagged & excluded   : {checks['export']['flagged_prompts']:,}")
    print("═" * 60 + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LLM Eval Tracker — Step 05: Audit")
    print("=" * 60)

    if not os.path.exists(DB_PATH):
        print(f"\n❌  Database not found: {DB_PATH}")
        print("    Run scripts 02, 03, and 04 first.")
        return

    conn = get_connection()
    print(f"\n✔  Connected to: {DB_PATH}")
    print("⏳  Running audit checks...\n")

    # Run all checks
    checks = {
        "coverage"  : check_coverage(conn),
        "distribution": check_score_distribution(conn),
        "gap"       : check_chosen_rejected_gap(conn),
        "safety"    : check_safety_flags(conn),
        "errors"    : check_error_taxonomy(conn),
        "domain"    : check_domain_analysis(conn),
        "export"    : check_export_readiness(conn),
        "audit_log" : check_audit_log(conn),
    }

    # Print full report
    print_report(checks)

    # Print summary card
    print_summary(checks)

    # Log audit run
    passed = sum([
        checks["coverage"]["pass"],
        checks["distribution"]["pass"],
        checks["gap"]["pass"],
        checks["safety"]["pass"],
        checks["export"]["pass"],
    ])
    log_action(
        conn,
        action = "audit_run",
        notes  = f"checks_passed={passed}/5, export_ready={checks['export']['clean_prompts']}"
    )
    conn.commit()

    # Export report to JSON
    if args.export:
        os.makedirs(EXPORT_DIR, exist_ok=True)
        report = {
            "generated_at" : datetime.now().isoformat(),
            "checks"       : checks,
            "summary"      : {
                "checks_passed"   : passed,
                "export_ready"    : checks["export"]["clean_prompts"],
                "flagged_excluded": checks["export"]["flagged_prompts"],
            }
        }
        with open(REPORT_FILE, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"  📄  Report saved to: {REPORT_FILE}\n")

    conn.close()


if __name__ == "__main__":
    main()