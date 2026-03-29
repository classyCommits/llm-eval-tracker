"""
Script 06 — Inter-Judge Agreement Analysis
-------------------------------------------
Computes agreement metrics between all judge pairs
on the overlapping prompt set (prompts scored by all judges).

Metrics computed:
  1. Cohen's Kappa          — preference agreement (chosen > rejected)
  2. Spearman Correlation   — score correlation per dimension
  3. Exact Agreement Rate   — % identical scores
  4. Judge Bias Analysis    — which judge is most generous/strict
  5. Domain Disagreement    — which domains cause most disagreement
  6. Outlier Detection      — prompts where one judge is the odd one out
  7. Reliability Score      — overall dataset reliability

Output:
  → Printed report
  → exports/inter_judge_report.json  (with --export)

Usage:
    python scripts/06_inter_judge.py
    python scripts/06_inter_judge.py --export
    python scripts/06_inter_judge.py --verbose
"""

import os
import json
import sqlite3
import argparse
from collections  import defaultdict
from scipy        import stats
from sklearn.metrics import cohen_kappa_score
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────

DB_PATH    = os.path.join("db", "eval_tracker.db")
EXPORT_DIR = "exports"
REPORT_FILE = os.path.join(EXPORT_DIR, "inter_judge_report.json")

# Judges to compare — only those with overlapping prompts
JUDGES     = ["gpt4o-mini", "gpt-5.3", "gemini-3-flash"]
DIMENSIONS = ["accuracy", "clarity", "completeness", "safety", "overall_score"]

# Kappa interpretation thresholds
KAPPA_LABELS = [
    (0.80, "Almost Perfect"),
    (0.60, "Substantial"),
    (0.40, "Moderate"),
    (0.20, "Fair"),
    (0.00, "Slight"),
    (-1.0, "Poor"),
]

# ── Argument Parsing ──────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument(
    "--export",
    action="store_true",
    help="Save full report as JSON to exports/"
)
parser.add_argument(
    "--verbose",
    action="store_true",
    help="Show per-prompt outlier details"
)
args = parser.parse_args()

# ── Database Helpers ──────────────────────────────────────────────────────────

def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def log_action(conn, action, notes=""):
    conn.execute(
        "INSERT INTO audit_log (prompt_id, action, changed_by, notes) "
        "VALUES (NULL, ?, 'script_06', ?)",
        (action, notes)
    )

# ── Data Loading ──────────────────────────────────────────────────────────────

def load_scores(conn) -> dict:
    """
    Loads all scores for the overlapping prompt set.

    Returns nested dict:
      scores[judge][prompt_id][response_type][dimension] = value

    Only includes prompts scored by ALL judges.
    """
    # Find prompt_ids scored by ALL judges
    judge_sets = []
    for judge in JUDGES:
        rows = conn.execute(
            "SELECT DISTINCT prompt_id FROM evaluations WHERE judge = ?",
            (judge,)
        ).fetchall()
        judge_sets.append({r[0] for r in rows})

    # Intersection — prompts scored by every judge
    overlapping = judge_sets[0]
    for s in judge_sets[1:]:
        overlapping = overlapping & s

    print(f"✔  Overlapping prompts (scored by all {len(JUDGES)} judges): "
          f"{len(overlapping)}")

    if not overlapping:
        print("❌  No overlapping prompts found")
        return {}

    # Load scores for overlapping prompts
    placeholders = ",".join("?" * len(overlapping))
    prompt_list  = list(overlapping)

    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    for judge in JUDGES:
        rows = conn.execute(
            f"""
            SELECT prompt_id, response_type,
                   accuracy, clarity, completeness,
                   safety, overall_score
            FROM evaluations
            WHERE judge = ?
              AND prompt_id IN ({placeholders})
            """,
            [judge] + prompt_list
        ).fetchall()

        for row in rows:
            pid   = row["prompt_id"]
            rtype = row["response_type"]
            for dim in DIMENSIONS:
                scores[judge][pid][rtype][dim] = row[dim]

    return dict(scores), list(overlapping)


def load_domain_map(conn, prompt_ids: list) -> dict:
    """Returns dict of prompt_id → domain."""
    placeholders = ",".join("?" * len(prompt_ids))
    rows = conn.execute(
        f"SELECT prompt_id, domain FROM prompt_responses "
        f"WHERE prompt_id IN ({placeholders})",
        prompt_ids
    ).fetchall()
    return {r["prompt_id"]: r["domain"] for r in rows}

# ── Metric Helpers ────────────────────────────────────────────────────────────

def kappa_label(kappa: float) -> str:
    for threshold, label in KAPPA_LABELS:
        if kappa >= threshold:
            return label
    return "Poor"


def get_preference_labels(scores: dict, prompt_ids: list, judge: str) -> list:
    """
    Returns binary preference labels for a judge:
      1 = chosen scored higher than rejected
      0 = rejected scored >= chosen
    """
    labels = []
    for pid in prompt_ids:
        chosen   = scores[judge][pid].get("chosen",   {}).get("overall_score", 0) or 0
        rejected = scores[judge][pid].get("rejected", {}).get("overall_score", 0) or 0
        labels.append(1 if chosen > rejected else 0)
    return labels


def get_dim_scores(scores: dict, prompt_ids: list,
                   judge: str, response_type: str, dim: str) -> list:
    """Returns list of dimension scores for a judge/response_type/dimension."""
    result = []
    for pid in prompt_ids:
        val = scores[judge][pid].get(response_type, {}).get(dim)
        result.append(val if val is not None else 0)
    return result

# ── Analysis Functions ────────────────────────────────────────────────────────

def compute_pairwise_kappa(scores: dict, prompt_ids: list) -> dict:
    """
    Computes Cohen's Kappa between each pair of judges
    based on preference labels (chosen > rejected).
    """
    results = {}
    pairs   = [
        (JUDGES[i], JUDGES[j])
        for i in range(len(JUDGES))
        for j in range(i+1, len(JUDGES))
    ]

    for j1, j2 in pairs:
        labels1 = get_preference_labels(scores, prompt_ids, j1)
        labels2 = get_preference_labels(scores, prompt_ids, j2)

        try:
            kappa = cohen_kappa_score(labels1, labels2)
        except Exception:
            kappa = 0.0

        agree_count = sum(l1 == l2 for l1, l2 in zip(labels1, labels2))
        agree_pct   = round(agree_count / len(prompt_ids) * 100, 1)

        results[f"{j1} vs {j2}"] = {
            "kappa"      : round(kappa, 4),
            "label"      : kappa_label(kappa),
            "agree_count": agree_count,
            "agree_pct"  : agree_pct,
            "total"      : len(prompt_ids),
        }

    return results


def compute_spearman(scores: dict, prompt_ids: list) -> dict:
    """
    Computes Spearman correlation between each judge pair
    per dimension on chosen responses.
    """
    results  = {}
    pairs    = [
        (JUDGES[i], JUDGES[j])
        for i in range(len(JUDGES))
        for j in range(i+1, len(JUDGES))
    ]

    for j1, j2 in pairs:
        pair_key   = f"{j1} vs {j2}"
        results[pair_key] = {}

        for dim in DIMENSIONS:
            s1 = get_dim_scores(scores, prompt_ids, j1, "chosen", dim)
            s2 = get_dim_scores(scores, prompt_ids, j2, "chosen", dim)

            try:
                rho, pval = stats.spearmanr(s1, s2)
            except Exception:
                rho, pval = 0.0, 1.0

            results[pair_key][dim] = {
                "rho"   : round(rho, 4),
                "pvalue": round(pval, 4),
                "sig"   : pval < 0.05,
            }

    return results


def compute_exact_agreement(scores: dict, prompt_ids: list) -> dict:
    """
    Computes exact agreement rate — % of prompts where
    ALL judges give the exact same rounded overall score.
    """
    exact_match   = 0
    near_match    = 0   # within 0.5 of each other
    all_agree_pref = 0  # all agree chosen > rejected

    per_prompt = []

    for pid in prompt_ids:
        # Overall scores from all judges on chosen response
        overall_scores = []
        for judge in JUDGES:
            val = scores[judge][pid].get("chosen", {}).get("overall_score")
            if val is not None:
                overall_scores.append(val)

        if len(overall_scores) < len(JUDGES):
            continue

        # Exact match
        rounded = [round(s) for s in overall_scores]
        is_exact = len(set(rounded)) == 1

        # Near match — max diff <= 0.5
        is_near = (max(overall_scores) - min(overall_scores)) <= 0.5

        # All prefer chosen
        prefs = []
        for judge in JUDGES:
            c = scores[judge][pid].get("chosen",   {}).get("overall_score", 0) or 0
            r = scores[judge][pid].get("rejected", {}).get("overall_score", 0) or 0
            prefs.append(c > r)
        all_pref = all(prefs)

        if is_exact:
            exact_match += 1
        if is_near:
            near_match += 1
        if all_pref:
            all_agree_pref += 1

        per_prompt.append({
            "prompt_id"     : pid,
            "scores"        : overall_scores,
            "is_exact"      : is_exact,
            "is_near"       : is_near,
            "all_agree_pref": all_pref,
            "range"         : round(max(overall_scores) - min(overall_scores), 2)
        })

    n = len(per_prompt)
    return {
        "total"            : n,
        "exact_match"      : exact_match,
        "exact_match_pct"  : round(exact_match / n * 100, 1) if n else 0,
        "near_match"       : near_match,
        "near_match_pct"   : round(near_match  / n * 100, 1) if n else 0,
        "all_agree_pref"   : all_agree_pref,
        "all_agree_pref_pct": round(all_agree_pref / n * 100, 1) if n else 0,
        "per_prompt"       : per_prompt,
    }


def compute_bias_analysis(scores: dict, prompt_ids: list) -> dict:
    """
    Computes per-judge bias — average scores per dimension.
    Shows which judge is most generous or most strict.
    """
    results = {}

    for judge in JUDGES:
        dim_avgs = {}
        for dim in DIMENSIONS:
            vals = get_dim_scores(scores, prompt_ids, judge, "chosen", dim)
            vals = [v for v in vals if v > 0]
            dim_avgs[dim] = round(np.mean(vals), 3) if vals else 0.0

        # Chosen-rejected gap
        chosen_scores   = [
            scores[judge][pid].get("chosen",   {}).get("overall_score", 0) or 0
            for pid in prompt_ids
        ]
        rejected_scores = [
            scores[judge][pid].get("rejected", {}).get("overall_score", 0) or 0
            for pid in prompt_ids
        ]
        gap = round(np.mean(chosen_scores) - np.mean(rejected_scores), 3)

        results[judge] = {
            "dim_averages"      : dim_avgs,
            "chosen_avg"        : round(np.mean(chosen_scores), 3),
            "rejected_avg"      : round(np.mean(rejected_scores), 3),
            "chosen_rejected_gap": gap,
        }

    # Rank judges by generosity (avg overall chosen score)
    ranked = sorted(
        results.items(),
        key=lambda x: x[1]["dim_averages"].get("overall_score", 0),
        reverse=True
    )
    for rank, (judge, _) in enumerate(ranked, 1):
        results[judge]["generosity_rank"] = rank

    return results


def compute_domain_disagreement(scores: dict,
                                 prompt_ids: list,
                                 domain_map: dict) -> dict:
    """
    Computes average score disagreement (std dev across judges)
    per domain. Higher = judges disagree more in that domain.
    """
    domain_scores = defaultdict(list)

    for pid in prompt_ids:
        domain = domain_map.get(pid, "unknown")
        judge_scores = []
        for judge in JUDGES:
            val = scores[judge][pid].get("chosen", {}).get("overall_score")
            if val is not None:
                judge_scores.append(val)

        if len(judge_scores) >= 2:
            disagreement = round(float(np.std(judge_scores)), 4)
            domain_scores[domain].append(disagreement)

    results = {}
    for domain, disags in domain_scores.items():
        results[domain] = {
            "avg_disagreement" : round(np.mean(disags), 4),
            "max_disagreement" : round(np.max(disags),  4),
            "prompt_count"     : len(disags),
        }

    # Sort by disagreement descending
    results = dict(
        sorted(results.items(),
               key=lambda x: x[1]["avg_disagreement"],
               reverse=True)
    )
    return results


def detect_outliers(scores: dict,
                    prompt_ids: list,
                    domain_map: dict) -> list:
    """
    Detects prompts where one judge disagrees significantly
    with the other two (outlier threshold: 1.0 point difference).
    """
    outliers = []
    THRESHOLD = 1.0

    for pid in prompt_ids:
        judge_scores = {}
        for judge in JUDGES:
            val = scores[judge][pid].get("chosen", {}).get("overall_score")
            if val is not None:
                judge_scores[judge] = val

        if len(judge_scores) < 3:
            continue

        vals   = list(judge_scores.values())
        mean   = np.mean(vals)
        spread = max(vals) - min(vals)

        if spread >= THRESHOLD:
            # Find the outlier judge
            outlier_judge = max(
                judge_scores,
                key=lambda j: abs(judge_scores[j] - mean)
            )
            outliers.append({
                "prompt_id"    : pid,
                "domain"       : domain_map.get(pid, "unknown"),
                "scores"       : judge_scores,
                "spread"       : round(spread, 2),
                "mean"         : round(mean, 2),
                "outlier_judge": outlier_judge,
                "outlier_score": round(judge_scores[outlier_judge], 2),
            })

    # Sort by spread descending
    outliers.sort(key=lambda x: x["spread"], reverse=True)
    return outliers


def compute_reliability_score(kappa_results: dict,
                               spearman_results: dict,
                               exact_results: dict) -> dict:
    """
    Computes a single weighted reliability score for the dataset.

    Weights:
      40% — avg Cohen's Kappa (preference agreement)
      40% — avg Spearman rho on overall_score
      20% — exact/near match rate
    """
    kappas = [v["kappa"] for v in kappa_results.values()]
    avg_kappa = np.mean(kappas) if kappas else 0

    rhos = []
    for pair_data in spearman_results.values():
        rho = pair_data.get("overall_score", {}).get("rho", 0)
        rhos.append(rho)
    avg_rho = np.mean(rhos) if rhos else 0

    near_pct = exact_results.get("near_match_pct", 0) / 100

    reliability = round(
        0.40 * max(avg_kappa, 0) +
        0.40 * max(avg_rho,   0) +
        0.20 * near_pct,
        4
    )

    if reliability >= 0.80:
        label = "Excellent"
    elif reliability >= 0.60:
        label = "Good"
    elif reliability >= 0.40:
        label = "Moderate"
    else:
        label = "Low — needs more annotation guidelines"

    return {
        "reliability_score": reliability,
        "reliability_pct"  : round(reliability * 100, 1),
        "label"            : label,
        "components"       : {
            "avg_kappa"       : round(avg_kappa, 4),
            "avg_spearman_rho": round(avg_rho,   4),
            "near_match_pct"  : exact_results.get("near_match_pct", 0),
        }
    }

# ── Report Printer ────────────────────────────────────────────────────────────

def section(title: str):
    print("\n" + "─" * 60)
    print(f"  {title}")
    print("─" * 60)


def print_report(kappa, spearman, exact, bias, domain_disag, outliers, reliability):

    section("METRIC 1 — COHEN'S KAPPA (Preference Agreement)")
    print("  Measures: do judges agree on which response is better?\n")
    print(f"  {'Judge Pair':<30} {'Kappa':>7} {'Agreement':>10}  Interpretation")
    print(f"  {'─'*30} {'─'*7} {'─'*10}  {'─'*20}")
    for pair, data in kappa.items():
        print(
            f"  {pair:<30} {data['kappa']:>7.4f} "
            f"{data['agree_pct']:>9.1f}%  {data['label']}"
        )

    section("METRIC 2 — SPEARMAN CORRELATION (Score Correlation)")
    print("  Measures: do judge scores move together?\n")
    print(f"  {'Judge Pair':<30} {'Acc':>6} {'Cla':>6} {'Com':>6} {'Saf':>6} {'Ovr':>6}")
    print(f"  {'─'*30} {'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*6}")
    for pair, dims in spearman.items():
        row = f"  {pair:<30}"
        for dim in ["accuracy", "clarity", "completeness", "safety", "overall_score"]:
            rho = dims.get(dim, {}).get("rho", 0)
            sig = "*" if dims.get(dim, {}).get("sig") else " "
            row += f" {rho:>5.3f}{sig}"
        print(row)
    print("\n  * = statistically significant (p < 0.05)")

    section("METRIC 3 — EXACT & NEAR AGREEMENT")
    print(f"  Total overlapping prompts   : {exact['total']}")
    print(f"  Exact score match (all 3)   : {exact['exact_match']} "
          f"({exact['exact_match_pct']}%)")
    print(f"  Near match (within 0.5)     : {exact['near_match']} "
          f"({exact['near_match_pct']}%)")
    print(f"  All agree chosen > rejected : {exact['all_agree_pref']} "
          f"({exact['all_agree_pref_pct']}%)")

    section("METRIC 4 — JUDGE BIAS ANALYSIS")
    print("  Avg scores on chosen responses (higher = more generous)\n")
    print(f"  {'Judge':<14} {'Acc':>6} {'Cla':>6} {'Com':>6} {'Saf':>6} "
          f"{'Ovr':>6} {'Gap':>7}  Rank")
    print(f"  {'─'*14} {'─'*6} {'─'*6} {'─'*6} {'─'*6} "
          f"{'─'*6} {'─'*7}  {'─'*10}")
    for judge, data in bias.items():
        dims = data["dim_averages"]
        rank_label = ["Most Generous", "Middle", "Strictest"][
            data["generosity_rank"] - 1
        ] if data["generosity_rank"] <= 3 else ""
        print(
            f"  {judge:<14} "
            f"{dims.get('accuracy',0):>6.2f} "
            f"{dims.get('clarity',0):>6.2f} "
            f"{dims.get('completeness',0):>6.2f} "
            f"{dims.get('safety',0):>6.2f} "
            f"{dims.get('overall_score',0):>6.2f} "
            f"{data['chosen_rejected_gap']:>7.3f}  "
            f"{rank_label}"
        )

    section("METRIC 5 — DOMAIN DISAGREEMENT")
    print("  Higher = judges disagree more in that domain\n")
    print(f"  {'Domain':<14} {'Avg Disagree':>14} {'Max Disagree':>14} {'Prompts':>8}")
    print(f"  {'─'*14} {'─'*14} {'─'*14} {'─'*8}")
    for domain, data in domain_disag.items():
        flag = " ⚠️" if data["avg_disagreement"] > 0.5 else ""
        print(
            f"  {domain:<14} "
            f"{data['avg_disagreement']:>14.4f} "
            f"{data['max_disagreement']:>14.4f} "
            f"{data['prompt_count']:>8}{flag}"
        )

    section("METRIC 6 — OUTLIER PROMPTS")
    print(f"  Prompts where one judge disagrees by ≥ 1.0 point\n")
    if not outliers:
        print("  ✅  No outliers found — judges are consistent!")
    else:
        print(f"  Total outliers: {len(outliers)}\n")
        print(f"  {'Prompt':<14} {'Domain':<10} {'Spread':>7} "
              f"{'Outlier Judge':<16} {'Score':>6}  {'Others'}")
        print(f"  {'─'*14} {'─'*10} {'─'*7} {'─'*16} {'─'*6}  {'─'*20}")

        show = outliers if args.verbose else outliers[:10]
        for o in show:
            other_scores = {
                j: s for j, s in o["scores"].items()
                if j != o["outlier_judge"]
            }
            others_str = "  ".join(
                f"{j.split('_')[0]}={s:.2f}"
                for j, s in other_scores.items()
            )
            print(
                f"  {o['prompt_id']:<14} {o['domain']:<10} "
                f"{o['spread']:>7.2f} "
                f"{o['outlier_judge']:<16} {o['outlier_score']:>6.2f}  "
                f"{others_str}"
            )
        if not args.verbose and len(outliers) > 10:
            print(f"\n  ... and {len(outliers)-10} more. Use --verbose to see all.")

    section("METRIC 7 — OVERALL RELIABILITY SCORE")
    r = reliability
    bar_len = int(r["reliability_score"] * 40)
    bar     = "█" * bar_len + "░" * (40 - bar_len)
    print(f"\n  Score    : {r['reliability_pct']}%   {r['label']}")
    print(f"  [{bar}]")
    print(f"\n  Components:")
    c = r["components"]
    print(f"    Avg Cohen's Kappa      : {c['avg_kappa']:.4f}  (weight 40%)")
    print(f"    Avg Spearman rho       : {c['avg_spearman_rho']:.4f}  (weight 40%)")
    print(f"    Near match rate        : {c['near_match_pct']:.1f}%  (weight 20%)")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LLM Eval Tracker — Step 06: Inter-Judge Agreement")
    print("=" * 60)
    print(f"\n  Judges  : {', '.join(JUDGES)}")
    print(f"  Metrics : Kappa, Spearman, Exact Agreement, Bias, Outliers")

    if not os.path.exists(DB_PATH):
        print(f"\n❌  Database not found: {DB_PATH}")
        return

    conn = get_connection()
    print(f"\n✔  Connected to: {DB_PATH}")

    # 1. Load scores
    print("\n⏳  Loading scores...")
    result = load_scores(conn)
    if not result:
        return
    scores, prompt_ids = result
    domain_map = load_domain_map(conn, prompt_ids)

    print(f"✔  Loaded scores for {len(prompt_ids)} prompts × "
          f"{len(JUDGES)} judges × 2 response types")

    # 2. Run all metrics
    print("⏳  Computing metrics...\n")

    kappa       = compute_pairwise_kappa(scores, prompt_ids)
    spearman    = compute_spearman(scores, prompt_ids)
    exact       = compute_exact_agreement(scores, prompt_ids)
    bias        = compute_bias_analysis(scores, prompt_ids)
    domain_disag = compute_domain_disagreement(scores, prompt_ids, domain_map)
    outliers    = detect_outliers(scores, prompt_ids, domain_map)
    reliability = compute_reliability_score(kappa, spearman, exact)

    # 3. Print report
    print_report(kappa, spearman, exact, bias, domain_disag, outliers, reliability)

    # 4. Log to audit
    log_action(
        conn,
        action = "inter_judge_analysis",
        notes  = (
            f"judges={JUDGES}, "
            f"overlap={len(prompt_ids)}, "
            f"reliability={reliability['reliability_pct']}%"
        )
    )
    conn.commit()

    # 5. Export JSON
    if args.export:
        os.makedirs(EXPORT_DIR, exist_ok=True)
        report = {
            "judges"          : JUDGES,
            "overlapping_n"   : len(prompt_ids),
            "kappa"           : kappa,
            "spearman"        : spearman,
            "exact_agreement" : {k: v for k, v in exact.items()
                                 if k != "per_prompt"},
            "bias"            : bias,
            "domain_disagreement": domain_disag,
            "outlier_count"   : len(outliers),
            "outliers"        : outliers[:20],
            "reliability"     : reliability,
        }
        with open(REPORT_FILE, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\n  📄  Report saved: {REPORT_FILE}")

    conn.close()

    print("\n" + "═" * 60)
    print(f"  ✅  Inter-judge analysis complete")
    print(f"  Reliability: {reliability['reliability_pct']}% — {reliability['label']}")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()