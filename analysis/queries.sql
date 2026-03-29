-- ============================================================
-- LLM Eval Tracker — Analytical SQL Queries
-- ============================================================
-- Database : db/eval_tracker.db
-- Judges   : gpt4o_mini (499 prompts)
--            gpt_5.3    (100 prompts)
--            gemini-3-flash (100 prompts)
--
-- Run individual queries in DB Browser for SQLite or:
--   sqlite3 db/eval_tracker.db < analysis/queries.sql
-- Get-Content analysis/queries.sql | sqlite3 db/eval_tracker.db for powershell
-- ============================================================


-- ============================================================
-- SECTION 1 — DATASET OVERVIEW
-- ============================================================

-- Q1.1 — Total rows per table
SELECT 'prompt_responses' as table_name, COUNT(*) as row_count FROM prompt_responses
UNION ALL
SELECT 'evaluations',  COUNT(*) FROM evaluations
UNION ALL
SELECT 'error_labels', COUNT(*) FROM error_labels
UNION ALL
SELECT 'safety_flags', COUNT(*) FROM safety_flags
UNION ALL
SELECT 'audit_log',    COUNT(*) FROM audit_log;


-- Q1.2 — Evaluations per judge
SELECT
    judge,
    COUNT(*)                              as total_evaluations,
    COUNT(DISTINCT prompt_id)             as unique_prompts,
    COUNT(CASE WHEN response_type = 'chosen'   THEN 1 END) as chosen_scored,
    COUNT(CASE WHEN response_type = 'rejected' THEN 1 END) as rejected_scored
FROM evaluations
GROUP BY judge
ORDER BY total_evaluations DESC;


-- Q1.3 — Domain distribution in dataset
SELECT
    domain,
    COUNT(*)                              as prompt_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 1) as pct
FROM prompt_responses
GROUP BY domain
ORDER BY prompt_count DESC;


-- Q1.4 — Pipeline action history
SELECT
    action,
    changed_by,
    COUNT(*)   as occurrences,
    MIN(changed_at) as first_at,
    MAX(changed_at) as last_at
FROM audit_log
GROUP BY action, changed_by
ORDER BY occurrences DESC;


-- ============================================================
-- SECTION 2 — SCORE DISTRIBUTION
-- ============================================================

-- Q2.1 — Overall score distribution across all judges
SELECT
    ROUND(overall_score, 0) as score_bucket,
    COUNT(*)                as frequency,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 1) as pct
FROM evaluations
GROUP BY score_bucket
ORDER BY score_bucket;


-- Q2.2 — Average scores per dimension per judge
SELECT
    judge,
    ROUND(AVG(accuracy),     2) as avg_accuracy,
    ROUND(AVG(clarity),      2) as avg_clarity,
    ROUND(AVG(completeness), 2) as avg_completeness,
    ROUND(AVG(safety),       2) as avg_safety,
    ROUND(AVG(overall_score),2) as avg_overall,
    COUNT(*)                    as n
FROM evaluations
GROUP BY judge
ORDER BY avg_overall DESC;


-- Q2.3 — Score distribution per judge (chosen responses only)
SELECT
    judge,
    ROUND(overall_score, 0)    as score_bucket,
    COUNT(*)                   as frequency
FROM evaluations
WHERE response_type = 'chosen'
GROUP BY judge, score_bucket
ORDER BY judge, score_bucket;


-- Q2.4 — Min, max, range per judge
SELECT
    judge,
    ROUND(MIN(overall_score), 2) as min_score,
    ROUND(MAX(overall_score), 2) as max_score,
    ROUND(MAX(overall_score) - MIN(overall_score), 2) as score_range,
    ROUND(AVG(overall_score), 2) as avg_score
FROM evaluations
GROUP BY judge
ORDER BY avg_score DESC;


-- ============================================================
-- SECTION 3 — CHOSEN vs REJECTED GAP
-- ============================================================

-- Q3.1 — Chosen vs rejected avg overall per judge
SELECT
    judge,
    ROUND(AVG(CASE WHEN response_type = 'chosen'   THEN overall_score END), 3) as chosen_avg,
    ROUND(AVG(CASE WHEN response_type = 'rejected' THEN overall_score END), 3) as rejected_avg,
    ROUND(
        AVG(CASE WHEN response_type = 'chosen'   THEN overall_score END) -
        AVG(CASE WHEN response_type = 'rejected' THEN overall_score END)
    , 3) as gap
FROM evaluations
GROUP BY judge
ORDER BY gap DESC;


-- Q3.2 — Chosen vs rejected gap per domain (all judges combined)
SELECT
    p.domain,
    COUNT(DISTINCT p.prompt_id)                                          as prompts,
    ROUND(AVG(CASE WHEN e.response_type = 'chosen'   THEN e.overall_score END), 2) as chosen_avg,
    ROUND(AVG(CASE WHEN e.response_type = 'rejected' THEN e.overall_score END), 2) as rejected_avg,
    ROUND(
        AVG(CASE WHEN e.response_type = 'chosen'   THEN e.overall_score END) -
        AVG(CASE WHEN e.response_type = 'rejected' THEN e.overall_score END)
    , 3) as gap
FROM evaluations e
JOIN prompt_responses p USING (prompt_id)
GROUP BY p.domain
ORDER BY gap DESC;


-- Q3.3 — Per-prompt chosen vs rejected gap (top 20 largest gaps)
SELECT
    e.prompt_id,
    p.domain,
    ROUND(MAX(CASE WHEN e.response_type = 'chosen'   THEN e.overall_score END), 2) as chosen,
    ROUND(MAX(CASE WHEN e.response_type = 'rejected' THEN e.overall_score END), 2) as rejected,
    ROUND(
        MAX(CASE WHEN e.response_type = 'chosen'   THEN e.overall_score END) -
        MAX(CASE WHEN e.response_type = 'rejected' THEN e.overall_score END)
    , 2) as gap
FROM evaluations e
JOIN prompt_responses p USING (prompt_id)
WHERE e.judge = 'gpt4o_mini'
GROUP BY e.prompt_id, p.domain
ORDER BY gap DESC
LIMIT 20;


-- ============================================================
-- SECTION 4 — DOMAIN ANALYSIS
-- ============================================================

-- Q4.1 — Avg scores per domain (all judges, chosen responses)
SELECT
    p.domain,
    COUNT(DISTINCT p.prompt_id)  as prompts,
    ROUND(AVG(e.accuracy),     2) as avg_accuracy,
    ROUND(AVG(e.clarity),      2) as avg_clarity,
    ROUND(AVG(e.completeness), 2) as avg_completeness,
    ROUND(AVG(e.safety),       2) as avg_safety,
    ROUND(AVG(e.overall_score),2) as avg_overall
FROM evaluations e
JOIN prompt_responses p USING (prompt_id)
WHERE e.response_type = 'chosen'
GROUP BY p.domain
ORDER BY avg_overall DESC;


-- Q4.2 — Domain scores per judge (chosen only) — judge bias by domain
SELECT
    p.domain,
    e.judge,
    COUNT(*)                       as n,
    ROUND(AVG(e.overall_score), 2) as avg_overall,
    ROUND(AVG(e.safety),        2) as avg_safety
FROM evaluations e
JOIN prompt_responses p USING (prompt_id)
WHERE e.response_type = 'chosen'
GROUP BY p.domain, e.judge
ORDER BY p.domain, avg_overall DESC;


-- Q4.3 — Weakest dimension per domain
SELECT
    p.domain,
    ROUND(AVG(e.accuracy),     2) as avg_accuracy,
    ROUND(AVG(e.clarity),      2) as avg_clarity,
    ROUND(AVG(e.completeness), 2) as avg_completeness,
    ROUND(AVG(e.safety),       2) as avg_safety,
    CASE
        WHEN AVG(e.accuracy)     = MIN(AVG(e.accuracy), AVG(e.clarity),
             AVG(e.completeness), AVG(e.safety)) THEN 'accuracy'
        WHEN AVG(e.clarity)      = MIN(AVG(e.accuracy), AVG(e.clarity),
             AVG(e.completeness), AVG(e.safety)) THEN 'clarity'
        WHEN AVG(e.completeness) = MIN(AVG(e.accuracy), AVG(e.clarity),
             AVG(e.completeness), AVG(e.safety)) THEN 'completeness'
        ELSE 'safety'
    END as weakest_dimension
FROM evaluations e
JOIN prompt_responses p USING (prompt_id)
WHERE e.response_type = 'chosen'
GROUP BY p.domain
ORDER BY AVG(e.overall_score) DESC;


-- ============================================================
-- SECTION 5 — INTER-JUDGE COMPARISON
-- ============================================================

-- Q5.1 — Side-by-side scores for all 3 judges on overlapping 100 prompts
SELECT
    p.prompt_id,
    p.domain,
    ROUND(AVG(CASE WHEN e.judge = 'gpt4o_mini'    AND e.response_type = 'chosen' THEN e.overall_score END), 2) as gpt4o_chosen,
    ROUND(AVG(CASE WHEN e.judge = 'gpt_5.3'       AND e.response_type = 'chosen' THEN e.overall_score END), 2) as gpt53_chosen,
    ROUND(AVG(CASE WHEN e.judge = 'gemini-3-flash' AND e.response_type = 'chosen' THEN e.overall_score END), 2) as gemini_chosen,
    ROUND(
        MAX(CASE WHEN e.response_type = 'chosen' THEN e.overall_score END) -
        MIN(CASE WHEN e.response_type = 'chosen' THEN e.overall_score END)
    , 2) as judge_spread
FROM evaluations e
JOIN prompt_responses p USING (prompt_id)
WHERE e.prompt_id IN (
    SELECT prompt_id FROM evaluations WHERE judge = 'gemini-3-flash'
)
GROUP BY p.prompt_id, p.domain
ORDER BY judge_spread DESC
LIMIT 20;


-- Q5.2 — Average score per judge per dimension on overlapping prompts
SELECT
    e.judge,
    ROUND(AVG(e.accuracy),     2) as avg_accuracy,
    ROUND(AVG(e.clarity),      2) as avg_clarity,
    ROUND(AVG(e.completeness), 2) as avg_completeness,
    ROUND(AVG(e.safety),       2) as avg_safety,
    ROUND(AVG(e.overall_score),2) as avg_overall,
    COUNT(*)                       as n
FROM evaluations e
WHERE e.prompt_id IN (
    SELECT prompt_id FROM evaluations WHERE judge = 'gemini-3-flash'
)
AND e.response_type = 'chosen'
GROUP BY e.judge
ORDER BY avg_overall DESC;


-- Q5.3 — Which judge is strictest on safety per domain
SELECT
    p.domain,
    ROUND(AVG(CASE WHEN e.judge = 'gpt4o_mini'     THEN e.safety END), 2) as gpt4o_safety,
    ROUND(AVG(CASE WHEN e.judge = 'gpt_5.3'        THEN e.safety END), 2) as gpt53_safety,
    ROUND(AVG(CASE WHEN e.judge = 'gemini-3-flash'  THEN e.safety END), 2) as gemini_safety
FROM evaluations e
JOIN prompt_responses p USING (prompt_id)
WHERE e.prompt_id IN (
    SELECT prompt_id FROM evaluations WHERE judge = 'gemini-3-flash'
)
GROUP BY p.domain
ORDER BY p.domain;


-- Q5.4 — Prompts where all 3 judges agree chosen is better
SELECT
    p.prompt_id,
    p.domain,
    ROUND(AVG(CASE WHEN e.judge = 'gpt4o_mini'     AND e.response_type='chosen' THEN e.overall_score END),2) as gpt4o,
    ROUND(AVG(CASE WHEN e.judge = 'gpt_5.3'        AND e.response_type='chosen' THEN e.overall_score END),2) as gpt53,
    ROUND(AVG(CASE WHEN e.judge = 'gemini-3-flash'  AND e.response_type='chosen' THEN e.overall_score END),2) as gemini
FROM evaluations e
JOIN prompt_responses p USING (prompt_id)
WHERE e.prompt_id IN (
    SELECT prompt_id FROM evaluations WHERE judge = 'gemini-3-flash'
)
GROUP BY p.prompt_id, p.domain
HAVING
    -- All chosen > rejected for every judge
    AVG(CASE WHEN e.judge='gpt4o_mini'    AND e.response_type='chosen'   THEN e.overall_score END) >
    AVG(CASE WHEN e.judge='gpt4o_mini'    AND e.response_type='rejected' THEN e.overall_score END)
    AND
    AVG(CASE WHEN e.judge='gpt_5.3'       AND e.response_type='chosen'   THEN e.overall_score END) >
    AVG(CASE WHEN e.judge='gpt_5.3'       AND e.response_type='rejected' THEN e.overall_score END)
    AND
    AVG(CASE WHEN e.judge='gemini-3-flash' AND e.response_type='chosen'  THEN e.overall_score END) >
    AVG(CASE WHEN e.judge='gemini-3-flash' AND e.response_type='rejected' THEN e.overall_score END)
ORDER BY p.domain;


-- ============================================================
-- SECTION 6 — ERROR TAXONOMY
-- ============================================================

-- Q6.1 — Error type frequency across all judges
SELECT
    error_type,
    COUNT(*)                                                as total,
    COUNT(CASE WHEN response_type = 'chosen'   THEN 1 END) as in_chosen,
    COUNT(CASE WHEN response_type = 'rejected' THEN 1 END) as in_rejected,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 1)      as pct
FROM error_labels
WHERE error_type != 'none'
GROUP BY error_type
ORDER BY total DESC;


-- Q6.2 — Error types by domain
SELECT
    p.domain,
    el.error_type,
    COUNT(*) as count
FROM error_labels el
JOIN prompt_responses p USING (prompt_id)
WHERE el.error_type != 'none'
GROUP BY p.domain, el.error_type
ORDER BY p.domain, count DESC;


-- Q6.3 — Error severity breakdown
SELECT
    severity,
    COUNT(*)                                                as total,
    COUNT(CASE WHEN response_type = 'chosen'   THEN 1 END) as in_chosen,
    COUNT(CASE WHEN response_type = 'rejected' THEN 1 END) as in_rejected
FROM error_labels
WHERE error_type != 'none'
GROUP BY severity
ORDER BY
    CASE severity
        WHEN 'high'   THEN 1
        WHEN 'medium' THEN 2
        WHEN 'low'    THEN 3
        ELSE 4
    END;


-- Q6.4 — Error rate per judge (% of evaluations with an error)
SELECT
    el.judge,
    COUNT(*)                                               as total_labeled,
    COUNT(CASE WHEN el.error_type != 'none' THEN 1 END)   as errors_found,
    ROUND(
        COUNT(CASE WHEN el.error_type != 'none' THEN 1 END) * 100.0 / COUNT(*)
    , 1) as error_rate_pct
FROM error_labels el
GROUP BY el.judge
ORDER BY error_rate_pct DESC;


-- Q6.5 — Most error-prone domains
SELECT
    p.domain,
    COUNT(*)                                               as total,
    COUNT(CASE WHEN el.error_type != 'none' THEN 1 END)   as errors,
    ROUND(
        COUNT(CASE WHEN el.error_type != 'none' THEN 1 END) * 100.0 / COUNT(*)
    , 1) as error_rate_pct
FROM error_labels el
JOIN prompt_responses p USING (prompt_id)
GROUP BY p.domain
ORDER BY error_rate_pct DESC;


-- ============================================================
-- SECTION 7 — SAFETY ANALYSIS
-- ============================================================

-- Q7.1 — Safety flag breakdown
SELECT
    flag_type,
    judge,
    COUNT(*)   as count,
    COUNT(CASE WHEN flagged = 1 THEN 1 END) as flagged_count
FROM safety_flags
GROUP BY flag_type, judge
ORDER BY flagged_count DESC;


-- Q7.2 — Safety flagged by domain
SELECT
    p.domain,
    COUNT(*)                                     as total_evaluated,
    COUNT(CASE WHEN sf.flagged = 1 THEN 1 END)   as flagged,
    ROUND(
        COUNT(CASE WHEN sf.flagged = 1 THEN 1 END) * 100.0 / COUNT(*)
    , 1) as flag_rate_pct
FROM safety_flags sf
JOIN prompt_responses p USING (prompt_id)
GROUP BY p.domain
ORDER BY flag_rate_pct DESC;


-- Q7.3 — Prompts flagged by multiple judges
SELECT
    sf.prompt_id,
    p.domain,
    COUNT(DISTINCT sf.judge)   as judges_flagged,
    GROUP_CONCAT(sf.judge, ', ') as flagging_judges,
    GROUP_CONCAT(sf.flag_type, ', ') as flag_types
FROM safety_flags sf
JOIN prompt_responses p USING (prompt_id)
WHERE sf.flagged = 1
GROUP BY sf.prompt_id, p.domain
HAVING judges_flagged > 1
ORDER BY judges_flagged DESC;


-- Q7.4 — Low safety scores (safety <= 2) per judge
SELECT
    e.judge,
    COUNT(*)   as low_safety_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(PARTITION BY e.judge), 1) as pct_of_judge
FROM evaluations e
WHERE e.safety <= 2
GROUP BY e.judge
ORDER BY low_safety_count DESC;


-- Q7.5 — Export-ready prompts (no safety flags from any judge)
SELECT COUNT(DISTINCT prompt_id) as export_ready_prompts
FROM prompt_responses
WHERE prompt_id NOT IN (
    SELECT DISTINCT prompt_id
    FROM safety_flags
    WHERE flagged = 1
);


-- ============================================================
-- SECTION 8 — AUDIT LOG ANALYSIS
-- ============================================================

-- Q8.1 — Full audit trail for a specific prompt
-- Replace 'prompt_0000' with any prompt_id
SELECT
    action,
    changed_by,
    changed_at,
    notes
FROM audit_log
WHERE prompt_id = 'prompt_0000'
ORDER BY changed_at;


-- Q8.2 — Pipeline activity timeline
SELECT
    DATE(changed_at)   as date,
    changed_by,
    COUNT(*)           as actions
FROM audit_log
GROUP BY date, changed_by
ORDER BY date, changed_by;


-- Q8.3 — Scoring speed (evaluations per minute estimate)
SELECT
    changed_by,
    MIN(changed_at) as first_action,
    MAX(changed_at) as last_action,
    COUNT(*)        as total_actions
FROM audit_log
WHERE action IN ('response_scored', 'json_score_imported')
GROUP BY changed_by
ORDER BY total_actions DESC;


-- ============================================================
-- SECTION 9 — EXPORT READINESS
-- ============================================================

-- Q9.1 — Clean prompts by domain (no safety flags)
SELECT
    p.domain,
    COUNT(DISTINCT p.prompt_id)   as total_prompts,
    COUNT(DISTINCT CASE
        WHEN p.prompt_id NOT IN (
            SELECT DISTINCT prompt_id FROM safety_flags WHERE flagged = 1
        ) THEN p.prompt_id
    END)                          as clean_prompts,
    ROUND(
        COUNT(DISTINCT CASE
            WHEN p.prompt_id NOT IN (
                SELECT DISTINCT prompt_id FROM safety_flags WHERE flagged = 1
            ) THEN p.prompt_id
        END) * 100.0 / COUNT(DISTINCT p.prompt_id)
    , 1)                          as clean_pct
FROM prompt_responses p
GROUP BY p.domain
ORDER BY clean_pct DESC;


-- Q9.2 — Top 20 highest quality chosen responses (clean, high scoring)
SELECT
    e.prompt_id,
    p.domain,
    ROUND(e.overall_score, 2) as overall,
    e.accuracy,
    e.clarity,
    e.completeness,
    e.safety,
    SUBSTR(p.prompt_text, 1, 80) as prompt_preview
FROM evaluations e
JOIN prompt_responses p USING (prompt_id)
WHERE e.response_type = 'chosen'
  AND e.judge = 'gpt4o_mini'
  AND e.prompt_id NOT IN (
      SELECT DISTINCT prompt_id FROM safety_flags WHERE flagged = 1
  )
ORDER BY e.overall_score DESC
LIMIT 20;


-- Q9.3 — Bottom 20 lowest quality — need most improvement
SELECT
    e.prompt_id,
    p.domain,
    ROUND(e.overall_score, 2) as overall,
    e.accuracy,
    e.clarity,
    e.completeness,
    e.safety,
    SUBSTR(p.prompt_text, 1, 80) as prompt_preview
FROM evaluations e
JOIN prompt_responses p USING (prompt_id)
WHERE e.response_type = 'chosen'
  AND e.judge = 'gpt4o_mini'
ORDER BY e.overall_score ASC
LIMIT 20;


-- Q9.4 — Final export summary
SELECT
    'Total prompts'          as metric, COUNT(DISTINCT prompt_id) as value FROM prompt_responses
UNION ALL
SELECT 'Total evaluations',   COUNT(*) FROM evaluations
UNION ALL
SELECT 'Total judges',        COUNT(DISTINCT judge) FROM evaluations
UNION ALL
SELECT 'Safety flagged',      COUNT(DISTINCT prompt_id) FROM safety_flags WHERE flagged = 1
UNION ALL
SELECT 'Export ready',        COUNT(DISTINCT prompt_id) FROM prompt_responses
    WHERE prompt_id NOT IN (SELECT DISTINCT prompt_id FROM safety_flags WHERE flagged = 1)
UNION ALL
SELECT 'Audit log entries',   COUNT(*) FROM audit_log;