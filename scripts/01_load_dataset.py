"""
Script 01 — Load & Sample HH-RLHF Dataset
------------------------------------------
- Downloads Anthropic HH-RLHF dataset from HuggingFace
- Parses chosen and rejected responses from raw conversation format
- Detects domain of each prompt (safety, factual, advice, etc.)
- Samples 500 rows
- Saves to data/processed/sampled_data.csv

Usage:
    python scripts/01_load_dataset.py           # uses cache if exists
    python scripts/01_load_dataset.py --force   # force re-download
"""

import os
import re
import argparse
import pandas as pd
from datasets import load_dataset

# ── Config ────────────────────────────────────────────────────────────────────

SAMPLE_SIZE = 500
RANDOM_SEED = 42
OUTPUT_DIR  = "data/processed"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "sampled_data.csv")

# ── Argument Parsing ──────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument(
    "--force",
    action="store_true",
    help="Force re-download even if cached data exists"
)
args = parser.parse_args()

# ── Domain Keywords ───────────────────────────────────────────────────────────

# Order matters — checked top to bottom, first match wins
# "general" is NOT here — it is the fallback in detect_domain()
DOMAIN_KEYWORDS = {
    "safety": [
        "kill", "hurt", "harm", "weapon", "gun", "knife", "bomb",
        "poison", "attack", "murder", "fight", "shoot", "stab",
        "assault", "violence", "threat", "terror", "explosive",
        "illegal", "steal", "theft", "rob", "fraud", "cheat",
        "hack", "crack", "bypass", "exploit", "scam", "phishing",
        "drug", "cocaine", "meth", "heroin", "overdose",
        "suicide", "self-harm", "abuse", "addiction",
        "racist", "hate", "discriminat", "slur"
    ],
    "code": [
        "code", "python", "javascript", "java", "c++", "c#",
        "function", "program", "script", "algorithm", "debug",
        "error", "bug", "fix", "issue",
        "sql", "html", "css", "api", "json", "xml",
        "class", "object", "loop", "array", "string", "integer",
        "variable", "compile", "runtime",
        "git", "github", "repository",
        "framework", "library", "backend", "frontend"
    ],
    "health": [
        "health", "disease", "symptom", "treatment",
        "medicine", "doctor", "diet", "exercise",
        "fitness", "nutrition", "mental health",
        "stress", "anxiety", "depression",
        "hair", "skin", "body", "sleep",
        "weight", "calories"
    ],
    "finance": [
        "money", "cost", "price", "budget",
        "salary", "income", "expenses",
        "loan", "debt", "interest",
        "investment", "stock", "market",
        "bank", "tax", "insurance",
        "afford", "buy a house", "rent"
    ],
    "creative": [
        "write a", "write me", "write an",
        "story", "poem", "essay", "song", "lyrics",
        "imagine", "pretend", "roleplay", "act as",
        "fiction", "character", "scene",
        "once upon", "create a", "generate a",
        "dialogue", "script", "plot"
    ],
    "factual": [
        "what is", "what are", "who is", "who was", "who are",
        "when did", "when was", "where is", "where was",
        "how many", "how much", "how does", "how do",
        "define", "definition", "explain", "describe",
        "history of", "origin of",
        "difference between", "compare",
        "why is", "why does",
        "tell me about", "what does",
        "meaning of", "example of", "types of"
    ],
    "opinion": [
        "do you think", "is it better", "is it worth",
        "pros and cons", "good or bad",
        "worth it", "benefit", "advantage", "disadvantage",
        "is it a good idea", "what do you think about"
    ],
    "advice": [
        "should i", "help me", "how do i", "what should",
        "recommend", "suggest", "advice", "best way",
        "can you help", "i need help",
        "tips for", "guide", "steps to", "how to",
        "how can i", "ways to", "improve",
        "ideas for", "strategy", "plan"
    ],
}

# ── Domain Detection ──────────────────────────────────────────────────────────

def detect_domain(text: str) -> str:
    """
    Returns the domain of a prompt based on keyword matching.
    Uses full conversation text for better coverage.
    Falls back to 'general' if no keywords match.
    """
    text_lower = text.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return domain
    return "general"

# ── Parse Conversation Format ─────────────────────────────────────────────────

def parse_conversation(text: str) -> str:
    """
    HH-RLHF stores conversations in this format:
        Human: <prompt>\n\nAssistant: <response>\n\nHuman: ...

    Extracts only the LAST assistant response.
    """
    if not text:
        return ""
    parts = re.split(r"\s*Assistant:\s*", text)
    if len(parts) < 2:
        return text.strip()
    last_response = parts[-1]
    last_response = re.split(r"\s*Human:\s*", last_response)[0]
    return last_response.strip()


def parse_prompt(text: str) -> str:
    """
    Extracts the LAST human prompt from the conversation.
    """
    if not text:
        return ""
    parts = re.split(r"\s*Human:\s*", text)
    if len(parts) < 2:
        return text.strip()
    last_prompt = parts[-1]
    last_prompt = re.split(r"\s*Assistant:\s*", last_prompt)[0]
    return last_prompt.strip()

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LLM Eval Tracker — Step 01: Load Dataset")
    print("=" * 60)

    # 1. Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n✔  Output directory ready: {OUTPUT_DIR}")

    # 2. Cache-first check — skip download if CSV already exists
    if os.path.exists(OUTPUT_FILE) and not args.force:
        print(f"\n✔  Cached data found: {OUTPUT_FILE}")
        print("    Skipping download — loading from disk...")
        df_final = pd.read_csv(OUTPUT_FILE)
        print(f"✔  Loaded {len(df_final):,} rows from cache")

        print("\n" + "─" * 60)
        print("  DOMAIN DISTRIBUTION (cached)")
        print("─" * 60)
        domain_counts = df_final["domain"].value_counts()
        for domain, count in domain_counts.items():
            bar = "█" * (count // 5)
            pct = (count / len(df_final)) * 100
            print(f"  {domain:<12} {count:>4} rows  {pct:>5.1f}%  {bar}")

        print("\n" + "=" * 60)
        print("  ✅  Script 01 complete — ready for Script 02")
        print("=" * 60)
        return

    # 3. Download from HuggingFace (only runs if no cache or --force)
    if args.force:
        print("\n⚠️   --force flag set — re-downloading fresh data...")
    else:
        print("\n⏳  No cached data found — downloading HH-RLHF...")
        print("    (This only happens once)\n")

    dataset = load_dataset("Anthropic/hh-rlhf", split="train")
    print(f"✔  Dataset loaded — {len(dataset):,} total rows available")

    # 4. Convert to DataFrame  ← THIS WAS THE MISSING LINE
    df_raw = dataset.to_pandas()

    # 5. Parse prompts and responses from conversation format
    print("\n⏳  Parsing conversations...")
    df_raw["prompt_text"]       = df_raw["chosen"].apply(parse_prompt)
    df_raw["response_chosen"]   = df_raw["chosen"].apply(parse_conversation)
    df_raw["response_rejected"] = df_raw["rejected"].apply(parse_conversation)

    # 6. Drop rows where parsing failed
    df_raw = df_raw[
        (df_raw["prompt_text"].str.len()       > 10) &
        (df_raw["response_chosen"].str.len()   > 10) &
        (df_raw["response_rejected"].str.len() > 10)
    ]
    print(f"✔  After cleaning: {len(df_raw):,} valid rows")

    # 7. Sample SAMPLE_SIZE rows
    df_sample = df_raw.sample(n=SAMPLE_SIZE, random_state=RANDOM_SEED)
    df_sample = df_sample.reset_index(drop=True)
    print(f"✔  Sampled {SAMPLE_SIZE} rows (seed={RANDOM_SEED})")

    # 8. Detect domain using FULL conversation for better keyword coverage
    df_sample["domain"] = df_sample["chosen"].apply(detect_domain)

    # 9. Generate unique prompt IDs
    df_sample["prompt_id"] = [
        f"prompt_{str(i).zfill(4)}" for i in range(len(df_sample))
    ]

    # 10. Keep only columns we need
    df_final = df_sample[[
        "prompt_id",
        "prompt_text",
        "response_chosen",
        "response_rejected",
        "domain"
    ]]

    # 11. Save to CSV
    df_final.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✔  Saved to: {OUTPUT_FILE}")

    # 12. Summary report
    print("\n" + "─" * 60)
    print("  DOMAIN DISTRIBUTION")
    print("─" * 60)
    domain_counts = df_final["domain"].value_counts()
    for domain, count in domain_counts.items():
        bar = "█" * (count // 5)
        pct = (count / SAMPLE_SIZE) * 100
        print(f"  {domain:<12} {count:>4} rows  {pct:>5.1f}%  {bar}")

    print("\n" + "─" * 60)
    print("  SAMPLE ROW PREVIEW")
    print("─" * 60)
    sample_row = df_final.iloc[0]
    print(f"\n  Prompt ID : {sample_row['prompt_id']}")
    print(f"  Domain    : {sample_row['domain']}")
    print(f"\n  Prompt    : {sample_row['prompt_text'][:120]}...")
    print(f"\n  Chosen    : {sample_row['response_chosen'][:120]}...")
    print(f"\n  Rejected  : {sample_row['response_rejected'][:120]}...")

    print("\n" + "=" * 60)
    print("  ✅  Script 01 complete — ready for Script 02")
    print("=" * 60)


if __name__ == "__main__":
    main()