import argparse
import sys
from typing import Any, Dict, Optional

try:
    from .hybrid_engine import (
        simplify_hybrid,
        format_evaluation_table,
        DEFAULT_MODEL,
    )
    from .preprocessing import clean_text, preprocess
    from .readability import calculate_readability
    from .simplifier import simplify_text
    from .evaluation import compare_readability, summarize_improvement
except ImportError:
    from hybrid_engine import (
        simplify_hybrid,
        format_evaluation_table,
        DEFAULT_MODEL,
    )
    from preprocessing import clean_text, preprocess
    from readability import calculate_readability
    from simplifier import simplify_text
    from evaluation import compare_readability, summarize_improvement


def process_text(
    text: str,
    mode: str = "hybrid",
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Processes and simplifies input text according to the selected mode.
    - 'hybrid': attempts LLM (Gemini, Groq, OpenAI), verifies meaning, falls back to offline rules if needed.
    - 'rules': uses the offline rule-based simplification engine.
    - 'llm': strictly uses the selected LLM provider.
    """
    return simplify_hybrid(
        text=text,
        mode=mode,
        provider=provider,
        api_key=api_key,
        model=model,
        client=client,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Formula-Calibrated Readability Simplification Tool"
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "rules", "llm"],
        default="hybrid",
        help="Simplification mode (default: hybrid)",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "groq", "openai", "anthropic"],
        default="auto",
        help="LLM provider (default: auto)",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Text to simplify (if omitted, prompts interactively)",
    )
    args = parser.parse_args()

    text = args.text
    mode = args.mode
    provider = None if args.provider == "auto" else args.provider

    if text is None:
        print("=" * 60)
        print("       FORMULA-CALIBRATED TEXT SIMPLIFIER (PHASE 2)       ")
        print("=" * 60)
        text = input("Enter text to simplify: ").strip()

        if not text:
            print("No text entered. Exiting.")
            return

        user_mode = input("Select mode [hybrid/rules/llm] (default: hybrid): ").strip().lower()
        if user_mode in {"rules", "llm", "hybrid"}:
            mode = user_mode

    try:
        result = process_text(text, mode=mode, provider=provider)
    except Exception as exc:
        try:
            from .llm_simplifier import detect_provider
        except ImportError:
            from llm_simplifier import detect_provider
        active_provider = (provider or detect_provider()).capitalize()
        print(f"\n[Error] {exc}")
        if mode == "llm":
            print(f"\nTip: In 'llm' mode, a valid {active_provider} API connection is required.")
            print("To run with automatic offline fallback to Phase 1 rules, select 'hybrid' mode.")
            print("To run 100% offline without any API dependency, select 'rules' mode.")
        return

    print("\nORIGINAL TEXT")
    print(text)

    print("\nSIMPLIFIED TEXT")
    print(result["simplified_text"])

    print("\n" + result["formatted_table"])

    print("IMPROVEMENT SUMMARY")
    print(
        "Readability improved:",
        "YES" if result["summary"]["readability_improved"] else "NO",
    )
    print(f"Flesch improvement: {result['summary']['flesch_improvement']:+.2f}")
    print(f"Grade-level reduction: {result['summary']['grade_level_reduction']:.2f} grades")

    if result["summary"]["smog_applicable"]:
        print(f"SMOG reduction: {result['summary']['smog_reduction']:.2f}")
    else:
        print("SMOG reduction: N/A (text has fewer than 30 sentences)")

    print(f"Difficult words reduced: {result['summary']['difficult_words_reduced']}")


if __name__ == "__main__":
    main()
