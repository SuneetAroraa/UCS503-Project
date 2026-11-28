import logging
from typing import Any, Dict, List, Optional

try:
    from .preprocessing import clean_text, preprocess
    from .readability import calculate_readability
    from .simplifier import simplify_text
    from .evaluation import compare_readability, summarize_improvement
    from .meaning_check import check_meaning_preservation
    from .llm_simplifier import (
        simplify_with_gemini,
        simplify_with_llm,
        DEFAULT_MODEL,
        GeminiAPIError,
        GeminiNotAvailableError,
        LLMAPIError,
    )
except ImportError:
    from preprocessing import clean_text, preprocess
    from readability import calculate_readability
    from simplifier import simplify_text
    from evaluation import compare_readability, summarize_improvement
    from meaning_check import check_meaning_preservation
    from llm_simplifier import (
        simplify_with_gemini,
        simplify_with_llm,
        DEFAULT_MODEL,
        GeminiAPIError,
        GeminiNotAvailableError,
        LLMAPIError,
    )

logger = logging.getLogger(__name__)


def build_evaluation_table(
    original_readability: Dict[str, Any],
    rule_readability: Optional[Dict[str, Any]] = None,
    llm_readability: Optional[Dict[str, Any]] = None,
    final_readability: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Builds a structured evaluation table comparing readability metrics
    across Original, Rule-Based, LLM, and Final selected output.
    """
    metrics = [
        ("flesch_reading_ease", "Flesch Reading Ease", "{:.2f}"),
        ("flesch_kincaid_grade", "Flesch-Kincaid Grade", "{:.2f}"),
        ("average_sentence_length", "Avg Sentence Length", "{:.2f}"),
        ("difficult_word_count", "Difficult Word Count", "{:d}"),
        ("smog_index", "SMOG Index", "{:.2f}"),
        ("word_count", "Total Words", "{:d}"),
        ("sentence_count", "Total Sentences", "{:d}"),
    ]

    table_rows = []

    def get_val(readability_dict, key):
        if not readability_dict:
            return None
        if key == "difficult_word_count":
            return len(readability_dict.get("difficult_words", []))
        return readability_dict.get(key)

    for key, label, fmt in metrics:
        orig_val = get_val(original_readability, key)
        rule_val = get_val(rule_readability, key)
        llm_val = get_val(llm_readability, key)
        final_val = get_val(final_readability, key)

        table_rows.append({
            "key": key,
            "metric": label,
            "format": fmt,
            "original": orig_val,
            "rules": rule_val,
            "llm": llm_val,
            "final": final_val,
        })

    return table_rows


def format_evaluation_table(
    table_data_or_result: Any,
    selected_engine: str = "hybrid",
    fallback_used: bool = False,
    fallback_reason: Optional[str] = None,
    provider: Optional[str] = None,
) -> str:
    """
    Formats the evaluation table into a clean ASCII report for terminal display.
    """
    if isinstance(table_data_or_result, dict):
        table_rows = table_data_or_result.get("evaluation_table", [])
        selected_engine = table_data_or_result.get("selected_engine", selected_engine)
        fallback_used = table_data_or_result.get("fallback_used", fallback_used)
        fallback_reason = table_data_or_result.get("fallback_reason", fallback_reason)
        provider = table_data_or_result.get("provider", provider)
    else:
        table_rows = table_data_or_result

    prov_label = f"LLM ({provider})" if provider else "LLM"
    header = (
        f"{'Metric':<25} {'Original':<12} {'Rule-Based':<14} {prov_label:<14} {'Final Output':<14}"
    )
    divider = "-" * len(header)
    lines = [
        "=" * len(header),
        f"{'READABILITY METRICS COMPARISON REPORT':^{len(header)}}",
        "=" * len(header),
        header,
        divider,
    ]

    def fmt_cell(val, fmt):
        if val is None:
            return "N/A"
        try:
            return fmt.format(val)
        except Exception:
            return str(val)

    for row in table_rows:
        fmt = row.get("format", "{}")
        orig_s = fmt_cell(row.get("original"), fmt)
        rule_s = fmt_cell(row.get("rules"), fmt)
        llm_s = fmt_cell(row.get("llm"), fmt)
        fin_s = fmt_cell(row.get("final"), fmt)

        lines.append(
            f"{row['metric']:<25} {orig_s:<12} {rule_s:<14} {llm_s:<14} {fin_s:<14}"
        )

    lines.append(divider)
    engine_desc = f"LLM ({provider})" if selected_engine == "llm" else "Offline Rule Engine (Phase 1)"
    lines.append(f"Engine Selected: {engine_desc}")
    if fallback_used:
        lines.append(f"Fallback Active: YES (Reason: {fallback_reason})")
    else:
        lines.append("Fallback Active: NO")
    lines.append("=" * len(header))

    return "\n".join(lines)


def simplify_hybrid(
    text: str,
    mode: str = "llm",
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    client: Optional[Any] = None,
    temperature: float = 0.2,
    level: str = "balanced",
    speed: str = "standard",
    verify_meaning: Optional[bool] = None,
    skip_preprocess: bool = False,
    use_cache: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Main simplification pipeline supporting 'llm' (default), 'hybrid', and 'rules' modes.

    In 'hybrid' mode:
    1. Offline rule simplifier always generates a verified baseline.
    2. Selected LLM (Gemini, Groq, OpenAI, or Anthropic) is attempted with formula-calibrated prompt.
    3. LLM output undergoes meaning preservation verification (unless verify_meaning=False / level='ultra_easy').
    4. If LLM succeeds and passes verification -> uses LLM output.
    5. If API error, missing key, or verification failure -> seamlessly falls back to rules.
    """
    if mode is None:
        mode = "llm"
    else:
        mode = str(mode).strip().lower()
        if not mode:
            mode = "llm"
        elif mode == "ai":
            mode = "llm"

    resolved_level = str(level or "balanced").strip().lower()
    if resolved_level in {"ultra_easy", "super_easy", "easy"}:
        resolved_level = "ultra_easy"
    else:
        resolved_level = "balanced"

    resolved_speed = str(speed or "standard").strip().lower()
    if resolved_speed in {"fast", "instant", "turbo"}:
        resolved_speed = "fast"
    else:
        resolved_speed = "standard"

    should_verify_meaning = (
        (resolved_level != "ultra_easy")
        if verify_meaning is None
        else bool(verify_meaning)
    )

    if model is not None:
        stripped_model = str(model).strip()
        model = stripped_model if (stripped_model and stripped_model.lower() != "default") else None

    cleaned = clean_text(text)
    processed = [] if skip_preprocess else preprocess(cleaned)
    original_readability = calculate_readability(cleaned)

    valid_modes = {"rules", "llm", "hybrid"}
    if mode not in valid_modes:
        raise ValueError(f"Invalid mode '{mode}'. Choose from: {valid_modes}")

    rule_simplified_text = ""
    rule_readability = None
    llm_simplified_text = None
    llm_readability = None
    meaning_check = None
    fallback_used = False
    fallback_reason = None
    selected_engine = "rules"
    final_simplified_text = ""

    # Always generate rule baseline if mode is 'rules' or 'hybrid'
    if mode in {"rules", "hybrid"}:
        rule_simplified_text = simplify_text(cleaned)
        rule_readability = calculate_readability(rule_simplified_text)

    if mode == "rules":
        selected_engine = "rules"
        final_simplified_text = rule_simplified_text
        final_readability = rule_readability

    elif mode == "llm":
        selected_engine = "llm"
        llm_simplified_text = simplify_with_llm(
            cleaned,
            provider=provider,
            model=model,
            client=client,
            api_key=api_key,
            temperature=temperature,
            level=resolved_level,
            speed=resolved_speed,
            use_cache=use_cache,
        )
        llm_readability = calculate_readability(llm_simplified_text)
        if should_verify_meaning:
            meaning_check = check_meaning_preservation(cleaned, llm_simplified_text)
        final_simplified_text = llm_simplified_text
        final_readability = llm_readability

    elif mode == "hybrid":
        # Attempt LLM simplification
        try:
            candidate_text = simplify_with_llm(
                cleaned,
                provider=provider,
                model=model,
                client=client,
                api_key=api_key,
                temperature=temperature,
                level=resolved_level,
                speed=resolved_speed,
                use_cache=use_cache,
            )
            candidate_readability = calculate_readability(candidate_text)
            llm_simplified_text = candidate_text
            llm_readability = candidate_readability

            if should_verify_meaning:
                check_result = check_meaning_preservation(cleaned, candidate_text)
                meaning_check = check_result
                passed = check_result["passed"]
            else:
                passed = True

            if passed:
                selected_engine = "llm"
                final_simplified_text = candidate_text
                final_readability = candidate_readability
            else:
                selected_engine = "rules"
                fallback_used = True
                fallback_reason = (
                    f"Meaning check failed: {'; '.join(check_result['issues'])}"
                )
                final_simplified_text = rule_simplified_text
                final_readability = rule_readability

        except Exception as err:
            selected_engine = "rules"
            fallback_used = True
            fallback_reason = f"LLM API unavailable or error: {str(err)}"
            final_simplified_text = rule_simplified_text
            final_readability = rule_readability

    # Compare readability between original and final simplified text
    comparison = compare_readability(original_readability, final_readability)
    summary = summarize_improvement(comparison)

    # Build evaluation table
    evaluation_table = build_evaluation_table(
        original_readability=original_readability,
        rule_readability=rule_readability,
        llm_readability=llm_readability,
        final_readability=final_readability,
    )

    try:
        from .llm_simplifier import detect_provider
    except ImportError:
        from llm_simplifier import detect_provider
    if client is not None and not provider:
        resolved_provider = "Gemini"
    else:
        resolved_provider = (provider or detect_provider()).capitalize()

    formatted_table = format_evaluation_table(
        table_data_or_result=evaluation_table,
        selected_engine=selected_engine,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        provider=resolved_provider,
    )

    return {
        "mode": mode,
        "provider": resolved_provider,
        "selected_engine": selected_engine,
        "original_text": text,
        "processed": processed,
        "simplified_text": final_simplified_text,
        "original_readability": original_readability,
        "simplified_readability": final_readability,
        "rule_simplified_text": rule_simplified_text,
        "rule_readability": rule_readability,
        "llm_simplified_text": llm_simplified_text,
        "llm_readability": llm_readability,
        "meaning_check": meaning_check,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "comparison": comparison,
        "summary": summary,
        "evaluation_table": evaluation_table,
        "formatted_table": formatted_table,
    }


# Convenient alias
process_hybrid = simplify_hybrid
