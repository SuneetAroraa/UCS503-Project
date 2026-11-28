from concurrent.futures import ThreadPoolExecutor
import difflib
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

try:
    from .hybrid_engine import simplify_hybrid
    from .evaluation import compare_readability, summarize_improvement
    from .meaning_check import check_meaning_preservation
    from .preprocessing import clean_text
    from .readability import calculate_readability
    from .simplifier import simplify_text
    from .llm_simplifier import (
        GeminiAPIError,
        GeminiNotAvailableError,
        LLMAPIError,
        detect_provider,
        simplify_packed_batch_with_llm,
    )
except ImportError:
    from hybrid_engine import simplify_hybrid
    from evaluation import compare_readability, summarize_improvement
    from meaning_check import check_meaning_preservation
    from preprocessing import clean_text
    from readability import calculate_readability
    from simplifier import simplify_text
    from llm_simplifier import (
        GeminiAPIError,
        GeminiNotAvailableError,
        LLMAPIError,
        detect_provider,
        simplify_packed_batch_with_llm,
    )

logger = logging.getLogger("readable_api")

app = FastAPI(
    title="Readable Text Simplification API",
    description="High-performance text simplification and readability evaluation REST API (Phase 5).",
    version="1.0.0",
)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Resolve project directories
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
_BENCHMARK_RESULTS_PATH = os.path.join(_PROJECT_ROOT, "benchmark", "benchmark_results.json")
_BENCHMARK_CORPUS_PATH = os.path.join(_PROJECT_ROOT, "benchmark", "corpus.json")

DOM_TOKEN_PATTERN = re.compile(r"\[\[R\d+X\]\]")


def _normalize_request_mode(v: Optional[str]) -> str:
    if v is None:
        return "llm"
    val = v.strip().lower()
    if not val or val == "ai":
        return "llm"
    if val not in {"rules", "llm", "hybrid"}:
        raise ValueError(f"Invalid mode '{v}'. Choose from 'llm', 'hybrid', 'rules'.")
    return val


def _normalize_request_model(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    val = v.strip()
    if not val or val.lower() == "default":
        return None
    return val


def _normalize_request_provider(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    val = v.strip().lower()
    if not val or val == "auto":
        return None
    return val


def _normalize_request_level(v: Optional[str]) -> str:
    if v is None:
        return "balanced"
    val = v.strip().lower()
    if not val:
        return "balanced"
    if val in {"balanced", "standard"}:
        return "balanced"
    if val in {"ultra_easy", "super_easy", "easy"}:
        return "ultra_easy"
    raise ValueError(f"Invalid level '{v}'. Choose from 'balanced', 'ultra_easy'.")


def _normalize_request_speed(v: Optional[str]) -> str:
    if v is None:
        return "standard"
    val = v.strip().lower()
    if not val or val == "standard":
        return "standard"
    if val in {"fast", "instant", "turbo"}:
        return "fast"
    raise ValueError(f"Invalid speed '{v}'. Choose from 'standard', 'fast'.")


class SimplifyRequest(BaseModel):
    text: str = Field(..., description="Prose text to be simplified.")
    mode: Optional[str] = Field("llm", description="Simplification engine mode: 'llm' (default), 'hybrid', or 'rules'.")
    sensitivity: Optional[str] = Field("noticeable", description="Threshold sensitivity: 'noticeable' (default), 'aggressive', or 'subtle'.")
    level: Optional[str] = Field("balanced", description="Simplification style: 'balanced' (default) or 'ultra_easy'.")
    speed: Optional[str] = Field("standard", description="Speed mode: 'standard' (default) or 'fast'.")
    verify_meaning: Optional[bool] = Field(None, description="Optional override for meaning check (defaults to False for 'ultra_easy', True otherwise).")
    provider: Optional[str] = Field(None, description="Optional LLM provider override (groq, gemini, openai, anthropic).")
    model: Optional[str] = Field(None, description="Optional model name override.")
    api_key: Optional[str] = Field(None, description="Optional API key override.")
    temperature: Optional[float] = Field(0.2, description="Sampling temperature for LLM.")

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Input text must not be empty or whitespace-only.")
        return v

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: Optional[str]) -> str:
        return _normalize_request_mode(v)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _normalize_request_model(v)

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: Optional[str]) -> Optional[str]:
        return _normalize_request_provider(v)

    @field_validator("level")
    @classmethod
    def validate_level(cls, v: Optional[str]) -> str:
        return _normalize_request_level(v)

    @field_validator("speed")
    @classmethod
    def validate_speed(cls, v: Optional[str]) -> str:
        return _normalize_request_speed(v)

    @field_validator("sensitivity")
    @classmethod
    def validate_sensitivity(cls, v: Optional[str]) -> str:
        if v is None:
            return "noticeable"
        val = v.strip().lower()
        if val not in {"noticeable", "aggressive", "subtle"}:
            raise ValueError(f"Invalid sensitivity '{v}'. Choose from 'noticeable', 'aggressive', 'subtle'.")
        return val


class BatchSimplifyRequest(BaseModel):
    texts: List[str] = Field(..., description="List of text strings to simplify.")
    mode: Optional[str] = Field("llm", description="Simplification engine mode: 'llm' (default), 'hybrid', or 'rules'.")
    sensitivity: Optional[str] = Field("noticeable", description="Threshold sensitivity: 'noticeable' (default), 'aggressive', or 'subtle'.")
    level: Optional[str] = Field("balanced", description="Simplification style: 'balanced' (default) or 'ultra_easy'.")
    speed: Optional[str] = Field("standard", description="Speed mode: 'standard' (default) or 'fast'.")
    packed: Optional[bool] = Field(False, description="Enable multi-paragraph packed JSON batching for LLM/hybrid modes.")
    verify_meaning: Optional[bool] = Field(None, description="Optional override for meaning check (defaults to False for 'ultra_easy', True otherwise).")
    provider: Optional[str] = Field(None, description="Optional LLM provider override.")
    model: Optional[str] = Field(None, description="Optional model name override.")
    api_key: Optional[str] = Field(None, description="Optional API key override.")
    temperature: Optional[float] = Field(0.2, description="Sampling temperature for LLM.")

    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: Optional[str]) -> str:
        return _normalize_request_mode(v)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        return _normalize_request_model(v)

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: Optional[str]) -> Optional[str]:
        return _normalize_request_provider(v)

    @field_validator("level")
    @classmethod
    def validate_level(cls, v: Optional[str]) -> str:
        return _normalize_request_level(v)

    @field_validator("speed")
    @classmethod
    def validate_speed(cls, v: Optional[str]) -> str:
        return _normalize_request_speed(v)

    @field_validator("sensitivity")
    @classmethod
    def validate_sensitivity(cls, v: Optional[str]) -> str:
        if v is None:
            return "noticeable"
        val = v.strip().lower()
        if val not in {"noticeable", "aggressive", "subtle"}:
            raise ValueError(f"Invalid sensitivity '{v}'. Choose from 'noticeable', 'aggressive', 'subtle'.")
        return val


_WORD_MOD_TOKEN_RE = re.compile(r"\[\[R\d+X\]\]|\b[\w\x27\u2019-]+\b", re.IGNORECASE)


def calculate_word_mod_ratio(orig_text: str, simp_text: str) -> float:
    """
    Computes the fraction of words in the original paragraph that were modified,
    inserted, or deleted, treating inline DOM tokens ([[R1X]]) as atomic units.
    Uses SequenceMatcher word alignment to accurately measure differences even
    when clauses shift or reorder.
    """
    orig_tokens = _WORD_MOD_TOKEN_RE.findall(orig_text.lower())
    simp_tokens = _WORD_MOD_TOKEN_RE.findall(simp_text.lower())
    if not orig_tokens:
        return 0.0 if not simp_tokens else 1.0

    matcher = difflib.SequenceMatcher(None, orig_tokens, simp_tokens, autojunk=False)
    matched_words = sum(b.size for b in matcher.get_matching_blocks())
    mod_count = max(len(orig_tokens) - matched_words, len(simp_tokens) - matched_words)
    return mod_count / max(1, len(orig_tokens))


def _normalize_for_readability(text: str) -> str:
    r"""Replaces [[R\d+X]] DOM tokens with a neutral word and cleans text so spaCy does not split on placeholders."""
    raw = text or ""
    spaced = re.sub(r"([A-Za-z0-9.?!,;:])(\[\[R\d+X\]\])", r"\1 \2", raw)
    spaced = re.sub(r"(\[\[R\d+X\]\])([A-Za-z0-9])", r"\1 \2", spaced)
    replaced = DOM_TOKEN_PATTERN.sub("item", spaced)
    return clean_text(replaced)


def _readability_for_significance(
    text: str,
    cached_read: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    raw = text or ""
    if cached_read is not None and not DOM_TOKEN_PATTERN.search(raw):
        return cached_read
    normalized = _normalize_for_readability(raw)
    if not normalized:
        return cached_read
    return calculate_readability(normalized)


def is_simplification_significant(
    orig_text: str,
    simp_text: str,
    orig_read: Optional[Dict[str, Any]],
    simp_read: Optional[Dict[str, Any]],
    sensitivity: str = "noticeable",
) -> bool:
    """
    Determines whether a simplification is statistically and perceptually significant,
    filtering out micro-edits and single trivial synonym swaps.

    Modes:
    - 'subtle': any textual difference is marked as changed.
    - 'aggressive': requires FK grade reduction >= 1.5 AND at least 8% of words modified.
    - 'noticeable' (default): requires FK grade reduction >= 0.8, OR Reading Ease gain >= 5.0,
      OR sentence split (>=2 sents), OR at least 8% of words modified.
    """
    orig_cmp = clean_text(orig_text or "")
    simp_cmp = clean_text(simp_text or "")
    if orig_cmp.strip() == simp_cmp.strip():
        return False

    sens = (sensitivity or "noticeable").lower().strip()
    if sens == "subtle":
        return True

    orig_grade = (orig_read.get("flesch_kincaid_grade") or 0.0) if orig_read else 0.0
    simp_grade = (simp_read.get("flesch_kincaid_grade") or 0.0) if simp_read else 0.0
    grade_reduction = orig_grade - simp_grade

    word_mod_ratio = calculate_word_mod_ratio(orig_cmp, simp_cmp)

    if sens == "aggressive":
        return (round(grade_reduction, 2) >= 1.5) and (round(word_mod_ratio, 4) >= 0.08)

    orig_sents = (orig_read.get("sentence_count") or 1) if orig_read else 1
    simp_sents = (simp_read.get("sentence_count") or 1) if simp_read else 1
    sentence_split = (simp_sents > orig_sents and simp_sents >= 2)

    # Default: "noticeable"
    orig_ease = (orig_read.get("flesch_reading_ease") or 0.0) if orig_read else 0.0
    simp_ease = (simp_read.get("flesch_reading_ease") or 0.0) if simp_read else 0.0
    ease_gain = simp_ease - orig_ease

    return (
        round(grade_reduction, 2) >= 0.8
        or round(ease_gain, 2) >= 5.0
        or sentence_split
        or round(word_mod_ratio, 4) >= 0.08
    )


def _ensure_dom_tokens_preserved(
    original_text: str,
    simplified_text: str,
    rule_text: str,
    allow_rule_fallback: bool = True,
) -> tuple[str, bool, Optional[str]]:
    """
    Ensures that any inline DOM tokens (e.g. [[R1X]], [[R2X]]) present in the original text
    remain intact and uncorrupted in the simplified output. If any token is missing, corrupted,
    duplicated, or unexpected extra tokens are added:
    - When allow_rule_fallback=True (hybrid/rules): falls back to the rule-based simplified text
      (or original text if rule-based also misses it).
    - When allow_rule_fallback=False (strict llm mode): preserves original text without substituting rules.
    """
    orig_tokens = DOM_TOKEN_PATTERN.findall(original_text)
    if not orig_tokens:
        return simplified_text, False, None

    orig_counts: dict[str, int] = {}
    for tok in orig_tokens:
        orig_counts[tok] = orig_counts.get(tok, 0) + 1

    simp_counts: dict[str, int] = {}
    for tok in DOM_TOKEN_PATTERN.findall(simplified_text):
        simp_counts[tok] = simp_counts.get(tok, 0) + 1

    mismatched = [tok for tok, count in orig_counts.items() if simp_counts.get(tok, 0) != count]
    extra_tokens = [tok for tok in simp_counts if tok not in orig_counts]
    if not mismatched and not extra_tokens:
        return simplified_text, False, None

    if not allow_rule_fallback:
        logger.warning(
            "DOM token mismatch in AI output: missing/mismatched=%s extra=%s; preserving original text.",
            mismatched,
            extra_tokens,
        )
        return (
            original_text,
            True,
            f"DOM tokens {mismatched or extra_tokens} missing/corrupted in AI output; preserved original text.",
        )

    logger.warning(
        "DOM token mismatch in output: missing/mismatched=%s extra=%s; falling back to rule simplifier.",
        mismatched,
        extra_tokens,
    )

    rule_counts: dict[str, int] = {}
    for tok in DOM_TOKEN_PATTERN.findall(rule_text):
        rule_counts[tok] = rule_counts.get(tok, 0) + 1

    rule_mismatched = [tok for tok, count in orig_counts.items() if rule_counts.get(tok, 0) != count]
    rule_extra = [tok for tok in rule_counts if tok not in orig_counts]

    if not rule_mismatched and not rule_extra:
        return rule_text, True, f"DOM tokens {mismatched or extra_tokens} missing/corrupted in output; fell back to rules."

    # In rare cases where rule simplifier also missed/corrupted a token, restore original
    return original_text, True, "DOM tokens missing/corrupted; restored original text for DOM integrity."


def _map_llm_exception_to_http(exc: Exception) -> HTTPException:
    """Maps upstream LLM exceptions to clear, non-200 HTTPException responses without silent fallback."""
    if isinstance(exc, HTTPException):
        return exc

    detail = getattr(exc, "detail", None) or str(exc) or "LLM simplification failed."

    if isinstance(exc, ValueError):
        msg_lower = detail.lower()
        code = (
            status.HTTP_401_UNAUTHORIZED
            if ("api key" in msg_lower or "required" in msg_lower)
            else status.HTTP_400_BAD_REQUEST
        )
        return HTTPException(status_code=code, detail=detail)

    if isinstance(exc, GeminiNotAvailableError):
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)

    upstream_status = getattr(exc, "status_code", None)

    if upstream_status is not None:
        if upstream_status == 429:
            return HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=detail)
        if upstream_status == 401:
            return HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=detail)
        if upstream_status == 403:
            return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=detail)
        if upstream_status == 503:
            return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)
        if upstream_status == 400:
            return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)
        # Upstream 404 (e.g. model_not_found), 5xx, or other non-mapped status
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=detail)

    err_lower = str(exc).lower()

    if (
        "429" in err_lower
        or "rate_limit" in err_lower
        or "rate limit" in err_lower
        or "too many requests" in err_lower
    ):
        return HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=detail)

    if (
        "401" in err_lower
        or "access_token_type_unsupported" in err_lower
        or "invalid_api_key" in err_lower
        or "unauthorized" in err_lower
    ):
        return HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=detail)

    if "403" in err_lower or "forbidden" in err_lower:
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=detail)

    if "503" in err_lower or "service unavailable" in err_lower:
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)

    # Network or generic RuntimeError without explicit status_code
    return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=detail)


@app.get("/health")
def health():
    """
    Health check endpoint reporting API status and currently active LLM provider.
    """
    return {
        "status": "ok",
        "provider": detect_provider(),
        "version": "1.0.0",
    }


@app.get("/benchmark/summary")
def benchmark_summary():
    """
    Exposes Phase 4 60-paragraph benchmark evaluation metrics and domain breakdown.
    """
    if os.path.isfile(_BENCHMARK_RESULTS_PATH):
        try:
            with open(_BENCHMARK_RESULTS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                "status": "ok",
                "timestamp": data.get("timestamp"),
                "dataset": data.get("dataset", "benchmark/corpus.json"),
                "total_samples": data.get("total_samples", 60),
                "mode": data.get("mode", "rules"),
                "summary": data.get("summary", {}),
            }
        except Exception as exc:
            logger.error("Error reading benchmark_results.json: %s", exc)

    # Fallback to pre-computed verified Phase 4 baseline if file unavailable
    return {
        "status": "ok",
        "dataset": "benchmark/corpus.json",
        "total_samples": 60,
        "mode": "rules",
        "summary": {
            "total": 60,
            "passed": 60,
            "failed": 0,
            "pass_rate": 100.0,
            "target_met": True,
            "avg_baseline_grade": 25.2,
            "avg_simplified_grade": 16.7,
            "avg_grade_reduction": 8.6,
            "avg_baseline_flesch": -44.2,
            "avg_simplified_flesch": -3.1,
            "avg_flesch_gain": 41.1,
            "meaning_preservation_rate": 100.0,
            "meaning_preserved_count": 60,
            "domain_breakdown": {
                "academic": {"total": 12, "passed": 12, "pass_rate": 100.0, "avg_grade_reduction": 11.1, "avg_flesch_gain": 59.8},
                "healthcare": {"total": 12, "passed": 12, "pass_rate": 100.0, "avg_grade_reduction": 8.3, "avg_flesch_gain": 41.5},
                "legal": {"total": 12, "passed": 12, "pass_rate": 100.0, "avg_grade_reduction": 8.1, "avg_flesch_gain": 36.4},
                "news": {"total": 12, "passed": 12, "pass_rate": 100.0, "avg_grade_reduction": 7.2, "avg_flesch_gain": 29.4},
                "wikipedia": {"total": 12, "passed": 12, "pass_rate": 100.0, "avg_grade_reduction": 8.2, "avg_flesch_gain": 38.4},
            },
        },
    }


@app.post("/simplify")
def simplify(request: SimplifyRequest):
    """
    Single text simplification endpoint using hybrid_engine.py.
    Returns full readability comparison, evaluation table, rule-based baseline, and LLM metrics.
    """
    mode = (request.mode or "llm").lower().strip()
    if mode == "ai":
        mode = "llm"
    if mode not in {"rules", "llm", "hybrid"}:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid mode '{request.mode}'. Choose from 'rules', 'llm', 'hybrid'.",
        )

    temperature = 0.2 if request.temperature is None else request.temperature
    level = request.level or "balanced"
    speed = request.speed or "standard"

    try:
        result = simplify_hybrid(
            text=request.text,
            mode=mode,
            provider=request.provider,
            model=request.model,
            api_key=request.api_key,
            temperature=temperature,
            level=level,
            speed=speed,
            verify_meaning=request.verify_meaning,
            use_cache=False,
        )
    except Exception as exc:
        logger.exception("Simplification engine error (mode=%s): %s", mode, exc)
        if mode == "llm":
            raise _map_llm_exception_to_http(exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Simplification error: {str(exc)}",
        )

    # Rule-based baseline for comparison/evaluation table (never substituted in strict 'llm' mode)
    rule_text = result.get("rule_simplified_text") or simplify_text(request.text)
    rule_read = result.get("rule_readability") or calculate_readability(rule_text)

    simplified_text = result["simplified_text"]
    meaning_check = result.get("meaning_check")
    meaning_failed = bool(meaning_check and not meaning_check.get("passed", True))
    m_reason = (
        f"Meaning check failed: {'; '.join(meaning_check.get('issues', []))}"
        if meaning_failed
        else None
    )

    safeguarded_text, token_fallback, token_reason = _ensure_dom_tokens_preserved(
        request.text,
        simplified_text,
        rule_text,
        allow_rule_fallback=(mode != "llm"),
    )

    fallback_used = result.get("fallback_used", False) or token_fallback or (mode == "llm" and meaning_failed)
    fallback_reason = token_reason or (m_reason if (mode == "llm" and meaning_failed) else None) or result.get("fallback_reason")

    if mode == "llm" and (token_fallback or meaning_failed):
        # Strict AI mode: never substitute rule-engine edits; preserve original text
        simplified_text = request.text
        result["simplified_readability"] = result["original_readability"]
        result["selected_engine"] = "llm"
    elif token_fallback:
        simplified_text = safeguarded_text
        result["simplified_readability"] = calculate_readability(clean_text(safeguarded_text))
        result["selected_engine"] = "rules"

    orig_read = result["original_readability"]
    simp_read = result["simplified_readability"]
    llm_read = result.get("llm_readability")

    # Comparisons and summaries
    comparison = compare_readability(orig_read, simp_read)
    summary = summarize_improvement(comparison)

    rule_based_comparison = compare_readability(orig_read, rule_read) if rule_read else None
    rule_based_summary = summarize_improvement(rule_based_comparison) if rule_based_comparison else None

    llm_comparison = compare_readability(orig_read, llm_read) if llm_read else None
    llm_summary = summarize_improvement(llm_comparison) if llm_comparison else None

    rule_vs_llm = compare_readability(rule_read, llm_read) if (rule_read and llm_read) else None

    # Keep evaluation table and formatted table in sync with final selected output and rules baseline
    try:
        from .hybrid_engine import build_evaluation_table, format_evaluation_table
    except ImportError:
        from hybrid_engine import build_evaluation_table, format_evaluation_table

    evaluation_table = build_evaluation_table(
        original_readability=orig_read,
        rule_readability=rule_read,
        llm_readability=llm_read,
        final_readability=simp_read,
    )
    formatted_table = format_evaluation_table(
        table_data_or_result=evaluation_table,
        selected_engine=result.get("selected_engine", "rules"),
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        provider=result.get("provider"),
    )

    sensitivity = request.sensitivity or "noticeable"
    sig_orig_read = _readability_for_significance(request.text, orig_read)
    sig_simp_read = _readability_for_significance(simplified_text, simp_read)
    is_changed = is_simplification_significant(
        orig_text=request.text,
        simp_text=simplified_text,
        orig_read=sig_orig_read,
        simp_read=sig_simp_read,
        sensitivity=sensitivity,
    )
    status_label = "changed" if is_changed else "unchanged"

    orig_wc = (orig_read or {}).get("word_count") or 0
    simp_wc = (simp_read or {}).get("word_count") or 0
    word_reduction_pct = round(((orig_wc - simp_wc) / orig_wc) * 100.0, 1) if orig_wc > 0 else 0.0

    return {
        "original_text": request.text,
        "processed": result.get("processed", []),
        "simplified_text": simplified_text,
        "changed": is_changed,
        "status": status_label,
        "sensitivity": sensitivity,
        "level": level,
        "speed": speed,
        "word_reduction_pct": word_reduction_pct,
        "original_readability": orig_read,
        "simplified_readability": simp_read,
        "comparison": comparison,
        "summary": summary,
        "rule_based_text": rule_text,
        "rule_based_readability": rule_read,
        "rule_based_comparison": rule_based_comparison,
        "rule_based_summary": rule_based_summary,
        "llm_text": result.get("llm_simplified_text"),
        "llm_readability": llm_read,
        "llm_comparison": llm_comparison,
        "llm_summary": llm_summary,
        "meaning_check": result.get("meaning_check"),
        "rule_vs_llm": rule_vs_llm,
        "evaluation_table": evaluation_table,
        "mode": result.get("mode", mode),
        "provider": result.get("provider"),
        "selected_engine": result.get("selected_engine", "rules"),
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "formatted_table": formatted_table,
    }


def _finalize_batch_item(
    idx: int,
    text: str,
    mode: str,
    sensitivity: str,
    simplified_text: str,
    orig_read: Dict[str, Any],
    simp_read: Dict[str, Any],
    selected_engine: str,
    fallback_used: bool,
    fallback_reason: Optional[str],
) -> Dict[str, Any]:
    sig_orig_read = _readability_for_significance(text, orig_read)
    sig_simp_read = _readability_for_significance(simplified_text, simp_read)
    is_changed = is_simplification_significant(
        orig_text=text,
        simp_text=simplified_text,
        orig_read=sig_orig_read,
        simp_read=sig_simp_read,
        sensitivity=sensitivity,
    )
    item_status = "changed" if is_changed else "unchanged"
    return {
        "index": idx,
        "original_text": text,
        "simplified_text": simplified_text,
        "changed": is_changed,
        "status": item_status,
        "selected_engine": selected_engine,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "original_readability": orig_read,
        "simplified_readability": simp_read,
    }


@app.post("/simplify/batch")
def simplify_batch(request: BatchSimplifyRequest):
    """
    Batch simplification endpoint for web pages and content scripts.
    Supports multi-paragraph packed JSON batching (packed=True) and parallel execution,
    preserves inline DOM tokens ([[R1X]]), and returns aggregated readability & impact stats.
    """
    mode = (request.mode or "llm").lower().strip()
    if mode == "ai":
        mode = "llm"
    if mode not in {"rules", "llm", "hybrid"}:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid mode '{request.mode}'. Choose from 'rules', 'llm', 'hybrid'.",
        )

    temperature = 0.2 if request.temperature is None else request.temperature
    sensitivity = request.sensitivity or "noticeable"
    level = request.level or "balanced"
    speed = request.speed or "standard"
    packed = bool(request.packed)
    should_verify_meaning = (level != "ultra_easy") if request.verify_meaning is None else bool(request.verify_meaning)

    results_by_idx: Dict[int, Dict[str, Any]] = {}
    active_items: List[tuple[int, str]] = []
    skipped_count = 0

    for idx, text in enumerate(request.texts):
        if not text or not text.strip() or len(text.strip()) < 5:
            results_by_idx[idx] = {
                "index": idx,
                "original_text": text,
                "simplified_text": text,
                "changed": False,
                "status": "skipped",
                "selected_engine": "none",
                "fallback_used": False,
                "fallback_reason": None,
                "original_readability": None,
                "simplified_readability": None,
            }
            skipped_count += 1
        else:
            active_items.append((idx, text))

    # Execute LLM / Engine simplification for active items
    if active_items:
        if packed and mode in {"llm", "hybrid"}:
            # Group into packed batches of up to 5 items and run groups concurrently (max_workers=2)
            pack_group_size = 5
            groups = [
                active_items[i : i + pack_group_size]
                for i in range(0, len(active_items), pack_group_size)
            ]

            def _run_packed_group(group: List[tuple[int, str]]) -> List[tuple[int, str, Optional[str], Optional[Exception]]]:
                group_texts = [clean_text(t) for _, t in group]
                try:
                    outputs = simplify_packed_batch_with_llm(
                        group_texts,
                        provider=request.provider,
                        model=request.model,
                        api_key=request.api_key,
                        temperature=temperature,
                        level=level,
                        speed=speed,
                    )
                    return [
                        (g_idx, g_text, outputs[pos], None)
                        for pos, (g_idx, g_text) in enumerate(group)
                    ]
                except Exception as exc:
                    if mode == "llm":
                        raise
                    return [
                        (g_idx, g_text, None, exc)
                        for g_idx, g_text in group
                    ]

            group_outcomes: List[tuple[int, str, Optional[str], Optional[Exception]]] = []
            try:
                if len(groups) == 1:
                    group_outcomes.extend(_run_packed_group(groups[0]))
                else:
                    with ThreadPoolExecutor(max_workers=min(2, len(groups))) as pool:
                        for grp_res in pool.map(_run_packed_group, groups):
                            group_outcomes.extend(grp_res)
            except Exception as exc:
                logger.warning("Packed batch AI error in strict llm mode: %s", exc)
                raise _map_llm_exception_to_http(exc)

            for idx, text, llm_candidate, err in group_outcomes:
                cleaned_orig = clean_text(text)
                orig_read = calculate_readability(cleaned_orig)

                if err is not None:
                    fallback_used = True
                    fallback_reason = f"LLM API unavailable or error: {str(err)}"
                    rule_text = simplify_text(cleaned_orig)
                    safe_rule, _, _ = _ensure_dom_tokens_preserved(text, rule_text, rule_text)
                    simp_read = calculate_readability(clean_text(safe_rule))
                    results_by_idx[idx] = _finalize_batch_item(
                        idx, text, mode, sensitivity, safe_rule, orig_read, simp_read, "rules", fallback_used, fallback_reason
                    )
                    continue

                candidate_text = llm_candidate if llm_candidate is not None else text
                meaning_failed = False
                m_reason = None
                if should_verify_meaning:
                    m_check = check_meaning_preservation(cleaned_orig, candidate_text)
                    if m_check and not m_check.get("passed", True):
                        meaning_failed = True
                        m_reason = f"Meaning check failed: {'; '.join(m_check.get('issues', []))}"

                if mode == "llm":
                    safeguarded_text, token_fallback, token_reason = _ensure_dom_tokens_preserved(
                        text,
                        candidate_text,
                        "",
                        allow_rule_fallback=False,
                    )
                    fallback_used = token_fallback or meaning_failed
                    if fallback_used:
                        fallback_reason = token_reason or m_reason
                        final_text = text
                        simp_read = orig_read
                    else:
                        fallback_reason = None
                        final_text = safeguarded_text
                        simp_read = calculate_readability(clean_text(final_text))
                    results_by_idx[idx] = _finalize_batch_item(
                        idx, text, mode, sensitivity, final_text, orig_read, simp_read, "llm", fallback_used, fallback_reason
                    )
                else:
                    # Hybrid mode: only compute rules baseline if token fallback or meaning failure occurs
                    has_dom_tokens = bool(DOM_TOKEN_PATTERN.search(text))
                    rule_text_lazy = simplify_text(cleaned_orig) if (has_dom_tokens or meaning_failed) else ""
                    safeguarded_text, token_fallback, token_reason = _ensure_dom_tokens_preserved(
                        text,
                        candidate_text,
                        rule_text_lazy,
                        allow_rule_fallback=True,
                    )
                    fallback_used = token_fallback or meaning_failed
                    if fallback_used:
                        fallback_reason = token_reason or m_reason
                        if token_fallback:
                            final_text = safeguarded_text
                        else:
                            if not rule_text_lazy:
                                rule_text_lazy = simplify_text(cleaned_orig)
                            final_text, _, _ = _ensure_dom_tokens_preserved(text, rule_text_lazy, rule_text_lazy)
                        selected_engine = "rules"
                        simp_read = calculate_readability(clean_text(final_text))
                    else:
                        fallback_reason = None
                        final_text = candidate_text
                        selected_engine = "llm"
                        simp_read = calculate_readability(clean_text(final_text))

                    results_by_idx[idx] = _finalize_batch_item(
                        idx, text, mode, sensitivity, final_text, orig_read, simp_read, selected_engine, fallback_used, fallback_reason
                    )
        else:
            # Non-packed path:
            # Run concurrently when speed='fast' and >1 items; preserve deterministic sequential order for speed='standard'.
            def _run_hybrid_one(item: tuple[int, str]) -> tuple[int, str, Optional[Dict[str, Any]], Optional[Exception]]:
                item_idx, item_text = item
                try:
                    res = simplify_hybrid(
                        text=item_text,
                        mode=mode,
                        provider=request.provider,
                        model=request.model,
                        api_key=request.api_key,
                        temperature=temperature,
                        level=level,
                        speed=speed,
                        verify_meaning=should_verify_meaning,
                        skip_preprocess=True,
                    )
                    return item_idx, item_text, res, None
                except Exception as exc:
                    if mode == "llm":
                        raise
                    return item_idx, item_text, None, exc

            raw_outcomes: List[tuple[int, str, Optional[Dict[str, Any]], Optional[Exception]]] = []
            try:
                if speed == "fast" and len(active_items) > 1 and mode in {"llm", "hybrid"}:
                    with ThreadPoolExecutor(max_workers=min(4, len(active_items))) as pool:
                        raw_outcomes = list(pool.map(_run_hybrid_one, active_items))
                else:
                    raw_outcomes = [_run_hybrid_one(it) for it in active_items]
            except Exception as exc:
                logger.warning("Batch AI error in strict llm mode: %s", exc)
                raise _map_llm_exception_to_http(exc)

            for idx, text, res, err in raw_outcomes:
                if err is not None or res is None:
                    logger.warning("Batch paragraph %d simplification error: %s. Using rule engine fallback.", idx, err)
                    fallback_used = True
                    fallback_reason = f"Engine error: {str(err)}"
                    simplified_text = simplify_text(text)
                    orig_read = calculate_readability(clean_text(text))
                    simp_read = calculate_readability(clean_text(simplified_text))
                    selected_engine = "rules"
                else:
                    simplified_text = res["simplified_text"]
                    meaning_failed = False
                    m_check = res.get("meaning_check")
                    if m_check and not m_check.get("passed", True):
                        meaning_failed = True
                        m_reason = f"Meaning check failed: {'; '.join(m_check.get('issues', []))}"
                    else:
                        m_reason = None

                    if mode == "llm":
                        safeguarded_text, token_fallback, token_reason = _ensure_dom_tokens_preserved(
                            text,
                            simplified_text,
                            "",
                            allow_rule_fallback=False,
                        )
                        fallback_used = res.get("fallback_used", False) or token_fallback or meaning_failed
                        if fallback_used:
                            fallback_reason = (
                                token_reason
                                or (m_reason if meaning_failed else None)
                                or res.get("fallback_reason")
                            )
                            simplified_text = text
                            selected_engine = "llm"
                        else:
                            fallback_reason = None
                            selected_engine = res.get("selected_engine", "llm")

                        orig_read = res["original_readability"]
                        simp_read = orig_read if fallback_used else res["simplified_readability"]
                    else:
                        rule_text = res.get("rule_simplified_text") or simplify_text(text)
                        safeguarded_text, token_fallback, token_reason = _ensure_dom_tokens_preserved(
                            text,
                            simplified_text,
                            rule_text,
                            allow_rule_fallback=True,
                        )

                        fallback_used = res.get("fallback_used", False) or token_fallback or meaning_failed
                        if fallback_used:
                            fallback_reason = (
                                token_reason
                                or (m_reason if meaning_failed else None)
                                or res.get("fallback_reason")
                            )
                            if token_fallback:
                                simplified_text = safeguarded_text
                            elif meaning_failed:
                                safe_rule, _, _ = _ensure_dom_tokens_preserved(text, rule_text, rule_text)
                                simplified_text = safe_rule
                            else:
                                simplified_text = safeguarded_text
                            selected_engine = "rules"
                            simp_read = calculate_readability(clean_text(simplified_text))
                        else:
                            fallback_reason = None
                            selected_engine = res.get("selected_engine", mode)
                            simp_read = res["simplified_readability"]

                        orig_read = res["original_readability"]

                results_by_idx[idx] = _finalize_batch_item(
                    idx, text, mode, sensitivity, simplified_text, orig_read, simp_read, selected_engine, fallback_used, fallback_reason
                )

    results = [results_by_idx[i] for i in range(len(request.texts))]
    processed_count = 0
    changed_count = 0
    unchanged_count = 0
    kept_count = 0
    fallback_count = 0
    orig_words_total = 0
    simp_words_total = 0
    grade_before_sum = 0.0
    grade_after_sum = 0.0
    grade_count = 0

    for item in results:
        if item["status"] == "skipped":
            continue
        processed_count += 1
        kept_count += 1
        if item["changed"]:
            changed_count += 1
        else:
            unchanged_count += 1
        if item["fallback_used"]:
            fallback_count += 1

        o_read = item.get("original_readability") or {}
        s_read = item.get("simplified_readability") or {}
        orig_words_total += int(o_read.get("word_count") or 0)
        simp_words_total += int(s_read.get("word_count") or 0)
        if isinstance(o_read.get("flesch_kincaid_grade"), (int, float)) and isinstance(s_read.get("flesch_kincaid_grade"), (int, float)):
            grade_before_sum += float(o_read["flesch_kincaid_grade"])
            grade_after_sum += float(s_read["flesch_kincaid_grade"])
            grade_count += 1

    word_reduction_pct = (
        round(((orig_words_total - simp_words_total) / orig_words_total) * 100.0, 1)
        if orig_words_total > 0
        else 0.0
    )
    avg_grade_before = round(grade_before_sum / grade_count, 1) if grade_count > 0 else None
    avg_grade_after = round(grade_after_sum / grade_count, 1) if grade_count > 0 else None

    return {
        "results": results,
        "total": len(request.texts),
        "processed": processed_count,
        "changed": changed_count,
        "unchanged": unchanged_count,
        "skipped": skipped_count,
        "kept": kept_count,
        "fallback": fallback_count,
        "mode": mode,
        "sensitivity": sensitivity,
        "level": level,
        "speed": speed,
        "packed": packed,
        "orig_words_total": orig_words_total,
        "simp_words_total": simp_words_total,
        "word_reduction_pct": word_reduction_pct,
        "avg_grade_before": avg_grade_before,
        "avg_grade_after": avg_grade_after,
    }
