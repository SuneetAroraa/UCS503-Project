#!/usr/bin/env python3
"""
benchmark_eval.py - Automated Benchmark Evaluation Harness

Empirically evaluates readability simplification across the curated 60-paragraph
benchmark dataset (academic, healthcare, wikipedia, news, legal) to verify
target achievement (>= 90% readability improvement pass rate).

Supports:
- Offline rule-based engine (100% local, no API required)
- Calibrated LLM engine (Groq, Gemini, OpenAI, Anthropic)
- Semantic Hybrid engine (LLM + meaning preservation verification + rule fallback)
- Comparative 'all' mode
"""

import argparse
import csv
import datetime
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure code/python is in sys.path for direct script execution
_base_dir = os.path.abspath(os.path.dirname(__file__))
_code_dir = os.path.join(_base_dir, "code", "python")
if _code_dir not in sys.path:
    sys.path.insert(0, _code_dir)

try:
    from preprocessing import clean_text
    from readability import calculate_readability
    from simplifier import simplify_text
    from evaluation import compare_readability, summarize_improvement
    from meaning_check import check_meaning_preservation
    from hybrid_engine import simplify_hybrid
    from llm_simplifier import detect_provider, simplify_with_llm
except ImportError:
    from code.python.preprocessing import clean_text
    from code.python.readability import calculate_readability
    from code.python.simplifier import simplify_text
    from code.python.evaluation import compare_readability, summarize_improvement
    from code.python.meaning_check import check_meaning_preservation
    from code.python.hybrid_engine import simplify_hybrid
    from code.python.llm_simplifier import detect_provider, simplify_with_llm

logger = logging.getLogger("benchmark_eval")

DEFAULT_DATASET = os.path.join("benchmark", "corpus.json")
DEFAULT_OUTPUT = os.path.join("benchmark", "benchmark_results.json")
TARGET_PASS_RATE = 90.0


def check_llm_connectivity(
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> bool:
    """
    Probes whether the remote LLM endpoint is reachable without crashing.
    Returns False immediately on network unreachable, DNS, or socket errors.
    """
    try:
        res = simplify_with_llm(
            "The engineering department utilized substantial computational resources.",
            provider=provider,
            api_key=api_key,
            model=model,
        )
        return bool(res and res.strip())
    except Exception as exc:
        logger.info("LLM connectivity check failed for '%s': %s", provider, exc)
        return False


def load_corpus(
    dataset_path: str = DEFAULT_DATASET,
    domain_filter: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Loads benchmark paragraphs from a JSON dataset file with optional
    domain/source filtering and item limits.
    """
    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(f"Benchmark dataset not found at: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {dataset_path}, got {type(data).__name__}")

    # Validate essential schema keys
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Item #{idx} is not a valid JSON object")
        for req in ("id", "domain", "source_type", "text"):
            if req not in item or not str(item[req]).strip():
                raise ValueError(f"Item #{idx} ({item.get('id', 'unknown')}) missing required field: '{req}'")

    if domain_filter:
        df_lower = domain_filter.strip().lower()
        data = [
            d for d in data
            if df_lower in d.get("source_type", "").lower()
            or df_lower in d.get("domain", "").lower()
            or df_lower in d.get("id", "").lower()
        ]

    if limit is not None and limit > 0:
        data = data[:limit]

    return data


def evaluate_paragraph(
    paragraph: Dict[str, Any],
    mode: str = "rules",
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Evaluates a single paragraph through the specified engine mode.
    Returns detailed metrics including before/after readability, deltas,
    meaning preservation, and pass/fail status.
    """
    raw_text = paragraph["text"]
    cleaned_input = clean_text(raw_text)
    orig_metrics = calculate_readability(cleaned_input)

    p_id = paragraph.get("id", "")
    p_title = paragraph.get("title", "")
    p_domain = paragraph.get("domain", "")
    p_source = paragraph.get("source_type", "")

    fallback_used = False
    fallback_reason = None
    meaning_preserved = True
    meaning_issues: List[str] = []

    normalized_model = None
    if model is not None:
        stripped_model = str(model).strip()
        if stripped_model and stripped_model.lower() != "default":
            normalized_model = stripped_model

    if mode == "rules":
        simplified_text = simplify_text(cleaned_input)
        simp_metrics = calculate_readability(simplified_text)
        meaning_result = check_meaning_preservation(cleaned_input, simplified_text)
        meaning_preserved = bool(meaning_result.get("passed", False))
        meaning_issues = meaning_result.get("issues", [])

    elif mode == "llm":
        try:
            simplified_text = simplify_with_llm(
                cleaned_input,
                provider=provider,
                model=normalized_model,
                api_key=api_key,
                client=client,
            )
            simp_metrics = calculate_readability(simplified_text)
            meaning_result = check_meaning_preservation(cleaned_input, simplified_text)
            meaning_preserved = bool(meaning_result.get("passed", False))
            meaning_issues = meaning_result.get("issues", [])
        except Exception as exc:
            logger.warning("LLM simplification failed for paragraph %s: %s", p_id, exc)
            fallback_used = True
            fallback_reason = f"LLM API Error: {exc}"
            simplified_text = cleaned_input
            simp_metrics = orig_metrics
            meaning_preserved = False
            meaning_issues = [f"LLM API Error: {exc}"]

    elif mode == "hybrid":
        hybrid_res = simplify_hybrid(
            text=raw_text,
            mode="hybrid",
            provider=provider,
            api_key=api_key,
            model=normalized_model,
            client=client,
        )
        simplified_text = hybrid_res["simplified_text"]
        simp_metrics = hybrid_res["simplified_readability"]
        fallback_used = hybrid_res.get("fallback_used", False)
        fallback_reason = hybrid_res.get("fallback_reason")
        meaning_result = hybrid_res.get("meaning_check")
        if meaning_result:
            meaning_preserved = bool(meaning_result.get("passed", False))
            meaning_issues = meaning_result.get("issues", [])
        else:
            meaning_preserved = True
    else:
        raise ValueError(f"Unsupported evaluation mode: '{mode}'")

    # Readability changes
    comp = compare_readability(orig_metrics, simp_metrics)
    summ = summarize_improvement(comp)

    delta_flesch = round(simp_metrics["flesch_reading_ease"] - orig_metrics["flesch_reading_ease"], 2)
    delta_grade = round(simp_metrics["flesch_kincaid_grade"] - orig_metrics["flesch_kincaid_grade"], 2)
    grade_reduction = round(-delta_grade, 2)
    flesch_gain = round(delta_flesch, 2)

    # Standard pass criterion: Flesch Ease increased and Grade Level decreased
    passed = bool(summ["readability_improved"])
    status = "PASS" if passed else "FAIL"

    return {
        "id": p_id,
        "title": p_title,
        "domain": p_domain,
        "source_type": p_source,
        "mode": mode,
        "status": status,
        "passed": passed,
        "original_text": raw_text,
        "simplified_text": simplified_text,
        "baseline_flesch": round(orig_metrics["flesch_reading_ease"], 2),
        "baseline_grade": round(orig_metrics["flesch_kincaid_grade"], 2),
        "simplified_flesch": round(simp_metrics["flesch_reading_ease"], 2),
        "simplified_grade": round(simp_metrics["flesch_kincaid_grade"], 2),
        "delta_flesch": delta_flesch,
        "delta_grade": delta_grade,
        "grade_reduction": grade_reduction,
        "flesch_gain": flesch_gain,
        "baseline_difficult_words": len(orig_metrics["difficult_words"]),
        "simplified_difficult_words": len(simp_metrics["difficult_words"]),
        "meaning_preserved": meaning_preserved,
        "meaning_issues": meaning_issues,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
    }


def calculate_benchmark_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes summary pass rates, grade reductions, Flesch gains, and domain breakdown.
    Safe against empty input lists.
    """
    total = len(results)
    if total == 0:
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "pass_rate": 0.0,
            "target_met": False,
            "avg_baseline_grade": 0.0,
            "avg_simplified_grade": 0.0,
            "avg_grade_reduction": 0.0,
            "avg_baseline_flesch": 0.0,
            "avg_simplified_flesch": 0.0,
            "avg_flesch_gain": 0.0,
            "meaning_preservation_rate": 0.0,
            "meaning_preserved_count": 0,
            "domain_breakdown": {},
        }

    passed_count = sum(1 for r in results if r.get("passed", False))
    failed_count = total - passed_count
    pass_rate = round((passed_count / total) * 100.0, 2)
    target_met = pass_rate >= TARGET_PASS_RATE

    avg_base_grade = round(sum(r["baseline_grade"] for r in results) / total, 2)
    avg_simp_grade = round(sum(r["simplified_grade"] for r in results) / total, 2)
    avg_grade_reduction = round(sum(r["grade_reduction"] for r in results) / total, 2)

    avg_base_flesch = round(sum(r["baseline_flesch"] for r in results) / total, 2)
    avg_simp_flesch = round(sum(r["simplified_flesch"] for r in results) / total, 2)
    avg_flesch_gain = round(sum(r["flesch_gain"] for r in results) / total, 2)

    meaning_count = sum(1 for r in results if r.get("meaning_preserved", True))
    meaning_rate = round((meaning_count / total) * 100.0, 2)

    # Domain / source breakdown
    domain_map: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        st = r.get("source_type") or "other"
        domain_map.setdefault(st, []).append(r)

    domain_breakdown: Dict[str, Dict[str, Any]] = {}
    for st, dom_results in sorted(domain_map.items()):
        d_total = len(dom_results)
        d_passed = sum(1 for dr in dom_results if dr.get("passed", False))
        d_rate = round((d_passed / d_total) * 100.0, 2) if d_total > 0 else 0.0
        d_grade_red = round(sum(dr["grade_reduction"] for dr in dom_results) / d_total, 2) if d_total > 0 else 0.0
        d_flesch_gain = round(sum(dr["flesch_gain"] for dr in dom_results) / d_total, 2) if d_total > 0 else 0.0
        domain_breakdown[st] = {
            "total": d_total,
            "passed": d_passed,
            "failed": d_total - d_passed,
            "pass_rate": d_rate,
            "avg_grade_reduction": d_grade_red,
            "avg_flesch_gain": d_flesch_gain,
        }

    return {
        "total": total,
        "passed": passed_count,
        "failed": failed_count,
        "pass_rate": pass_rate,
        "target_met": target_met,
        "avg_baseline_grade": avg_base_grade,
        "avg_simplified_grade": avg_simp_grade,
        "avg_grade_reduction": avg_grade_reduction,
        "avg_baseline_flesch": avg_base_flesch,
        "avg_simplified_flesch": avg_simp_flesch,
        "avg_flesch_gain": avg_flesch_gain,
        "meaning_preservation_rate": meaning_rate,
        "meaning_preserved_count": meaning_count,
        "domain_breakdown": domain_breakdown,
    }


def format_ascii_report(
    metrics: Dict[str, Any],
    results: List[Dict[str, Any]],
    mode: str,
    provider: Optional[str] = None,
) -> str:
    """
    Renders an ASCII evaluation report for terminal presentation.
    """
    if mode == "rules":
        prov_str = "offline"
    else:
        prov_str = provider if provider and provider != "auto" else detect_provider()

    title_line = f"BENCHMARK READABILITY EVALUATION REPORT [Engine: {mode} | Provider: {prov_str}]"
    width = 96
    lines = [
        "=" * width,
        f"{title_line:^{width}}",
        "=" * width,
        f"{'ID':<10} {'Domain':<26} {'Grade (Orig->Simp)':<22} {'Flesch Ease':<18} {'Meaning':<9} {'Status':<6}",
        "-" * width,
    ]

    for r in results:
        r_id = r.get("id", "")
        r_dom = (r.get("domain") or "")[:24]
        delta_grade = r.get("delta_grade", 0.0)
        grade_str = f"{r['baseline_grade']:.1f} -> {r['simplified_grade']:.1f} ({delta_grade:+.1f})"
        flesch_str = f"{r['baseline_flesch']:.1f} -> {r['simplified_flesch']:.1f}"
        meaning_str = "PASS" if r.get("meaning_preserved", True) else "WARN"
        status_str = r.get("status", "FAIL")

        lines.append(
            f"{r_id:<10} {r_dom:<26} {grade_str:<22} {flesch_str:<18} {meaning_str:<9} {status_str:<6}"
        )

    lines.extend([
        "=" * width,
        f"{'DOMAIN PERFORMANCE BREAKDOWN':^{width}}",
        "=" * width,
        f"{'Category':<24} {'Samples':<10} {'Passed':<10} {'Pass Rate':<14} {'Avg Grade Red.':<18} {'Avg Flesch Gain':<15}",
        "-" * width,
    ])

    source_names = {
        "academic": "Academic Research",
        "healthcare": "Healthcare & Clinical",
        "wikipedia": "Wikipedia Articles",
        "news": "News Journalism",
        "legal": "Legal & Regulatory",
    }

    for st, db in metrics.get("domain_breakdown", {}).items():
        display_name = source_names.get(st, st.capitalize())
        pass_rate_str = f"{db['pass_rate']:.1f}%"
        grade_red_str = f"{db['avg_grade_reduction']:.1f}"
        flesch_gain_str = f"{db['avg_flesch_gain']:+.1f}"
        lines.append(
            f"{display_name:<24} {db['total']:<10} {db['passed']:<10} {pass_rate_str:<14} {grade_red_str:<18} {flesch_gain_str:<15}"
        )

    tot_pass_rate_str = f"{metrics['pass_rate']:.1f}%"
    tot_grade_red_str = f"{metrics['avg_grade_reduction']:.1f}"
    tot_flesch_gain_str = f"{metrics['avg_flesch_gain']:+.1f}"

    lines.extend([
        "-" * width,
        f"{'TOTAL / OVERALL':<24} {metrics['total']:<10} {metrics['passed']:<10} {tot_pass_rate_str:<14} {tot_grade_red_str:<18} {tot_flesch_gain_str:<15}",
        "=" * width,
        f"Overall Pass Rate: {metrics['pass_rate']:.1f}% (Target: >= {TARGET_PASS_RATE}%)",
        f"Average Grade Reduction: {metrics['avg_grade_reduction']:.1f} grades ({metrics['avg_baseline_grade']:.1f} -> {metrics['avg_simplified_grade']:.1f})",
        f"Average Flesch Gain: {metrics['avg_flesch_gain']:+.1f} points ({metrics['avg_baseline_flesch']:.1f} -> {metrics['avg_simplified_flesch']:.1f})",
        f"Semantic Meaning Preservation: {metrics['meaning_preservation_rate']:.1f}% ({metrics['meaning_preserved_count']}/{metrics['total']} paragraphs)",
        f"Target Met (>= {TARGET_PASS_RATE}%): {'YES [PASS]' if metrics['target_met'] else 'NO [FAIL]'}",
        "=" * width,
    ])

    return "\n".join(lines)


def export_csv(results: List[Dict[str, Any]], csv_path: str) -> None:
    """
    Exports benchmark results into a clean CSV format.
    """
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fieldnames = [
        "id",
        "source_type",
        "domain",
        "title",
        "mode",
        "status",
        "passed",
        "baseline_grade",
        "simplified_grade",
        "grade_reduction",
        "baseline_flesch",
        "simplified_flesch",
        "flesch_gain",
        "meaning_preserved",
        "fallback_used",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)


def run_benchmark(
    dataset_path: str = DEFAULT_DATASET,
    mode: str = "rules",
    provider: Optional[str] = None,
    output_path: Optional[str] = DEFAULT_OUTPUT,
    csv_path: Optional[str] = None,
    domain_filter: Optional[str] = None,
    limit: Optional[int] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Orchestrates benchmark evaluation, exports files, prints report,
    and returns metrics data dictionary.
    """
    corpus = load_corpus(dataset_path=dataset_path, domain_filter=domain_filter, limit=limit)
    if not corpus:
        logger.warning("No benchmark paragraphs found matching the specified criteria.")
        empty_metrics = calculate_benchmark_metrics([])
        if mode == "all":
            return {
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "dataset": dataset_path,
                "total_samples": 0,
                "mode": "all",
                "provider": provider or "auto",
                "modes_evaluated": [],
                "summaries": {"rules": empty_metrics},
                "results_by_mode": {"rules": []},
            }
        return {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "dataset": dataset_path,
            "total_samples": 0,
            "mode": mode,
            "provider": provider or ("offline" if mode == "rules" else "auto"),
            "summary": empty_metrics,
            "results": [],
        }

    # Handle 'all' mode: evaluates rules and hybrid (or llm if key available)
    if mode == "all":
        modes_to_run = ["rules"]
        # Detect whether an LLM provider is configured
        prov = provider if provider and provider != "auto" else detect_provider()
        has_llm_key = False
        if prov == "groq" and os.getenv("GROQ_API_KEY"):
            has_llm_key = True
        elif prov == "gemini" and (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            has_llm_key = True
        elif prov == "openai" and os.getenv("OPENAI_API_KEY"):
            has_llm_key = True
        elif prov == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
            has_llm_key = True

        if has_llm_key:
            if check_llm_connectivity(provider=prov, api_key=api_key, model=model):
                modes_to_run.extend(["hybrid", "llm"])
            else:
                print(
                    f"\n[INFO] LLM provider '{prov}' is configured but remote endpoint is unreachable (offline/sandboxed). Running offline rules benchmark."
                )

        all_reports: Dict[str, Any] = {}
        all_results_by_mode: Dict[str, Any] = {}

        for m in modes_to_run:
            m_results = [
                evaluate_paragraph(
                    p,
                    mode=m,
                    provider=prov,
                    api_key=api_key,
                    model=model,
                    client=client,
                )
                for p in corpus
            ]
            m_metrics = calculate_benchmark_metrics(m_results)
            all_reports[m] = m_metrics
            all_results_by_mode[m] = m_results
            print("\n" + format_ascii_report(m_metrics, m_results, mode=m, provider=prov))

        combined_summary = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "dataset": dataset_path,
            "total_samples": len(corpus),
            "mode": "all",
            "provider": prov,
            "modes_evaluated": modes_to_run,
            "summaries": all_reports,
            "results_by_mode": all_results_by_mode,
        }

        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(combined_summary, f, indent=2)

        if csv_path:
            combined_rows = []
            for m in modes_to_run:
                combined_rows.extend(all_results_by_mode.get(m, []))
            export_csv(combined_rows, csv_path)

        return combined_summary

    # Single mode execution
    prov = None if provider == "auto" else provider
    results = [
        evaluate_paragraph(
            p,
            mode=mode,
            provider=prov,
            api_key=api_key,
            model=model,
            client=client,
        )
        for p in corpus
    ]

    metrics = calculate_benchmark_metrics(results)
    report_text = format_ascii_report(metrics, results, mode=mode, provider=prov)
    print("\n" + report_text)

    output_data = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset": dataset_path,
        "total_samples": len(corpus),
        "mode": mode,
        "provider": prov or ("offline" if mode == "rules" else detect_provider()),
        "summary": metrics,
        "results": results,
    }

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2)

    if csv_path:
        export_csv(results, csv_path)

    return output_data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Formula-Calibrated 60-Paragraph Readability Benchmark Harness"
    )
    parser.add_argument(
        "--mode",
        choices=["all", "rules", "llm", "hybrid"],
        default="all",
        help="Evaluation engine mode: 'rules' (offline), 'llm', 'hybrid', or 'all' (default: all)",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "groq", "gemini", "openai", "anthropic"],
        default="auto",
        help="LLM provider for llm/hybrid/all modes (default: auto)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
        help=f"Path to corpus JSON (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
        help=f"Path to output JSON results (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional path to export results as CSV (e.g. benchmark/benchmark_results.csv)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit evaluation to the first N paragraphs (for rapid testing)",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default=None,
        help="Filter paragraphs by domain or source_type (e.g. 'academic', 'healthcare')",
    )
    return parser


def main(argv: Optional[List[str]] = None):
    parser = build_parser()
    args = parser.parse_args(argv)

    result = run_benchmark(
        dataset_path=args.dataset,
        mode=args.mode,
        provider=None if args.provider == "auto" else args.provider,
        output_path=args.output,
        csv_path=args.csv,
        domain_filter=args.domain,
        limit=args.limit,
    )

    # Determine exit code based on pass rate
    if args.mode == "all":
        # Check rule engine pass rate
        rules_metrics = result.get("summaries", {}).get("rules", {})
        target_met = rules_metrics.get("target_met", False)
    else:
        target_met = result.get("summary", {}).get("target_met", False)

    sys.exit(0 if target_met else 1)


if __name__ == "__main__":
    main()
