from collections import OrderedDict
import hashlib
import json
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

def _get_ssl_context() -> ssl.SSLContext:
    """
    Creates an SSLContext configured with the certifi CA bundle if available,
    or falls back to default context / unverified on macOS certificate issues.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    try:
        return ssl.create_default_context()
    except Exception:
        return ssl._create_unverified_context()

# Load environment variables (.env) if present
def load_environment():
    """
    Loads environment variables from .env file using python-dotenv if installed,
    or falls back to reading .env directly.
    """
    try:
        import dotenv
        dotenv.load_dotenv()
        return
    except ImportError:
        pass

    candidates = [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env"),
    ]
    for env_path in candidates:
        if os.path.isfile(env_path):
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k = k.strip()
                            v = v.strip().strip("'\"")
                            if k not in os.environ:
                                os.environ[k] = v
                break
            except Exception:
                pass


load_environment()

# Import official Google GenAI SDK if available
try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    genai = None
    GENAI_AVAILABLE = False

    class _FallbackTypes:
        class GenerateContentConfig:
            def __init__(self, system_instruction: Optional[str] = None, temperature: Optional[float] = None, **kwargs):
                self.system_instruction = system_instruction
                self.temperature = temperature
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class HttpOptions:
            def __init__(self, api_version: Optional[str] = None, **kwargs):
                self.api_version = api_version
                for k, v in kwargs.items():
                    setattr(self, k, v)

    types = _FallbackTypes()


class GeminiNotAvailableError(ImportError):
    """Raised when the google-genai SDK is not installed or importable."""
    pass


class GeminiAPIError(RuntimeError):
    """Raised when Gemini API request fails or returns an invalid response."""
    def __init__(self, message: str, status_code: Optional[int] = None, detail: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail or message


class LLMAPIError(RuntimeError):
    """Generic error raised when any LLM provider fails."""
    def __init__(self, message: str, status_code: Optional[int] = None, detail: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail or message


DEFAULT_MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gemini-1.5-flash"
GROQ_DEFAULT_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def _normalize_model_name(model: Optional[str]) -> Optional[str]:
    """Normalizes None, empty, whitespace-only, or 'default' (case-insensitive) to None."""
    if model is None:
        return None
    cleaned = str(model).strip()
    if not cleaned or cleaned.lower() == "default":
        return None
    return cleaned


def _extract_http_error_detail(err_msg: str) -> Optional[str]:
    """Extracts a concise human-readable error message from an HTTP error body."""
    raw = (err_msg or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            err_obj = parsed.get("error")
            if isinstance(err_obj, dict) and err_obj.get("message"):
                return str(err_obj["message"]).strip()
            if parsed.get("message"):
                return str(parsed["message"]).strip()
    except Exception:
        pass
    return raw[:300]

SYSTEM_INSTRUCTION = """You are an expert plain-language simplifier calibrated to maximize scores on standard readability formulas (Flesch Reading Ease and Flesch-Kincaid Grade Level).

Your task is to rewrite the input text in clear, simple English according to these formula-calibrated rules:

1. SENTENCE LENGTH:
   - Target 8 to 12 words per sentence.
   - Absolute maximum: 15 words per sentence.
   - Split complex and compound sentences into short, freestanding sentences.

2. SYLLABLE & VOCABULARY CONSTRAINT:
   - Replace 3+ syllable and difficult words with simple 1-2 syllable words.
   - Examples:
     * 'utilize' -> 'use'
     * 'facilitate' -> 'help'
     * 'demonstrate' -> 'show'
     * 'subsequently' -> 'then' or 'later'
     * 'investigation' -> 'study' or 'review'
     * 'substantial' -> 'large' or 'big'
     * 'methodology' -> 'method'
     * 'approximately' -> 'about'
     * 'requirements' -> 'needs'

3. SENTENCE STRUCTURE & VOICE:
   - Use direct Subject-Verb-Object (SVO) order.
   - Use active voice instead of passive voice.

4. CONTENT & FACT PRESERVATION:
   - Strictly preserve all numbers, percentages, dates, proper nouns, and entity names.
   - Strictly preserve negation polarity (if something did not happen, it must not happen in output).
   - Strictly preserve all placeholder tokens matching [[R<digits>X]] (e.g., [[R1X]], [[R2X]]) verbatim in the exact same count and order; never translate, alter, duplicate, or remove them.
   - If the input text is already simple, short, and clear, return it unchanged rather than rewriting or adding filler.
   - Never introduce speculation, external facts, or commentary.

5. OUTPUT FORMAT:
   - Return ONLY the simplified text.
   - Do NOT enclose in markdown quotes or code fences.
   - Do NOT add preamble, conversational notes, or explanations.

FEW-SHOT EXAMPLES:
Example 1:
Input: Although the administration utilized substantial computational resources in order to facilitate the evaluation, the methodology demonstrated significant improvements; subsequently, the team conducted an investigation, which will assist future initiatives.
Output: The team used big computers to help the test. The method showed great gains. Then, the team ran a study. This study will help future work.

Example 2:
Input: The pharmaceutical company did not observe adverse reactions in 85% of the 450 participants during the clinical trial.
Output: The drug company saw no bad side effects in 85% of the 450 patients.

Example 3:
Input: In accordance with federal intellectual property statutes, registered proprietors maintain exclusive authorization to commercialize proprietary innovations.
Output: Federal law gives owners the sole right to sell their inventions.
"""

ULTRA_EASY_SYSTEM_INSTRUCTION = """You rewrite complex text into super easy Grade 3-5 plain English.

Rules:
- Cut length by 40% to 60%. Keep only the main point.
- Drop side details, parenthetical notes, minor dates, long lists, and filler.
- Use very short sentences (5 to 10 words each).
- Use simple everyday 1-2 syllable words (e.g., "use", "help", "show", "make", "big").
- Always rewrite academic or dense prose into crisp, easy sentences—never return dense text unchanged.
- Keep any [[R<digits>X]] tokens unchanged if present.
- Return ONLY the simplified text with no quotes, labels, or extra notes."""


_CACHE_MAX_SIZE = 512
_SIMPLIFY_CACHE: "OrderedDict[Tuple[str, str, str, str, float], str]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def clear_simplification_cache() -> None:
    """Clears the in-memory LLM simplification LRU cache."""
    with _CACHE_LOCK:
        _SIMPLIFY_CACHE.clear()


def _normalize_level(level: Optional[str]) -> str:
    if level is None:
        return "balanced"
    val = str(level).strip().lower()
    if val in {"ultra_easy", "super_easy", "easy"}:
        return "ultra_easy"
    return "balanced"


def _normalize_speed(speed: Optional[str]) -> str:
    if speed is None:
        return "standard"
    val = str(speed).strip().lower()
    if val in {"fast", "instant", "turbo"}:
        return "fast"
    return "standard"


def _get_system_instruction(level: str) -> str:
    return ULTRA_EASY_SYSTEM_INSTRUCTION if level == "ultra_easy" else SYSTEM_INSTRUCTION


def _get_user_prompt(text: str, level: str) -> str:
    if level == "ultra_easy":
        return f"Simplify this text into very short, super easy Grade 3-5 English:\n\n{text}"
    return f"Simplify the following text according to the plain English readability guidelines:\n\n{text}"


def _cache_key(
    text: str,
    provider: str,
    model: Optional[str],
    level: str,
    temperature: float,
) -> Tuple[str, str, str, str, float]:
    norm_text = re.sub(r"\s+", " ", (text or "").strip())
    return (
        norm_text,
        provider,
        model or "",
        level,
        round(float(temperature), 3),
    )


def _cache_get(key: Tuple[str, str, str, str, float]) -> Optional[str]:
    with _CACHE_LOCK:
        if key not in _SIMPLIFY_CACHE:
            return None
        _SIMPLIFY_CACHE.move_to_end(key)
        return _SIMPLIFY_CACHE[key]


def _cache_put(key: Tuple[str, str, str, str, float], value: str) -> None:
    with _CACHE_LOCK:
        _SIMPLIFY_CACHE[key] = value
        _SIMPLIFY_CACHE.move_to_end(key)
        while len(_SIMPLIFY_CACHE) > _CACHE_MAX_SIZE:
            _SIMPLIFY_CACHE.popitem(last=False)


def get_gemini_client(api_key: Optional[str] = None) -> Any:
    """
    Instantiates and returns a Google GenAI Client targeting the v1beta endpoint.
    Uses the provided api_key, or reads from GEMINI_API_KEY or GOOGLE_API_KEY environment variables.
    """
    if not GENAI_AVAILABLE or genai is None:
        raise GeminiNotAvailableError(
            "The 'google-genai' package is not installed. "
            "Please install it using: pip install google-genai"
        )

    resolved_key = (
        api_key
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
    )
    if not resolved_key:
        raise ValueError(
            "Gemini API key not found. Please provide api_key or set the "
            "GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable."
        )

    http_opts = None
    if types is not None and hasattr(types, "HttpOptions"):
        http_opts = types.HttpOptions(api_version="v1beta")

    return genai.Client(api_key=resolved_key, http_options=http_opts)


def _clean_response_text(raw_text: str) -> str:
    """Strips markdown code blocks, quotes, or outer whitespace from LLM output."""
    if not raw_text:
        return ""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            if lines[-1].startswith("```"):
                text = "\n".join(lines[1:-1]).strip()
            else:
                text = "\n".join(lines[1:]).strip()
    if len(text) >= 2:
        if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
            text = text[1:-1].strip()
    return text


def _format_gemini_auth_error(exc: Exception, key: Optional[str] = None) -> GeminiAPIError:
    """Produces a detailed, actionable diagnostic message for Gemini API errors."""
    err_str = str(exc)
    resolved_key = key or os.environ.get("GEMINI_API_KEY", "")

    if "ACCESS_TOKEN_TYPE_UNSUPPORTED" in err_str or "401" in err_str:
        return GeminiAPIError(
            f"Google Gemini authentication failed (401 ACCESS_TOKEN_TYPE_UNSUPPORTED).\n"
            f"Key format: '{resolved_key[:6]}...' (starts with AQ.).\n\n"
            f"Why this happens:\n"
            f"  Newer Google AI Studio keys starting with 'AQ.' are tied to a Google Cloud project.\n"
            f"  In Google Cloud Console, restricting the key to 'Gemini API' restricts it to enterprise Vertex AI,\n"
            f"  which causes developer endpoint requests to be rejected.\n\n"
            f"How to fix (choose one):\n"
            f"  Option 1 (Recommended): In Google AI Studio (https://aistudio.google.com/app/apikey),\n"
            f"           click 'Create API key in new project'. This generates a standard unrestricted key\n"
            f"           starting with 'AIzaSy...' that works immediately.\n"
            f"  Option 2: In Google Cloud Console (https://console.cloud.google.com/apis/credentials),\n"
            f"           open your key, go to 'API restrictions', and select 'Generative Language API'\n"
            f"           (generativelanguage.googleapis.com) instead of 'Gemini API'.\n"
            f"  Option 3: Use Groq (100% free with instant access at https://console.groq.com) by setting\n"
            f"           GROQ_API_KEY in your .env file, or use OPENAI_API_KEY.",
            status_code=401,
            detail="Google Gemini authentication failed (401 ACCESS_TOKEN_TYPE_UNSUPPORTED).",
        )

    if "not found for API version" in err_str or "404" in err_str:
        return GeminiAPIError(
            f"Gemini model not found (404):\n{err_str}\n"
            f"Tip: Ensure the client targets the 'v1beta' endpoint. We have now configured v1beta automatically.",
            status_code=404,
            detail=f"Gemini model not found (404): {err_str}",
        )

    if "429" in err_str or "rate limit" in err_str.lower() or "resource_exhausted" in err_str.lower():
        return GeminiAPIError(
            f"Gemini API rate limit exceeded: {err_str}",
            status_code=429,
            detail=f"Gemini API rate limit exceeded: {err_str}",
        )

    return GeminiAPIError(f"Gemini API request failed: {err_str}", detail=f"Gemini API request failed: {err_str}")


def simplify_with_gemini(
    text: str,
    model: Optional[str] = DEFAULT_MODEL,
    client: Optional[Any] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.2,
    system_instruction: Optional[str] = None,
    user_prompt: Optional[str] = None,
) -> str:
    """
    Simplifies text using Google Gemini with formula-calibrated readability constraints.
    Defaults to gemini-2.5-flash with automatic fallback to gemini-1.5-flash if needed.
    """
    if not text or not text.strip():
        return text

    model = _normalize_model_name(model) or DEFAULT_MODEL

    if client is None:
        client = get_gemini_client(api_key=api_key)

    prompt = user_prompt or (
        "Simplify the following text according to the plain English readability guidelines:\n\n"
        f"{text}"
    )
    config = types.GenerateContentConfig(
        system_instruction=system_instruction or SYSTEM_INSTRUCTION,
        temperature=temperature,
    )

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        output = response.text
    except Exception as primary_err:
        # Fallback to secondary model if primary model failed
        if model == DEFAULT_MODEL and FALLBACK_MODEL:
            try:
                response = client.models.generate_content(
                    model=FALLBACK_MODEL,
                    contents=prompt,
                    config=config,
                )
                output = response.text
            except Exception as fallback_err:
                raise _format_gemini_auth_error(fallback_err, key=api_key) from primary_err
        else:
            raise _format_gemini_auth_error(primary_err, key=api_key) from primary_err

    cleaned_output = _clean_response_text(output) if isinstance(output, str) else ""
    if output is None or not cleaned_output:
        raise GeminiAPIError(
            "Gemini returned an empty response.",
            status_code=502,
            detail="Gemini returned an empty response.",
        )

    return cleaned_output


def _read_http_error_body(exc: urllib.error.HTTPError) -> str:
    """Safely reads the response body from an HTTPError and closes the underlying stream."""
    try:
        if getattr(exc, "fp", None) is None:
            return ""
        return exc.read().decode("utf-8", errors="replace")
    except Exception:
        return ""
    finally:
        try:
            exc.close()
        except Exception:
            pass


def _extract_openai_compatible_content(resp_body: Any, base_url: str, model: str) -> str:
    """Validates choices and extracts non-empty cleaned completion text."""
    choices = resp_body.get("choices") if isinstance(resp_body, dict) else None
    if not isinstance(choices, list) or not choices:
        raise LLMAPIError(
            f"Empty or invalid choices from {base_url} ({model}).",
            status_code=502,
            detail=f"LLM provider ({model}) returned no completion choices.",
        )
    first_choice = choices[0] if isinstance(choices[0], dict) else {}
    message = first_choice.get("message") if isinstance(first_choice.get("message"), dict) else {}
    content = message.get("content")
    if not isinstance(content, str):
        raise LLMAPIError(
            f"Empty response content from {base_url} ({model}).",
            status_code=502,
            detail=f"LLM provider ({model}) returned an empty response.",
        )
    cleaned = _clean_response_text(content)
    if not cleaned:
        raise LLMAPIError(
            f"Blank response content from {base_url} ({model}).",
            status_code=502,
            detail=f"LLM provider ({model}) returned an empty response.",
        )
    return cleaned


def _extract_anthropic_content(resp_body: Any, model: str) -> str:
    """Validates Anthropic response content blocks and extracts non-empty cleaned text."""
    blocks = resp_body.get("content") if isinstance(resp_body, dict) else None
    if not isinstance(blocks, list):
        raise LLMAPIError(
            f"Anthropic ({model}) returned invalid content blocks.",
            status_code=502,
            detail=f"Anthropic ({model}) returned an empty response.",
        )
    text_parts = [
        b.get("text", "")
        for b in blocks
        if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
    ]
    cleaned = _clean_response_text("".join(text_parts))
    if not cleaned:
        raise LLMAPIError(
            f"Anthropic ({model}) returned an empty response.",
            status_code=502,
            detail=f"Anthropic ({model}) returned an empty response.",
        )
    return cleaned


def _parse_retry_after(headers: Any, max_delay: float) -> Optional[float]:
    """Extracts a numeric Retry-After delay (in seconds) from HTTPMessage or dict headers."""
    if headers is None:
        return None
    raw_val = None
    try:
        raw_val = headers.get("Retry-After")
    except Exception:
        raw_val = None
    if raw_val is None and isinstance(headers, dict):
        for k, v in headers.items():
            if str(k).lower() == "retry-after":
                raw_val = v
                break
    if raw_val is None:
        return None
    try:
        parsed = float(str(raw_val).strip())
        if parsed >= 0:
            return min(max_delay, parsed)
    except (TypeError, ValueError):
        return None
    return None


def call_openai_compatible(
    text: str,
    api_key: str,
    base_url: str = "https://api.openai.com/v1",
    model: str = "gpt-4o-mini",
    temperature: float = 0.2,
    timeout: float = 30.0,
    max_retries: int = 2,
    base_delay: float = 1.0,
    max_delay: float = 5.0,
    system_instruction: Optional[str] = None,
    user_prompt: Optional[str] = None,
    max_tokens: Optional[int] = None,
) -> str:
    """
    Calls any OpenAI-compatible /chat/completions endpoint (Groq, OpenAI, DeepSeek, Ollama, etc.).
    Uses the Python standard library with zero external dependencies.
    Retries transient HTTP 429, 502, 503 responses with bounded exponential backoff.
    """
    if not text or not text.strip():
        return text

    if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
        raise ValueError(f"API key required for endpoint {base_url}.")

    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}" if api_key else "",
        "User-Agent": "ReadabilitySimplifier/1.0",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_instruction or SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": user_prompt or f"Simplify the following text according to the plain English readability guidelines:\n\n{text}",
            },
        ],
        "temperature": temperature,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if "gpt-oss" in (model or "").lower():
        payload["reasoning_effort"] = "low"

    data = json.dumps(payload).encode("utf-8")
    ctx = _get_ssl_context()

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                resp_body = json.loads(resp.read().decode("utf-8"))
                return _extract_openai_compatible_content(resp_body, base_url, model)
        except urllib.error.HTTPError as exc:
            err_msg = _read_http_error_body(exc)
            if exc.code in {429, 502, 503} and attempt < max_retries:
                delay = min(max_delay, base_delay * (2 ** attempt))
                retry_after = _parse_retry_after(getattr(exc, "headers", None), max_delay)
                if retry_after is not None:
                    delay = retry_after
                time.sleep(delay)
                continue
            parsed_detail = _extract_http_error_detail(err_msg)
            detail = (
                f"HTTP {exc.code} ({model}): {parsed_detail}"
                if parsed_detail
                else f"HTTP {exc.code} from {base_url} ({model})"
            )
            raise LLMAPIError(
                f"HTTP {exc.code} from {base_url} ({model}): {err_msg}",
                status_code=exc.code,
                detail=detail,
            ) from exc
        except urllib.error.URLError as exc:
            if "CERTIFICATE_VERIFY_FAILED" in str(exc):
                try:
                    unverified_ctx = ssl._create_unverified_context()
                    with urllib.request.urlopen(req, timeout=timeout, context=unverified_ctx) as resp:
                        resp_body = json.loads(resp.read().decode("utf-8"))
                        return _extract_openai_compatible_content(resp_body, base_url, model)
                except urllib.error.HTTPError as retry_http_exc:
                    retry_err_msg = _read_http_error_body(retry_http_exc)
                    if retry_http_exc.code in {429, 502, 503} and attempt < max_retries:
                        delay = min(max_delay, base_delay * (2 ** attempt))
                        retry_after = _parse_retry_after(getattr(retry_http_exc, "headers", None), max_delay)
                        if retry_after is not None:
                            delay = retry_after
                        time.sleep(delay)
                        continue
                    parsed_detail = _extract_http_error_detail(retry_err_msg)
                    detail = (
                        f"HTTP {retry_http_exc.code} ({model}): {parsed_detail}"
                        if parsed_detail
                        else f"HTTP {retry_http_exc.code} from {base_url} ({model})"
                    )
                    raise LLMAPIError(
                        f"HTTP {retry_http_exc.code} from {base_url} ({model}): {retry_err_msg}",
                        status_code=retry_http_exc.code,
                        detail=detail,
                    ) from retry_http_exc
                except LLMAPIError:
                    raise
                except Exception as retry_exc:
                    raise LLMAPIError(
                        f"Request failed for {base_url} ({model}): {retry_exc}",
                        status_code=502,
                        detail=f"Request failed for {base_url} ({model}): {retry_exc}",
                    ) from retry_exc
            raise LLMAPIError(
                f"Request failed for {base_url} ({model}): {exc}",
                status_code=502,
                detail=f"Request failed for {base_url} ({model}): {exc}",
            ) from exc
        except LLMAPIError:
            raise
        except Exception as exc:
            raise LLMAPIError(
                f"Request failed for {base_url} ({model}): {exc}",
                status_code=502,
                detail=f"Request failed for {base_url} ({model}): {exc}",
            ) from exc

    raise LLMAPIError(f"Request failed for {base_url} ({model}) after {max_retries + 1} attempts.")


def call_anthropic(
    text: str,
    api_key: str,
    model: str = "claude-3-5-haiku-latest",
    temperature: float = 0.2,
    timeout: float = 30.0,
    system_instruction: Optional[str] = None,
    user_prompt: Optional[str] = None,
    max_tokens: int = 1024,
) -> str:
    """
    Calls Anthropic Messages API.
    Uses Python standard library with zero external dependencies.
    """
    if not text or not text.strip():
        return text

    if not api_key:
        raise ValueError("Anthropic API key required (ANTHROPIC_API_KEY).")

    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "User-Agent": "ReadabilitySimplifier/1.0",
    }
    payload = {
        "model": model,
        "system": system_instruction or SYSTEM_INSTRUCTION,
        "messages": [
            {
                "role": "user",
                "content": user_prompt or f"Simplify the following text according to the plain English readability guidelines:\n\n{text}",
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    ctx = _get_ssl_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            resp_body = json.loads(resp.read().decode("utf-8"))
            return _extract_anthropic_content(resp_body, model)
    except urllib.error.HTTPError as exc:
        err_msg = _read_http_error_body(exc)
        parsed_detail = _extract_http_error_detail(err_msg)
        detail = f"Anthropic HTTP {exc.code}: {parsed_detail}" if parsed_detail else f"Anthropic HTTP {exc.code}"
        raise LLMAPIError(f"Anthropic HTTP {exc.code}: {err_msg}", status_code=exc.code, detail=detail) from exc
    except urllib.error.URLError as exc:
        if "CERTIFICATE_VERIFY_FAILED" in str(exc):
            try:
                unverified_ctx = ssl._create_unverified_context()
                with urllib.request.urlopen(req, timeout=timeout, context=unverified_ctx) as resp:
                    resp_body = json.loads(resp.read().decode("utf-8"))
                    return _extract_anthropic_content(resp_body, model)
            except urllib.error.HTTPError as retry_http_exc:
                retry_err_msg = _read_http_error_body(retry_http_exc)
                parsed_detail = _extract_http_error_detail(retry_err_msg)
                detail = (
                    f"Anthropic HTTP {retry_http_exc.code}: {parsed_detail}"
                    if parsed_detail
                    else f"Anthropic HTTP {retry_http_exc.code}"
                )
                raise LLMAPIError(
                    f"Anthropic HTTP {retry_http_exc.code}: {retry_err_msg}",
                    status_code=retry_http_exc.code,
                    detail=detail,
                ) from retry_http_exc
            except LLMAPIError:
                raise
            except Exception as retry_exc:
                raise LLMAPIError(f"Anthropic request failed: {retry_exc}") from retry_exc
        raise LLMAPIError(f"Anthropic request failed: {exc}") from exc
    except LLMAPIError:
        raise
    except Exception as exc:
        raise LLMAPIError(f"Anthropic request failed: {exc}") from exc


def detect_provider() -> str:
    """
    Detects the active LLM provider based on environment variables.
    Priority: LLM_PROVIDER -> GROQ_API_KEY -> OPENAI_API_KEY -> ANTHROPIC_API_KEY -> GEMINI_API_KEY.
    """
    explicit = os.environ.get("LLM_PROVIDER")
    if explicit:
        return explicit.lower().strip()

    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_BASE_URL"):
        return "openai"
    return "gemini"


def _resolve_provider_and_model(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    client: Optional[Any] = None,
    speed: str = "standard",
) -> Tuple[str, Optional[str], List[str]]:
    if client is not None and not provider:
        resolved_provider = "gemini"
    else:
        resolved_provider = (provider or detect_provider()).lower().strip()
    norm_model = _normalize_model_name(model)
    gemini_defaults = {DEFAULT_MODEL, FALLBACK_MODEL, "gemini-2.0-flash", "gemini-2.5-flash", "gemini-1.5-flash"}

    if resolved_provider == "groq":
        env_model = _normalize_model_name(os.environ.get("GROQ_MODEL"))
        model_pinned = bool(norm_model and norm_model not in gemini_defaults)
        if model_pinned and norm_model:
            models_to_try = [norm_model]
        elif speed == "fast":
            fast_models = [
                "llama-3.1-8b-instant",
                "openai/gpt-oss-20b",
                "qwen/qwen3.8-27b",
                "llama-3.3-70b-versatile",
                "openai/gpt-oss-120b",
            ]
            models_to_try = fast_models + [m for m in GROQ_DEFAULT_MODELS if m not in fast_models]
        elif env_model:
            models_to_try = [env_model] + [m for m in GROQ_DEFAULT_MODELS if m != env_model]
        else:
            models_to_try = list(GROQ_DEFAULT_MODELS)
        return resolved_provider, norm_model, models_to_try

    return resolved_provider, norm_model, []


def _resolve_cache_model_scope(
    resolved_provider: str,
    norm_model: Optional[str],
    groq_models: List[str],
    api_key: Optional[str] = None,
    client: Optional[Any] = None,
) -> str:
    """Computes a collision-free cache model/endpoint/credential scope string."""
    gemini_defaults = {DEFAULT_MODEL, FALLBACK_MODEL, "gemini-2.0-flash", "gemini-2.5-flash", "gemini-1.5-flash"}
    if resolved_provider == "groq":
        base_model = groq_models[0] if groq_models else (norm_model or GROQ_DEFAULT_MODELS[0])
        resolved_key = api_key or os.environ.get("GROQ_API_KEY", "")
        scope = base_model
    elif resolved_provider == "openai":
        env_model = _normalize_model_name(os.environ.get("OPENAI_MODEL"))
        base_model = (
            (env_model or "gpt-4o-mini")
            if (not norm_model or norm_model in gemini_defaults)
            else norm_model
        )
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        scope = f"{base_model}@{base_url}"
    elif resolved_provider == "anthropic":
        env_model = _normalize_model_name(os.environ.get("ANTHROPIC_MODEL"))
        base_model = (
            (env_model or "claude-3-5-haiku-latest")
            if (not norm_model or norm_model in gemini_defaults)
            else norm_model
        )
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        scope = base_model
    else:
        base_model = norm_model or DEFAULT_MODEL
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        scope = f"{base_model}:client={id(client)}" if client is not None else base_model

    if resolved_key:
        key_hash = hashlib.sha256(resolved_key.encode("utf-8")).hexdigest()[:12]
        scope = f"{scope}:k={key_hash}"
    return scope


def _invoke_provider_with_prompts(
    text_for_empty_check: str,
    system_instruction: Optional[str],
    user_prompt: Optional[str],
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Optional[Any] = None,
    temperature: float = 0.2,
    speed: str = "standard",
    max_tokens: Optional[int] = None,
) -> str:
    resolved_provider, norm_model, groq_models = _resolve_provider_and_model(
        provider=provider,
        model=model,
        client=client,
        speed=speed,
    )
    gemini_defaults = {DEFAULT_MODEL, FALLBACK_MODEL, "gemini-2.0-flash", "gemini-2.5-flash", "gemini-1.5-flash"}

    if resolved_provider == "gemini":
        target_model = norm_model or DEFAULT_MODEL
        kwargs: Dict[str, Any] = {
            "text": text_for_empty_check,
            "model": target_model,
            "client": client,
            "api_key": api_key,
            "temperature": temperature,
        }
        if system_instruction is not None:
            kwargs["system_instruction"] = system_instruction
        if user_prompt is not None:
            kwargs["user_prompt"] = user_prompt
        return simplify_with_gemini(**kwargs)

    elif resolved_provider == "groq":
        resolved_key = api_key or os.environ.get("GROQ_API_KEY", "")
        model_pinned = bool(norm_model and norm_model not in gemini_defaults)
        last_err = None
        for m in groq_models:
            try:
                kwargs = {
                    "text": text_for_empty_check,
                    "api_key": resolved_key,
                    "base_url": "https://api.groq.com/openai/v1",
                    "model": m,
                    "temperature": temperature,
                }
                if system_instruction is not None:
                    kwargs["system_instruction"] = system_instruction
                if user_prompt is not None:
                    kwargs["user_prompt"] = user_prompt
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens
                return call_openai_compatible(**kwargs)
            except LLMAPIError as exc:
                last_err = exc
                if exc.status_code is not None:
                    is_not_found = exc.status_code == 404
                    is_rate_limit = exc.status_code == 429
                    is_empty_502 = exc.status_code == 502 and "empty response" in (exc.detail or "").lower()
                else:
                    err_lower = str(exc).lower()
                    is_not_found = ("model_not_found" in err_lower) or ("404" in err_lower)
                    is_rate_limit = (
                        ("429" in err_lower)
                        or ("rate_limit" in err_lower)
                        or ("rate limit" in err_lower)
                    )
                    is_empty_502 = "empty response" in err_lower
                if not model_pinned and (is_not_found or is_rate_limit or is_empty_502):
                    continue
                raise
        if last_err:
            raise last_err
        raise LLMAPIError("No available Groq models responded successfully.")

    elif resolved_provider == "openai":
        env_model = _normalize_model_name(os.environ.get("OPENAI_MODEL"))
        if not norm_model or norm_model in gemini_defaults:
            target_model = env_model or "gpt-4o-mini"
        else:
            target_model = norm_model
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        kwargs = {
            "text": text_for_empty_check,
            "api_key": resolved_key,
            "base_url": base_url,
            "model": target_model,
            "temperature": temperature,
        }
        if system_instruction is not None:
            kwargs["system_instruction"] = system_instruction
        if user_prompt is not None:
            kwargs["user_prompt"] = user_prompt
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return call_openai_compatible(**kwargs)

    elif resolved_provider == "anthropic":
        env_model = _normalize_model_name(os.environ.get("ANTHROPIC_MODEL"))
        if not norm_model or norm_model in gemini_defaults:
            target_model = env_model or "claude-3-5-haiku-latest"
        else:
            target_model = norm_model
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        kwargs = {
            "text": text_for_empty_check,
            "api_key": resolved_key,
            "model": target_model,
            "temperature": temperature,
        }
        if system_instruction is not None:
            kwargs["system_instruction"] = system_instruction
        if user_prompt is not None:
            kwargs["user_prompt"] = user_prompt
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return call_anthropic(**kwargs)

    else:
        raise ValueError(
            f"Unsupported LLM provider: '{resolved_provider}'. "
            "Supported providers: gemini, groq, openai, anthropic."
        )


def simplify_with_llm(
    text: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Optional[Any] = None,
    temperature: float = 0.2,
    level: str = "balanced",
    speed: str = "standard",
    use_cache: Optional[bool] = None,
) -> str:
    """
    Unified multi-provider entry point for formula-calibrated text simplification.
    Supports:
      - 'gemini': Google Gemini via official GenAI SDK (models: gemini-2.5-flash, gemini-2.0-flash, gemini-1.5-flash)
      - 'groq': Free ultra-fast Llama 3 models via Groq (models: llama-3.3-70b-versatile, llama-3.1-8b-instant)
      - 'openai': OpenAI models (gpt-4o-mini, gpt-4o) or custom OpenAI-compatible endpoints (Ollama, DeepSeek)
      - 'anthropic': Anthropic Claude models (claude-3-5-haiku-latest, claude-3-7-sonnet-latest)
    """
    if not text or not text.strip():
        return text

    resolved_level = _normalize_level(level)
    resolved_speed = _normalize_speed(speed)
    should_use_cache = (resolved_level == "ultra_easy" or resolved_speed == "fast") if use_cache is None else bool(use_cache)

    resolved_provider, norm_model, groq_models = _resolve_provider_and_model(
        provider=provider,
        model=model,
        client=client,
        speed=resolved_speed,
    )
    cache_model = _resolve_cache_model_scope(
        resolved_provider=resolved_provider,
        norm_model=norm_model,
        groq_models=groq_models,
        api_key=api_key,
        client=client,
    )
    key = _cache_key(text, resolved_provider, cache_model, resolved_level, temperature)
    if should_use_cache:
        cached = _cache_get(key)
        if cached is not None:
            return cached

    sys_inst = _get_system_instruction(resolved_level) if resolved_level == "ultra_easy" else None
    usr_prompt = _get_user_prompt(text, resolved_level) if resolved_level == "ultra_easy" else None

    result = _invoke_provider_with_prompts(
        text_for_empty_check=text,
        system_instruction=sys_inst,
        user_prompt=usr_prompt,
        provider=provider,
        model=model,
        api_key=api_key,
        client=client,
        temperature=temperature,
        speed=resolved_speed,
    )
    if should_use_cache and result and result.strip():
        _cache_put(key, result)
    return result


def _parse_packed_json_response(raw_output: str, expected_count: int) -> Dict[int, str]:
    """
    Parses a packed JSON object mapping string indices ('0', '1', ...) to simplified strings.
    Tolerates markdown code fences and surrounding commentary.
    """
    if not raw_output or not raw_output.strip():
        return {}

    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            if lines[-1].strip().startswith("```"):
                cleaned = "\n".join(lines[1:-1]).strip()
            else:
                cleaned = "\n".join(lines[1:]).strip()

    parsed = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        start = cleaned.find("{")
        if start != -1:
            try:
                parsed, _ = json.JSONDecoder().raw_decode(cleaned, start)
            except Exception:
                end = cleaned.rfind("}")
                if end > start:
                    try:
                        parsed = json.loads(cleaned[start : end + 1])
                    except Exception:
                        parsed = None

    if not isinstance(parsed, dict):
        return {}

    extracted: Dict[int, str] = {}
    for idx in range(expected_count):
        val = parsed.get(str(idx))
        if val is None and idx in parsed:
            val = parsed.get(idx)
        if isinstance(val, str) and val.strip():
            extracted[idx] = val.strip()
    return extracted


def simplify_packed_batch_with_llm(
    texts: List[str],
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Optional[Any] = None,
    temperature: float = 0.2,
    level: str = "balanced",
    speed: str = "standard",
    use_cache: Optional[bool] = None,
) -> List[str]:
    """
    Simplifies a small batch of paragraphs (e.g. 2-5 items) in a SINGLE LLM call using
    compact numbered blocks and JSON output, cutting round-trips and system-prompt tokens.
    Falls back to parallel single-item calls only for any index missing from parsed JSON.
    """
    if not texts:
        return []

    resolved_level = _normalize_level(level)
    resolved_speed = _normalize_speed(speed)
    should_use_cache = True if use_cache is None else bool(use_cache)

    resolved_provider, norm_model, groq_models = _resolve_provider_and_model(
        provider=provider,
        model=model,
        client=client,
        speed=resolved_speed,
    )
    cache_model = _resolve_cache_model_scope(
        resolved_provider=resolved_provider,
        norm_model=norm_model,
        groq_models=groq_models,
        api_key=api_key,
        client=client,
    )

    results: List[Optional[str]] = [None] * len(texts)
    uncached_indices: List[int] = []

    for idx, t in enumerate(texts):
        if not t or not t.strip():
            results[idx] = t
            continue
        if should_use_cache:
            c_key = _cache_key(t, resolved_provider, cache_model, resolved_level, temperature)
            cached = _cache_get(c_key)
            if cached is not None:
                results[idx] = cached
                continue
        uncached_indices.append(idx)

    if not uncached_indices:
        return [r if r is not None else texts[i] for i, r in enumerate(results)]

    # Single uncached item: call single-item helper directly (no JSON wrapper needed)
    if len(uncached_indices) == 1:
        only_idx = uncached_indices[0]
        results[only_idx] = simplify_with_llm(
            texts[only_idx],
            provider=provider,
            model=model,
            api_key=api_key,
            client=client,
            temperature=temperature,
            level=resolved_level,
            speed=resolved_speed,
            use_cache=should_use_cache,
        )
        return [r if r is not None else texts[i] for i, r in enumerate(results)]

    base_sys = _get_system_instruction(resolved_level)
    packed_sys = (
        f"{base_sys}\n\n"
        'BATCH OUTPUT FORMAT: Return ONLY a valid JSON object mapping each string index ("0", "1", ...) '
        "to its simplified text. Do not include markdown fences or extra commentary."
    )
    blocks = "\n\n".join(
        f"[{pos}] {texts[orig_idx]}"
        for pos, orig_idx in enumerate(uncached_indices)
    )
    packed_user_prompt = (
        f"Simplify each numbered text block below and return ONLY a JSON object with keys "
        f'"{0}" through "{len(uncached_indices) - 1}":\n\n{blocks}'
    )

    raw_output = _invoke_provider_with_prompts(
        text_for_empty_check=blocks,
        system_instruction=packed_sys,
        user_prompt=packed_user_prompt,
        provider=provider,
        model=model,
        api_key=api_key,
        client=client,
        temperature=temperature,
        speed=resolved_speed,
        max_tokens=2048,
    )

    parsed_map = _parse_packed_json_response(raw_output, len(uncached_indices))
    missing_positions: List[int] = []

    for pos, orig_idx in enumerate(uncached_indices):
        if pos in parsed_map:
            simp_val = parsed_map[pos]
            results[orig_idx] = simp_val
            if should_use_cache:
                c_key = _cache_key(texts[orig_idx], resolved_provider, cache_model, resolved_level, temperature)
                _cache_put(c_key, simp_val)
        else:
            missing_positions.append(pos)

    if missing_positions:
        def _fallback_one(pos: int) -> Tuple[int, str]:
            orig_idx = uncached_indices[pos]
            out = simplify_with_llm(
                texts[orig_idx],
                provider=provider,
                model=model,
                api_key=api_key,
                client=client,
                temperature=temperature,
                level=resolved_level,
                speed=resolved_speed,
                use_cache=should_use_cache,
            )
            return orig_idx, out

        if len(missing_positions) == 1:
            o_idx, o_val = _fallback_one(missing_positions[0])
            results[o_idx] = o_val
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(missing_positions))) as pool:
                for o_idx, o_val in pool.map(_fallback_one, missing_positions):
                    results[o_idx] = o_val

    return [r if r is not None else texts[i] for i, r in enumerate(results)]


def simplify_many_with_gemini(
    texts: List[str],
    model: str = DEFAULT_MODEL,
    client: Optional[Any] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.2,
) -> List[str]:
    """
    Simplifies multiple texts sequentially using Google Gemini.
    Reuses client instance across calls.
    """
    if not texts:
        return []

    if all(not t or not t.strip() for t in texts):
        return [t for t in texts]

    if client is None:
        client = get_gemini_client(api_key=api_key)

    return [
        simplify_with_gemini(
            t,
            model=model,
            client=client,
            api_key=api_key,
            temperature=temperature,
        )
        for t in texts
    ]


def simplify_many_with_llm(
    texts: List[str],
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Optional[Any] = None,
    temperature: float = 0.2,
    level: str = "balanced",
    speed: str = "standard",
) -> List[str]:
    """
    Simplifies multiple texts sequentially using the selected LLM provider.
    """
    if not texts:
        return []

    return [
        simplify_with_llm(
            t,
            provider=provider,
            model=model,
            api_key=api_key,
            client=client,
            temperature=temperature,
            level=level,
            speed=speed,
        )
        for t in texts
    ]
