"""
tests/test_e2e_webpage_ai.py

End-to-End Integration Test Suite for Readable AI-First Simplification.
Tests the FastAPI backend, hybrid engine, and Chrome extension end-to-end.

Structure (75 tests total):
  - Tier 1 (30 tests): T1-F1-01 .. T1-F6-05 (5 isolated happy paths per feature F1..F6)
  - Tier 2 (30 tests): T2-F1-01 .. T2-F6-05 (5 boundary/corner/negative cases per F1..F6)
  - Tier 3 (10 tests): T3-01 .. T3-10 (pairwise cross-feature combinations)
  - Tier 4 (5 tests):  T4-01 .. T4-05 (real-world webpage scenarios + guarded live Groq E2E)

Run offline suite (74 active, T4-05 skipped):
  PYTHONPATH=code/python:. .venv/bin/python -m unittest tests/test_e2e_webpage_ai.py -v

Run including live Groq E2E:
  RUN_LIVE_GROQ_E2E=1 PYTHONPATH=code/python:. .venv/bin/python -m unittest tests/test_e2e_webpage_ai.py -v
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import http.server
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

# Ensure code/python is importable for TestClient-based Groq transport probes
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CODE_DIR = os.path.join(_ROOT_DIR, "code", "python")
_CHROME_DIR = os.path.join(_ROOT_DIR, "chrome-extension")
_VENV_UVICORN = os.path.join(_ROOT_DIR, ".venv", "bin", "uvicorn")
_VENV_PYTHON = os.path.join(_ROOT_DIR, ".venv", "bin", "python")

if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from fastapi.testclient import TestClient  # noqa: E402
from api import app  # noqa: E402


# ---------------------------------------------------------------------------
# Calibrated Opaque-Box Fixtures (verified against FK grade & word_mod_ratio)
# ---------------------------------------------------------------------------

COMPLEX_PROSE_A = (
    "Although the administrative committee utilized substantial computational resources "
    "in order to facilitate a comprehensive evaluation, the methodology demonstrated "
    "significant performance improvements across distributed regional infrastructure."
)
SIMPLE_PROSE_A = (
    "The team used big computers to help run a full test. "
    "The method worked much better across local systems."
)

COMPLEX_PROSE_B = (
    "In accordance with municipal regulatory frameworks, certified engineering "
    "organizations must implement comprehensive verification procedures prior to "
    "authorizing substantial infrastructure modifications across metropolitan districts."
)
SIMPLE_PROSE_B = (
    "Under city rules, trained engineering teams must run full safety checks "
    "before approving big system changes across city areas."
)

ALREADY_SIMPLE_1 = "The cat sat on the mat. It was a sunny day."
ALREADY_SIMPLE_2 = (
    "The small dog ran down the path today. "
    "Kids played near the old oak tree in the park."
)
ALREADY_SIMPLE_3 = (
    "The bus came on time this morning. "
    "Everyone got a seat near the front door before rain fell."
)

# Sentence split with wmr >= 0.08 AND FK grade drop ~1.14 (< 1.5)
TRIVIAL_SPLIT_ORIG = (
    "The local council met at noon to talk. "
    "They read the plan and signed the form on Tuesday."
)
TRIVIAL_SPLIT_SIMP = (
    "The local council met at noon to talk. "
    "They read the plan. Then they signed the form on Tuesday."
)

# Punctuation split with high FK drop (~9.06) but tiny word_mod_ratio (~0.0217 < 0.08)
HIGH_DROP_TINY_WMR_ORIG = (
    "The regional committee met in the main hall on Tuesday morning to review the annual plan "
    "with all department heads from the local office, and the group talked through every item "
    "on the list before noon so the staff could start work right away on Monday."
)
HIGH_DROP_TINY_WMR_SIMP = (
    "The regional committee met in the main hall on Tuesday morning to review the annual plan "
    "with all department heads from the local office. The group talked through every item "
    "on the list before noon so the staff could start work right away on Monday."
)

# ~46 words for single-word micro-edit filter in noticeable sensitivity
PARA_60W_ORIG = (
    "The local school board plans to purchase new books for the library this spring so every student "
    "can read fresh stories after class. Teachers also hope to add quiet study tables near the front "
    "windows where small groups can meet to finish homework and share notes before the bus arrives."
)
PARA_60W_MICRO = PARA_60W_ORIG.replace("purchase", "buy")

# ~40 words for subtle sensitivity single-word edit
PARA_40W_ORIG = (
    "The neighborhood clinic plans to purchase fresh medical supplies this week so local nurses "
    "can help patients faster. Families often visit early in the morning before work to pick up "
    "routine test forms and speak with doctors."
)
PARA_40W_MICRO = PARA_40W_ORIG.replace("purchase", "buy")

# DOM token fixtures
DOM_TOKEN_COMPLEX = (
    "The engineering personnel utilized [[R1X]] in order to facilitate comprehensive "
    "evaluation of [[R2X]] across distributed operational environments."
)
DOM_TOKEN_SIMPLE = (
    "The skilled engineers used [[R1X]] to help test [[R2X]] across local systems."
)
DOM_TOKEN_MICRO = (
    "The engineering personnel used [[R1X]] in order to facilitate comprehensive "
    "evaluation of [[R2X]] across distributed operational environments."
)

# Calibrated 3-token fixture: without [[R1X]]/[[R2X]]/[[R3X]] neutralization, raw FK drops >= 1.5
# (1.61 -> -0.67, drop 2.28, wmr 0.6471 >= 0.08, spaCy sents=2) triggering aggressive=True;
# WITH api._readability_for_significance neutralization, norm FK does not drop (3.69 -> 3.76,
# drop -0.07 < 1.5, spaCy sents=1) so aggressive correctly stays False / unchanged.
DOM_3TOK_ORIG = "The new clerk examined [[R1X]] at the main front counter. [[R2X]] and [[R3X]] stayed in the file."
DOM_3TOK_MICRO = "The clerk checked [[R1X]], [[R2X]], and [[R3X]] there."

# ~40 words with DOM tokens for noticeable micro-edit filtering (FK drop ~0.30 < 0.8, ease gain ~2.17 < 5.0, wmr < 0.08)
DOM_45W_ORIG = (
    "The local council confirmed that residents may purchase library passes on Monday morning for [[R1X]] "
    "across the municipal district. Staff members prepared reading rooms and updated [[R2X]] guides "
    "before visitors arrived from nearby towns to attend the seasonal opening."
)
DOM_45W_MICRO = DOM_45W_ORIG.replace("purchase", "buy")

# Wikipedia test-page.html masked paragraphs & plain-English simplifications
WIKI_1_MASKED = (
    "Photovoltaic solar energy systems utilize substantial semiconductor assemblies in order to facilitate the "
    "direct conversion of incident solar radiation into electrical current; subsequently, the methodology demonstrates "
    "exponential technological expansion across modern electrical generation facilities. Prior to the installation of "
    "grid-connected arrays, specialized engineers evaluate whether [[R1X]] and [[R2X]] can sustain operational "
    "stability under fluctuating ambient conditions.[[R3X]]"
)
WIKI_1_SIMP = (
    "Solar panels use large silicon parts to turn sunlight straight into power. "
    "This method is growing very fast in modern power plants. "
    "Before setting up grid arrays, engineers check if [[R1X]] and [[R2X]] can stay steady in changing weather.[[R3X]]"
)

WIKI_2_MASKED = (
    "Although manufacturing corporations formulated numerous experimental chemical processes in order to ascertain "
    "photovoltaic conversion efficiency, early crystalline prototypes demonstrated insufficient thermodynamic endurance during "
    "extended thermal cycling. Consequently, municipal regulatory authorities established [[R1X]] prior to authorizing the "
    "widespread interconnection of residential rooftop installations with the [[R2X]].[[R3X]]"
)
WIKI_2_SIMP = (
    "Factories tested many new chemical methods to check solar power output, yet early crystal panels broke down during "
    "long heat cycles. So city rule makers set [[R1X]] before letting home roof panels connect to the [[R2X]].[[R3X]]"
)

WIKI_3_MASKED = (
    "In the event that an inverter installation encounters unanticipated voltage anomalies, the monitoring subsystem "
    "is programmed to terminate grid synchronisation subsequent to providing automated telemetry to regional utility operators. "
    "Furthermore, certified installers acknowledge that [[R1X]] stored under standard protocols shall remain safeguarded "
    "pursuant to established statutory regulations.[[R2X]]"
)
WIKI_3_SIMP = (
    "If a power inverter hits sudden voltage shifts, the monitor shuts off the grid link after sending alerts to local power crews. "
    "Also, trained installers agree that [[R1X]] kept under normal rules will stay safe under state laws.[[R2X]]"
)

WIKI_SPAN_MASKED = (
    "Solar energy generation requires comprehensive evaluation of meteorological conditions in order to ascertain whether "
    "photovoltaic installations maintain consistent electrical generation across seasonal fluctuations. Furthermore, regional "
    "grid operators must implement robust transmission safeguards prior to authorizing substantial industrial interconnection agreements."
)
WIKI_SPAN_SIMP = (
    "Solar power needs a careful look at local weather to see if panels keep steady power across all seasons. "
    "Also, local grid teams must put strong safety steps in place before approving big factory power links."
)

STD_1_MASKED = (
    "The engineering department utilized substantial computational resources in order to facilitate the evaluation of the "
    "distributed system; subsequently, the methodology demonstrated significant performance improvements across all network nodes. "
    "Prior to the implementation of the new consensus protocol, investigators examined whether [[R1X]] and [[R2X]] could "
    "maintain data consistency under adverse partitioned network conditions."
)
STD_1_SIMP = (
    "The engineering team used big computers to test the shared system. The method then ran much faster across all nodes. "
    "Before using the new agreement rule, researchers checked if [[R1X]] and [[R2X]] could keep data safe when the network split."
)

STD_2_MASKED = (
    "Although pharmaceutical investigators conducted numerous randomized clinical trials in order to ascertain therapeutic "
    "efficacy, the preliminary findings demonstrated insufficient statistical significance across the primary cohort. "
    "Consequently, medical professionals formulated [[R1X]] prior to authorizing the widespread administration of the "
    "experimental intervention at [[R2X]]."
)
STD_2_SIMP = (
    "Medical researchers ran many drug tests to see how well the treatment worked, yet early results lacked strong proof in the "
    "main group. So doctors wrote [[R1X]] before letting the new treatment be used at [[R2X]]."
)


# ---------------------------------------------------------------------------
# Local OpenAI-Compatible Mock Server & Live Uvicorn Subprocess Harness
# ---------------------------------------------------------------------------

def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


class MockOpenAIState:
    """Thread-safe programmable behavior & request recorder for mock /v1/chat/completions."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.text_map: dict[str, str] = {}
        self.echo_unmatched: bool = False
        self.default_response: str = SIMPLE_PROSE_A
        self.response_queue: list[dict] = []
        self.sticky_fault: dict | None = None

    def reset(self) -> None:
        with self.lock:
            self.requests.clear()
            self.text_map.clear()
            self.echo_unmatched = False
            self.default_response = SIMPLE_PROSE_A
            self.response_queue.clear()
            self.sticky_fault = None

    def set_map(self, mapping: dict[str, str], default_response: str | None = None) -> None:
        with self.lock:
            self.text_map = {_norm_ws(k): v for k, v in mapping.items()}
            if default_response is not None:
                self.default_response = default_response

    def enqueue(self, *items: dict) -> None:
        with self.lock:
            self.response_queue.extend(items)

    def set_sticky_fault(
        self,
        status: int = 500,
        body: dict | str | None = None,
        headers: dict[str, str] | None = None,
        close_abruptly: bool = False,
    ) -> None:
        with self.lock:
            self.sticky_fault = {
                "status": status,
                "body": body if body is not None else {"error": {"message": f"Mock fault HTTP {status}"}},
                "headers": headers or {},
                "close_abruptly": close_abruptly,
            }

    def record_and_resolve(self, req_record: dict, user_text: str) -> dict:
        with self.lock:
            self.requests.append(req_record)
            if self.response_queue:
                return self.response_queue.pop(0)
            if self.sticky_fault is not None:
                return dict(self.sticky_fault)
            norm_user = _norm_ws(user_text)
            # Match exact first, then longest substring in text_map
            if norm_user in self.text_map:
                content = self.text_map[norm_user]
            else:
                matched = None
                for k in sorted(self.text_map.keys(), key=len, reverse=True):
                    if k and k in norm_user:
                        matched = self.text_map[k]
                        break
                if matched is not None:
                    content = matched
                elif self.echo_unmatched:
                    content = user_text
                else:
                    content = self.default_response
            return {
                "status": 200,
                "body": {
                    "id": f"chatcmpl-mock-{len(self.requests)}",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                },
                "headers": {},
            }

    def snapshot_requests(self) -> list[dict]:
        with self.lock:
            return list(self.requests)


class MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return  # Keep unittest output clean

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            payload = {}

        messages = payload.get("messages") or []
        user_msg = messages[-1].get("content", "") if messages else ""
        # Extract prose after prompt prefix separator "\n\n" if present
        if "\n\n" in user_msg:
            extracted_input = user_msg.split("\n\n", 1)[1]
        else:
            extracted_input = user_msg

        rec = {
            "path": self.path,
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "json": payload,
            "extracted_input": extracted_input,
        }
        state: MockOpenAIState = self.server.mock_state  # type: ignore[attr-defined]
        action = state.record_and_resolve(rec, extracted_input)

        if action.get("delay_s"):
            time.sleep(float(action["delay_s"]))

        if action.get("close_abruptly"):
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            self.connection.close()
            return

        status_code = int(action.get("status", 200))
        if "raw_body" in action:
            body_bytes = str(action["raw_body"]).encode("utf-8")
        else:
            body = action.get("body", {})
            body_bytes = (
                body.encode("utf-8")
                if isinstance(body, str)
                else json.dumps(body).encode("utf-8")
            )

        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body_bytes)))
        for hk, hv in (action.get("headers") or {}).items():
            self.send_header(hk, str(hv))
        self.end_headers()
        self.wfile.write(body_bytes)


class LiveUvicornCluster:
    """Manages a local mock OpenAI HTTP server and a live `uvicorn api:app` subprocess."""

    def __init__(self, env_overrides: dict[str, str] | None = None, use_mock_openai: bool = True) -> None:
        self.use_mock_openai = use_mock_openai
        self.mock_state = MockOpenAIState()
        self.httpd: http.server.ThreadingHTTPServer | None = None
        self.http_thread: threading.Thread | None = None
        self.mock_port: int | None = None
        self.uvicorn_port: int = _find_free_port()
        self.proc: subprocess.Popen | None = None
        self.env_overrides = env_overrides or {}
        self.base_url = f"http://127.0.0.1:{self.uvicorn_port}"

    def start(self, timeout_s: float = 90.0) -> None:
        if self.use_mock_openai:
            self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
            self.httpd.mock_state = self.mock_state  # type: ignore[attr-defined]
            self.mock_port = int(self.httpd.server_address[1])
            self.http_thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
            self.http_thread.start()

        child_env = os.environ.copy()
        # Clear provider vars so .env doesn't accidentally override test wiring unless requested
        for key in (
            "LLM_PROVIDER",
            "GROQ_API_KEY",
            "GROQ_MODEL",
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_MODEL",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
        ):
            child_env.pop(key, None)

        child_env["PYTHONPATH"] = _CODE_DIR
        if self.use_mock_openai:
            child_env["LLM_PROVIDER"] = "openai"
            child_env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{self.mock_port}/v1"
            child_env["OPENAI_API_KEY"] = "e2e-mock-key"
            child_env["GROQ_API_KEY"] = ""  # Prevent python-dotenv load_dotenv() from loading .env GROQ_API_KEY

        for k, v in self.env_overrides.items():
            if v is None:
                child_env.pop(k, None)
            else:
                child_env[k] = v

        uvicorn_cmd = [
            _VENV_UVICORN if os.path.exists(_VENV_UVICORN) else _VENV_PYTHON,
        ]
        if uvicorn_cmd[0].endswith("uvicorn"):
            uvicorn_cmd.extend(["api:app", "--host", "127.0.0.1", "--port", str(self.uvicorn_port), "--log-level", "warning"])
        else:
            uvicorn_cmd.extend(["-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", str(self.uvicorn_port), "--log-level", "warning"])

        self.proc = subprocess.Popen(
            uvicorn_cmd,
            cwd=_ROOT_DIR,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                out, err = self.proc.communicate(timeout=2)
                self.stop()
                raise RuntimeError(f"uvicorn exited prematurely ({self.proc.returncode}): {err}\n{out}")
            try:
                req = urllib.request.Request(f"{self.base_url}/health", method="GET")
                with urllib.request.urlopen(req, timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except Exception as exc:
                last_err = exc
                time.sleep(0.1)

        diag_out, diag_err = "", ""
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        diag_out, diag_err = self.proc.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        diag_out, diag_err = self.proc.communicate(timeout=3)
                else:
                    diag_out, diag_err = self.proc.communicate(timeout=2)
            except Exception:
                pass
        self.stop()
        raise TimeoutError(
            f"uvicorn did not become healthy within {timeout_s}s: {last_err}\n"
            f"--- uvicorn stdout ---\n{diag_out}\n"
            f"--- uvicorn stderr ---\n{diag_err}"
        )

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=3)
            for stream in (self.proc.stdout, self.proc.stderr):
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self.proc = None

        if self.httpd is not None:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except Exception:
                pass
            self.httpd = None


def http_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], dict | str]:
    """Opaque-box TCP HTTP helper returning (status, lower_headers, parsed_json_or_text)."""
    req_headers = dict(headers or {})
    data_bytes = None
    if payload is not None:
        data_bytes = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data_bytes, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            try:
                return resp.status, hdrs, json.loads(raw)
            except Exception:
                return resp.status, hdrs, raw
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8", errors="replace")
            hdrs = {k.lower(): v for k, v in exc.headers.items()}
        finally:
            exc.close()
        try:
            return exc.code, hdrs, json.loads(raw)
        except Exception:
            return exc.code, hdrs, raw


# ---------------------------------------------------------------------------
# Node.js v25.8.1 `vm` Lightweight DOM / Chrome Extension E2E Runner
# ---------------------------------------------------------------------------

NODE_VM_RUNNER_JS = r"""
const fs = require("fs");
const vm = require("vm");

function decodeEntities(str) {
  return str
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#0*39;/g, "'")
    .replace(/&nbsp;/g, " ");
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function escapeAttr(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

const VOID_TAGS = new Set([
  "AREA","BASE","BR","COL","EMBED","HR","IMG","INPUT","LINK","META","PARAM","SOURCE","TRACK","WBR"
]);

function parseAttrs(attrStr) {
  const attrs = {};
  const re = /([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>/]+)))?/g;
  let m;
  while ((m = re.exec(attrStr)) !== null) {
    const k = m[1].toLowerCase();
    const v = m[2] !== undefined ? decodeEntities(m[2])
            : m[3] !== undefined ? decodeEntities(m[3])
            : m[4] !== undefined ? decodeEntities(m[4])
            : "";
    attrs[k] = v;
  }
  return attrs;
}

class TextNode {
  constructor(text, ownerDocument) {
    this.nodeType = 3;
    this.nodeName = "#text";
    this._text = String(text);
    this.parentNode = null;
    this.ownerDocument = ownerDocument;
  }
  get textContent() { return this._text; }
  set textContent(v) { this._text = String(v); }
  get parentElement() { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
}

function splitTopLevelCommas(sel) {
  const parts = [];
  let cur = "", depthBracket = 0, depthParen = 0, quote = null;
  for (let i = 0; i < sel.length; i++) {
    const ch = sel[i];
    if (quote) {
      cur += ch;
      if (ch === quote && sel[i - 1] !== "\\") quote = null;
      continue;
    }
    if (ch === "'" || ch === '"') { quote = ch; cur += ch; continue; }
    if (ch === "[") depthBracket++;
    else if (ch === "]") depthBracket = Math.max(0, depthBracket - 1);
    else if (ch === "(") depthParen++;
    else if (ch === ")") depthParen = Math.max(0, depthParen - 1);
    if (ch === "," && depthBracket === 0 && depthParen === 0) {
      if (cur.trim()) parts.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) parts.push(cur.trim());
  return parts;
}

function tokenizeComplexSelector(sel) {
  const tokens = [];
  let cur = "", depthBracket = 0, depthParen = 0, quote = null;
  let i = 0;
  while (i < sel.length) {
    const ch = sel[i];
    if (quote) {
      cur += ch;
      if (ch === quote && sel[i - 1] !== "\\") quote = null;
      i++; continue;
    }
    if (ch === "'" || ch === '"') { quote = ch; cur += ch; i++; continue; }
    if (ch === "[") depthBracket++;
    else if (ch === "]") depthBracket = Math.max(0, depthBracket - 1);
    else if (ch === "(") depthParen++;
    else if (ch === ")") depthParen = Math.max(0, depthParen - 1);

    if (depthBracket === 0 && depthParen === 0 && (ch === ">" || /\s/.test(ch))) {
      if (cur) { tokens.push({ type: "compound", value: cur }); cur = ""; }
      let comb = "";
      while (i < sel.length && (sel[i] === ">" || /\s/.test(sel[i]))) {
        if (sel[i] === ">") comb = ">";
        i++;
      }
      if (!comb) comb = " ";
      if (tokens.length > 0 && tokens[tokens.length - 1].type !== "comb") {
        tokens.push({ type: "comb", value: comb });
      } else if (tokens.length > 0 && comb === ">") {
        tokens[tokens.length - 1].value = ">";
      }
      continue;
    }
    cur += ch;
    i++;
  }
  if (cur) tokens.push({ type: "compound", value: cur });
  if (tokens.length > 0 && tokens[tokens.length - 1].type === "comb") tokens.pop();
  return tokens;
}

function matchesCompound(el, compound) {
  if (!el || el.nodeType !== 1) return false;
  let s = compound.trim();
  if (!s || s === "*") return true;

  // Handle :not(...)
  let idx = 0;
  while (idx < s.length) {
    const ch = s[idx];
    if (ch === "#") {
      const m = s.slice(idx).match(/^#([a-zA-Z0-9_-]+)/);
      if (!m) return false;
      if (el.id !== m[1]) return false;
      idx += m[0].length;
    } else if (ch === ".") {
      const m = s.slice(idx).match(/^\.([a-zA-Z0-9_-]+)/);
      if (!m) return false;
      if (!el.classList.contains(m[1])) return false;
      idx += m[0].length;
    } else if (ch === "[") {
      const end = s.indexOf("]", idx);
      if (end === -1) return false;
      const inner = s.slice(idx + 1, end).trim();
      const am = inner.match(/^([a-zA-Z0-9_-]+)(?:\s*(\*=|\^=|\$=|=)\s*(?:"([^"]*)"|'([^']*)'|([^\s\]]+))(?:\s+[iI])?)?$/);
      if (!am) return false;
      const attrName = am[1].toLowerCase();
      const op = am[2];
      const expected = am[3] !== undefined ? am[3] : (am[4] !== undefined ? am[4] : am[5]);
      if (!el.hasAttribute(attrName)) return false;
      if (op) {
        const actual = el.getAttribute(attrName) || "";
        const caseInsensitive = /\s+[iI]$/.test(inner);
        const a = caseInsensitive ? actual.toLowerCase() : actual;
        const e = caseInsensitive ? String(expected).toLowerCase() : String(expected);
        if (op === "=" && a !== e) return false;
        if (op === "*=" && !a.includes(e)) return false;
        if (op === "^=" && !a.startsWith(e)) return false;
        if (op === "$=" && !a.endsWith(e)) return false;
      }
      idx = end + 1;
    } else if (ch === ":") {
      if (s.slice(idx).startsWith(":not(")) {
        let depth = 1, j = idx + 5;
        while (j < s.length && depth > 0) {
          if (s[j] === "(") depth++;
          else if (s[j] === ")") depth--;
          j++;
        }
        const subSel = s.slice(idx + 5, j - 1);
        if (el.matches(subSel)) return false;
        idx = j;
      } else {
        // Ignore unknown pseudo-classes safely or fail
        const pm = s.slice(idx).match(/^:[a-zA-Z0-9_-]+(?:\([^)]*\))?/);
        idx += pm ? pm[0].length : 1;
      }
    } else {
      const tm = s.slice(idx).match(/^([a-zA-Z0-9_-]+|\*)/);
      if (!tm) return false;
      if (tm[1] !== "*" && el.tagName !== tm[1].toUpperCase()) return false;
      idx += tm[0].length;
    }
  }
  return true;
}

function matchesSingleSelector(el, sel) {
  const tokens = tokenizeComplexSelector(sel);
  if (tokens.length === 0) return false;
  function matchAt(node, tokIdx) {
    if (!node || node.nodeType !== 1) return false;
    if (!matchesCompound(node, tokens[tokIdx].value)) return false;
    if (tokIdx === 0) return true;
    const comb = tokens[tokIdx - 1].value;
    if (comb === ">") {
      return matchAt(node.parentElement, tokIdx - 2);
    } else {
      let anc = node.parentElement;
      while (anc) {
        if (matchAt(anc, tokIdx - 2)) return true;
        anc = anc.parentElement;
      }
      return false;
    }
  }
  return matchAt(el, tokens.length - 1);
}

class Element {
  constructor(tagName, attrs, ownerDocument) {
    this.nodeType = 1;
    this.tagName = tagName.toUpperCase();
    this.nodeName = this.tagName;
    this.attributes = { ...(attrs || {}) };
    this.childNodes = [];
    this.parentNode = null;
    this.ownerDocument = ownerDocument;
    this._listeners = {};
    this.onclick = null;
    this._selectedOptionValue = null;
    this._checked = Object.prototype.hasOwnProperty.call(this.attributes, "checked");
    this._valueOverride = undefined;
    this._styleCache = this._parseStyleAttr(this.attributes.style || "");

    const self = this;
    this.classList = {
      _set() {
        return new Set((self.attributes.class || "").split(/\s+/).filter(Boolean));
      },
      _save(set) {
        const str = Array.from(set).join(" ");
        if (str) self.attributes.class = str;
        else delete self.attributes.class;
      },
      contains(cls) { return this._set().has(cls); },
      add(...classes) {
        const s = this._set();
        for (const c of classes) if (c) s.add(c);
        this._save(s);
      },
      remove(...classes) {
        const s = this._set();
        for (const c of classes) s.delete(c);
        this._save(s);
      },
      toggle(cls, force) {
        const s = this._set();
        const shouldAdd = force !== undefined ? !!force : !s.has(cls);
        if (shouldAdd) s.add(cls); else s.delete(cls);
        this._save(s);
        return shouldAdd;
      }
    };

    this.style = new Proxy({}, {
      get(_, prop) {
        if (prop === "setProperty") return (k, v) => {
          self._styleCache[String(k).toLowerCase()] = String(v).replace(/\s*!important\s*$/i, "").trim();
          self._syncStyleAttr();
        };
        if (prop === "getPropertyValue") return (k) => self._styleCache[String(k).toLowerCase()] || "";
        const cssKey = String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
        return self._styleCache[cssKey] || "";
      },
      set(_, prop, val) {
        const cssKey = String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
        if (val === "" || val === null || val === undefined) delete self._styleCache[cssKey];
        else self._styleCache[cssKey] = String(val).replace(/\s*!important\s*$/i, "").trim();
        self._syncStyleAttr();
        return true;
      }
    });
  }

  _parseStyleAttr(styleStr) {
    const map = {};
    for (const part of String(styleStr).split(";")) {
      const idx = part.indexOf(":");
      if (idx > -1) {
        const k = part.slice(0, idx).trim().toLowerCase();
        const v = part.slice(idx + 1).replace(/\s*!important\s*$/i, "").trim();
        if (k) map[k] = v;
      }
    }
    return map;
  }

  _syncStyleAttr() {
    const entries = Object.entries(this._styleCache).map(([k, v]) => `${k}: ${v}`);
    if (entries.length) this.attributes.style = entries.join("; ");
    else delete this.attributes.style;
  }

  get id() { return this.attributes.id || ""; }
  set id(v) { if (v) this.attributes.id = String(v); else delete this.attributes.id; }

  get className() { return this.attributes.class || ""; }
  set className(v) { if (v) this.attributes.class = String(v); else delete this.attributes.class; }

  get parentElement() { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; }
  get children() { return this.childNodes.filter((n) => n.nodeType === 1); }

  get isContentEditable() {
    let cur = this;
    while (cur && cur.nodeType === 1) {
      if (cur.hasAttribute("contenteditable")) {
        const ce = String(cur.getAttribute("contenteditable")).trim().toLowerCase();
        if (ce === "" || ce === "true" || ce === "plaintext-only") return true;
        if (ce === "false") return false;
      }
      cur = cur.parentElement;
    }
    return false;
  }

  get hidden() { return this.hasAttribute("hidden"); }
  set hidden(v) { if (v) this.setAttribute("hidden", ""); else this.removeAttribute("hidden"); }

  get checked() { return !!this._checked; }
  set checked(v) { this._checked = !!v; }

  get options() {
    return this.querySelectorAll("option");
  }

  get value() {
    if (this.tagName === "SELECT") {
      if (this._valueOverride !== undefined) return this._valueOverride;
      const opts = this.options;
      const sel = opts.find((o) => o.hasAttribute("selected")) || opts[0];
      return sel ? (sel.hasAttribute("value") ? sel.getAttribute("value") : sel.textContent) : "";
    }
    if (this.tagName === "TEXTAREA" || this.tagName === "INPUT") {
      if (this._valueOverride !== undefined) return this._valueOverride;
      return this.tagName === "TEXTAREA" ? this.textContent : (this.attributes.value || "");
    }
    return this.attributes.value || "";
  }

  set value(v) {
    const sv = String(v);
    this._valueOverride = sv;
    if (this.tagName === "SELECT") {
      for (const opt of this.options) {
        const ov = opt.hasAttribute("value") ? opt.getAttribute("value") : opt.textContent;
        if (ov === sv) opt.setAttribute("selected", "");
        else opt.removeAttribute("selected");
      }
    } else if (this.tagName === "INPUT") {
      this.attributes.value = sv;
    } else if (this.tagName === "TEXTAREA") {
      this.textContent = sv;
    }
  }

  getAttribute(name) {
    const k = name.toLowerCase();
    return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null;
  }
  hasAttribute(name) {
    return Object.prototype.hasOwnProperty.call(this.attributes, name.toLowerCase());
  }
  setAttribute(name, value) {
    const k = name.toLowerCase();
    this.attributes[k] = String(value);
    if (k === "style") this._styleCache = this._parseStyleAttr(value);
  }
  removeAttribute(name) {
    const k = name.toLowerCase();
    delete this.attributes[k];
    if (k === "style") this._styleCache = {};
  }

  appendChild(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.childNodes.push(child);
    return child;
  }
  removeChild(child) {
    const idx = this.childNodes.indexOf(child);
    if (idx > -1) {
      this.childNodes.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }
  replaceChild(newChild, oldChild) {
    const idx = this.childNodes.indexOf(oldChild);
    if (idx > -1) {
      if (newChild.parentNode) newChild.parentNode.removeChild(newChild);
      newChild.parentNode = this;
      oldChild.parentNode = null;
      this.childNodes[idx] = newChild;
    }
    return oldChild;
  }
  remove() {
    if (this.parentNode) this.parentNode.removeChild(this);
  }

  get textContent() {
    return this.childNodes.map((c) => c.textContent).join("");
  }
  set textContent(v) {
    this.childNodes = [];
    const s = String(v ?? "");
    if (s.length > 0) this.appendChild(new TextNode(s, this.ownerDocument));
  }

  _isSelfHidden() {
    if (this.hasAttribute("hidden")) return true;
    if ((this._styleCache.display || "").toLowerCase() === "none") return true;
    if (this.classList.contains("mw-empty-elt")) return true;
    return false;
  }

  _isDisplayNoneChain() {
    let cur = this;
    while (cur && cur.nodeType === 1) {
      if (cur._isSelfHidden()) return true;
      cur = cur.parentElement;
    }
    return false;
  }

  get offsetParent() {
    if (this.tagName === "BODY" || this.tagName === "HTML") return null;
    if (this._isDisplayNoneChain()) return null;
    return this.parentElement || this.ownerDocument.body;
  }
  get offsetWidth() { return this._isDisplayNoneChain() ? 0 : 400; }
  get offsetHeight() { return this._isDisplayNoneChain() ? 0 : 40; }

  get innerText() {
    if (this._isSelfHidden()) return "";
    return this.childNodes.map((c) => (c.nodeType === 1 ? c.innerText : c.textContent)).join("");
  }
  set innerText(v) { this.textContent = v; }

  get innerHTML() {
    return this.childNodes.map((c) => {
      if (c.nodeType === 3) return escapeHtml(c._text);
      return c.outerHTML;
    }).join("");
  }
  set innerHTML(html) {
    this.childNodes = [];
    parseHtmlInto(String(html || ""), this, this.ownerDocument);
  }

  get outerHTML() {
    const tag = this.tagName.toLowerCase();
    const attrParts = Object.entries(this.attributes).map(([k, v]) =>
      v === "" && (k === "hidden" || k === "checked" || k === "selected" || k === "disabled")
        ? k
        : `${k}="${escapeAttr(v)}"`
    );
    const attrStr = attrParts.length ? " " + attrParts.join(" ") : "";
    if (VOID_TAGS.has(this.tagName)) return `<${tag}${attrStr}>`;
    return `<${tag}${attrStr}>${this.innerHTML}</${tag}>`;
  }

  matches(sel) {
    const parts = splitTopLevelCommas(sel);
    return parts.some((p) => matchesSingleSelector(this, p));
  }

  closest(sel) {
    let cur = this;
    while (cur && cur.nodeType === 1) {
      if (cur.matches(sel)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }

  querySelectorAll(sel) {
    const out = [];
    const parts = splitTopLevelCommas(sel);
    function walk(node) {
      for (const ch of node.childNodes) {
        if (ch.nodeType === 1) {
          if (parts.some((p) => matchesSingleSelector(ch, p))) out.push(ch);
          walk(ch);
        }
      }
    }
    walk(this);
    return out;
  }

  querySelector(sel) {
    const all = this.querySelectorAll(sel);
    return all.length > 0 ? all[0] : null;
  }

  contains(other) {
    let cur = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  addEventListener(type, fn) {
    if (!this._listeners[type]) this._listeners[type] = [];
    this._listeners[type].push(fn);
  }

  dispatchEvent(evt) {
    const eventObj = evt || { type: "event", target: this, preventDefault() {}, stopPropagation() {} };
    if (!eventObj.target) eventObj.target = this;
    const results = [];
    if (eventObj.type === "click" && typeof this.onclick === "function") {
      results.push(this.onclick(eventObj));
    }
    for (const fn of (this._listeners[eventObj.type] || [])) {
      results.push(fn(eventObj));
    }
    return results;
  }

  click() {
    return this.dispatchEvent({ type: "click", target: this, preventDefault() {}, stopPropagation() {} });
  }
  focus() {}
  select() {}
}

function parseHtmlInto(htmlStr, rootNode, ownerDocument) {
  let pos = 0;
  const len = htmlStr.length;
  const stack = [rootNode];

  while (pos < len) {
    const lt = htmlStr.indexOf("<", pos);
    if (lt === -1) {
      const txt = decodeEntities(htmlStr.slice(pos));
      if (txt) stack[stack.length - 1].appendChild(new TextNode(txt, ownerDocument));
      break;
    }
    if (lt > pos) {
      const txt = decodeEntities(htmlStr.slice(pos, lt));
      if (txt) stack[stack.length - 1].appendChild(new TextNode(txt, ownerDocument));
    }

    if (htmlStr.startsWith("<!--", lt)) {
      const endComment = htmlStr.indexOf("-->", lt + 4);
      pos = endComment === -1 ? len : endComment + 3;
      continue;
    }
    if (/^<!DOCTYPE/i.test(htmlStr.slice(lt))) {
      const gt = htmlStr.indexOf(">", lt);
      pos = gt === -1 ? len : gt + 1;
      continue;
    }

    // Find end of tag respecting quotes
    let gt = -1, q = null;
    for (let i = lt + 1; i < len; i++) {
      const ch = htmlStr[i];
      if (q) { if (ch === q) q = null; }
      else if (ch === '"' || ch === "'") q = ch;
      else if (ch === ">") { gt = i; break; }
    }
    if (gt === -1) break;

    const tagContent = htmlStr.slice(lt + 1, gt).trim();
    pos = gt + 1;
    if (!tagContent) continue;

    if (tagContent.startsWith("/")) {
      const closeTag = tagContent.slice(1).trim().toUpperCase();
      for (let s = stack.length - 1; s >= 1; s--) {
        if (stack[s].tagName === closeTag) {
          stack.length = s;
          break;
        }
      }
      continue;
    }

    const selfClosing = tagContent.endsWith("/");
    const cleanTag = selfClosing ? tagContent.slice(0, -1).trim() : tagContent;
    const spIdx = cleanTag.search(/\s/);
    const tagName = (spIdx === -1 ? cleanTag : cleanTag.slice(0, spIdx)).toUpperCase();
    const attrStr = spIdx === -1 ? "" : cleanTag.slice(spIdx + 1);
    const el = new Element(tagName, parseAttrs(attrStr), ownerDocument);
    stack[stack.length - 1].appendChild(el);

    if (tagName === "SCRIPT" || tagName === "STYLE") {
      const closeRe = new RegExp(`</${tagName}\\s*>`, "i");
      const rest = htmlStr.slice(pos);
      const cm = closeRe.exec(rest);
      if (cm) {
        const rawText = rest.slice(0, cm.index);
        if (rawText) el.appendChild(new TextNode(rawText, ownerDocument));
        pos += cm.index + cm[0].length;
      } else {
        pos = len;
      }
      continue;
    }

    if (!selfClosing && !VOID_TAGS.has(tagName)) {
      stack.push(el);
    }
  }
}

class Document {
  constructor(html) {
    this._listeners = {};
    this.root = new Element("DOCUMENT", {}, this);
    parseHtmlInto(String(html || ""), this.root, this);
    this.htmlEl = this.root.querySelector("html");
    this.bodyEl = this.root.querySelector("body");
    if (!this.bodyEl) {
      this.bodyEl = new Element("BODY", {}, this);
      for (const ch of [...this.root.childNodes]) {
        this.bodyEl.appendChild(ch);
      }
      this.root.appendChild(this.bodyEl);
    }
    this.documentElement = this.htmlEl || this.root;
  }
  get body() { return this.bodyEl; }
  createElement(tag) { return new Element(tag, {}, this); }
  createTextNode(text) { return new TextNode(text, this); }
  getElementById(id) { return this.root.querySelector(`[id="${id}"]`); }
  querySelector(sel) { return this.root.querySelector(sel); }
  querySelectorAll(sel) { return this.root.querySelectorAll(sel); }
  contains(node) { return this.root.contains(node); }
  addEventListener(type, fn) {
    if (!this._listeners[type]) this._listeners[type] = [];
    this._listeners[type].push(fn);
  }
  async fireDOMContentLoaded() {
    for (const fn of (this._listeners["DOMContentLoaded"] || [])) {
      await fn();
    }
  }
}

(async () => {
  const cfg = JSON.parse(fs.readFileSync(0, "utf-8"));
  const doc = new Document(cfg.html || "");
  const storageData = { ...(cfg.storageInit || {}) };
  const runtimeMessages = [];
  const runtimeListenerErrors = [];
  const fetchCalls = [];
  const openedTabs = [];
  const copiedTexts = [];
  const contentMessageListeners = [];
  const popupMessageListeners = [];
  let activeListenerBucket = contentMessageListeners;

  const nativeFetch = globalThis.fetch;
  async function wrappedFetch(url, opts = {}) {
    let targetUrl = String(url);
    if (cfg.rewriteOrigin) {
      targetUrl = targetUrl.replace("http://127.0.0.1:8000", cfg.rewriteOrigin);
    }
    let parsedBody = null;
    if (opts && opts.body) {
      try { parsedBody = JSON.parse(opts.body); } catch { parsedBody = opts.body; }
    }
    fetchCalls.push({
      url: String(url),
      targetUrl,
      method: (opts && opts.method) || "GET",
      body: parsedBody,
    });
    return await nativeFetch(targetUrl, opts);
  }

  function wrappedSetTimeout(fn, ms, ...args) {
    const t = setTimeout(fn, ms, ...args);
    if (ms >= 1000 && t && typeof t.unref === "function") {
      t.unref();
    }
    return t;
  }

  const selectionObj = {
    rangeCount: 0,
    isCollapsed: true,
    _text: cfg.selectedText || "",
    toString() { return this._text; },
    getRangeAt() {
      return {
        cloneRange() { return this; },
        getBoundingClientRect() { return { top: 100, left: 100, width: 120, height: 20, bottom: 120 }; },
        deleteContents() {},
        insertNode() {},
      };
    }
  };
  if (cfg.selectedText) {
    selectionObj.rangeCount = 1;
    selectionObj.isCollapsed = false;
  }

  const chromeObj = {
    runtime: {
      onMessage: {
        addListener(fn) { activeListenerBucket.push(fn); }
      },
      sendMessage(msg) {
        runtimeMessages.push(msg);
        for (const fn of popupMessageListeners) {
          try {
            const ret = fn(msg, {}, () => {});
            if (ret && typeof ret.catch === "function") {
              ret.catch((err) => {
                runtimeListenerErrors.push({
                  source: "popup.runtime.onMessage",
                  message: String(err && err.stack ? err.stack : err),
                });
              });
            }
          } catch (err) {
            runtimeListenerErrors.push({
              source: "popup.runtime.onMessage",
              message: String(err && err.stack ? err.stack : err),
            });
          }
        }
        return Promise.resolve({ ok: true });
      }
    },
    storage: {
      local: {
        get(keys, cb) {
          let out = {};
          if (Array.isArray(keys)) {
            for (const k of keys) if (k in storageData) out[k] = storageData[k];
          } else if (typeof keys === "string") {
            if (keys in storageData) out[keys] = storageData[keys];
          } else if (keys && typeof keys === "object") {
            out = { ...keys, ...storageData };
          } else {
            out = { ...storageData };
          }
          if (typeof cb === "function") cb(out);
          return Promise.resolve(out);
        },
        set(obj, cb) {
          Object.assign(storageData, obj || {});
          if (typeof cb === "function") cb();
          return Promise.resolve();
        },
        remove(keys, cb) {
          const arr = Array.isArray(keys) ? keys : [keys];
          for (const k of arr) delete storageData[k];
          if (typeof cb === "function") cb();
          return Promise.resolve();
        }
      }
    },
    tabs: {
      query() { return Promise.resolve([{ id: 1, url: "http://example.com" }]); },
      sendMessage(tabId, msg) {
        if (contentMessageListeners.length === 0) {
          return Promise.reject(new Error("Could not establish connection. Receiving end does not exist."));
        }
        return new Promise((resolve, reject) => {
          let responded = false;
          let keptOpen = false;
          const sendResp = (r) => { responded = true; resolve(r); };
          for (const listener of contentMessageListeners) {
            try {
              const ret = listener(msg, { tab: { id: tabId } }, sendResp);
              if (ret === true) keptOpen = true;
              if (ret && typeof ret.catch === "function") {
                ret.catch((err) => {
                  runtimeListenerErrors.push({
                    source: "content.tabs.onMessage",
                    message: String(err && err.stack ? err.stack : err),
                  });
                });
              }
            } catch (err) {
              runtimeListenerErrors.push({
                source: "content.tabs.onMessage",
                message: String(err && err.stack ? err.stack : err),
              });
              reject(err);
              return;
            }
          }
          if (!responded && !keptOpen) {
            reject(new Error("The message port closed before a response was received."));
          }
        });
      },
      create(opts) { openedTabs.push(opts); }
    },
    scripting: null
  };

  const sandbox = {
    document: doc,
    Node: { TEXT_NODE: 3, ELEMENT_NODE: 1 },
    chrome: chromeObj,
    fetch: wrappedFetch,
    setTimeout: wrappedSetTimeout,
    clearTimeout,
    AbortController,
    URL,
    Map,
    Set,
    Uint16Array,
    RegExp,
    JSON,
    Math,
    Date,
    Array,
    Object,
    String,
    Number,
    Boolean,
    Error,
    Promise,
    console: { log() {}, warn() {}, error() {}, debug() {} },
    navigator: { clipboard: { writeText(t) { copiedTexts.push(t); return Promise.resolve(); } } },
    scrollX: 0,
    scrollY: 0,
    innerWidth: 1280,
    getSelection() { return selectionObj; },
    getComputedStyle(el) {
      const style = el ? (el._styleCache || {}) : {};
      const hidden = el && (el.hasAttribute("hidden") || el.classList.contains("mw-empty-elt"));
      return {
        display: hidden ? "none" : (style.display || "block"),
        visibility: style.visibility || "visible",
        opacity: style.opacity !== undefined ? String(style.opacity) : "1",
      };
    },
    execCommand() { return true; },
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);

  if (cfg.loadContentJs) {
    activeListenerBucket = contentMessageListeners;
    const code = fs.readFileSync(cfg.loadContentJs, "utf-8");
    vm.runInContext(code, ctx, { filename: "content.js" });
  }
  if (cfg.loadPopupJs) {
    activeListenerBucket = popupMessageListeners;
    const code = fs.readFileSync(cfg.loadPopupJs, "utf-8");
    vm.runInContext(code, ctx, { filename: "popup.js" });
    await doc.fireDOMContentLoaded();
    await new Promise((r) => setTimeout(r, 30));
  }

  function dispatchToContent(msg) {
    return new Promise((resolve, reject) => {
      if (contentMessageListeners.length === 0) return resolve({ error: "no_listener" });
      for (const fn of contentMessageListeners) {
        try {
          const ret = fn(msg, {}, resolve);
          if (ret && typeof ret.catch === "function") {
            ret.catch((err) => {
              runtimeListenerErrors.push({
                source: "content.dispatch.onMessage",
                message: String(err && err.stack ? err.stack : err),
              });
            });
          }
        } catch (err) {
          runtimeListenerErrors.push({
            source: "content.dispatch.onMessage",
            message: String(err && err.stack ? err.stack : err),
          });
          reject(err);
          return;
        }
      }
    });
  }

  const actionResults = [];
  for (const act of (cfg.actions || [])) {
    if (act.type === "message") {
      const res = await dispatchToContent(act.payload);
      actionResults.push(res);
    } else if (act.type === "set_value") {
      const el = doc.getElementById(act.id);
      if (el) {
        el.value = act.value;
        el.dispatchEvent({ type: "change", target: el });
        el.dispatchEvent({ type: "input", target: el });
      }
      actionResults.push({ ok: !!el });
    } else if (act.type === "click") {
      const el = doc.getElementById(act.id);
      if (el) {
        const resArr = el.click();
        for (const r of resArr) {
          if (r && typeof r.then === "function") await r;
        }
        await new Promise((r) => setTimeout(r, act.waitMs || 40));
      }
      actionResults.push({ ok: !!el });
    } else if (act.type === "wait") {
      await new Promise((r) => setTimeout(r, act.ms || 50));
      actionResults.push({ waited: true });
    }
  }

  const snapshot = {};
  for (const q of (cfg.inspectIds || [])) {
    const el = doc.getElementById(q);
    snapshot[q] = el ? {
      textContent: el.textContent,
      innerHTML: el.innerHTML,
      className: el.className,
      value: el.value,
      hidden: el.classList.contains("hidden"),
      attrs: el.attributes,
    } : null;
  }

  const changedEls = doc.querySelectorAll(".readable-page-changed").map((el) => ({
    id: el.id,
    tag: el.tagName,
    innerHTML: el.innerHTML,
    textContent: el.textContent,
    className: el.className,
    marksCount: el.querySelectorAll("mark.readable-word-diff").length,
  }));

  const toastEl = doc.getElementById("readable-toast-banner");
  const toastInfo = toastEl ? {
    className: toastEl.className,
    textContent: toastEl.textContent,
    innerHTML: toastEl.innerHTML,
  } : null;

  process.stdout.write(JSON.stringify({
    actionResults,
    fetchCalls,
    runtimeMessages,
    runtimeListenerErrors,
    snapshot,
    changedEls,
    toastInfo,
    storageData,
    openedTabs,
    copiedTexts,
    bodyHtml: doc.body.innerHTML,
  }));
  process.exit(0);
})().catch((err) => {
  process.stderr.write(String(err && err.stack ? err.stack : err));
  process.exit(1);
});
"""


def run_extension_vm(config: dict) -> dict:
    """Execute real chrome-extension/content.js and/or popup.js in Node v25 vm."""
    proc = subprocess.run(
        ["node", "-e", NODE_VM_RUNNER_JS],
        input=json.dumps(config),
        text=True,
        capture_output=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Node VM runner failed (exit {proc.returncode}):\nSTDERR: {proc.stderr}\nSTDOUT: {proc.stdout}"
        )
    result = json.loads(proc.stdout)
    listener_errors = result.get("runtimeListenerErrors") or []
    if listener_errors:
        raise AssertionError(f"Runtime message listener error(s) in extension VM: {listener_errors}")
    return result


# ---------------------------------------------------------------------------
# Groq Transport Interception Helper (TestClient + stdlib urllib.request.urlopen)
# ---------------------------------------------------------------------------

class _MockHTTPResponse:
    def __init__(self, body_dict: dict, status: int = 200) -> None:
        self._bytes = json.dumps(body_dict).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def _make_urlopen_http_error(url: str, code: int, body: dict, headers: dict | None = None) -> urllib.error.HTTPError:
    msg = http.server.BaseHTTPRequestHandler.responses.get(code, ("Error",))[0]
    hdrs = http.client.HTTPMessage() if hasattr(http, "client") else {}
    import email.message
    msg_hdrs = email.message.Message()
    for k, v in (headers or {}).items():
        msg_hdrs[k] = str(v)
    return urllib.error.HTTPError(
        url=url,
        code=code,
        msg=msg,
        hdrs=msg_hdrs,
        fp=io.BytesIO(json.dumps(body).encode("utf-8")),
    )


class _SimpleHTMLInspector(HTMLParser):
    """Lightweight HTML parser for static DOM structure verification of popup.html / test-page.html."""

    def __init__(self) -> None:
        super().__init__()
        self.selects: dict[str, list[dict]] = {}
        self.buttons: list[dict] = []
        self._cur_select: str | None = None
        self._cur_option: dict | None = None
        self._cur_button: dict | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        d = {k: ("" if v is None else v) for k, v in attrs}
        if tag == "select":
            sid = d.get("id", "")
            self._cur_select = sid
            self.selects[sid] = []
        elif tag == "option" and self._cur_select is not None:
            self._cur_option = {
                "value": d.get("value", ""),
                "selected": "selected" in d,
                "text": "",
            }
        elif tag == "button":
            self._cur_button = {
                "id": d.get("id", ""),
                "class": d.get("class", ""),
                "text": "",
            }

    def handle_endtag(self, tag: str) -> None:
        if tag == "select":
            self._cur_select = None
        elif tag == "option" and self._cur_select is not None and self._cur_option is not None:
            self.selects[self._cur_select].append(self._cur_option)
            self._cur_option = None
        elif tag == "button" and self._cur_button is not None:
            self.buttons.append(self._cur_button)
            self._cur_button = None

    def handle_data(self, data: str) -> None:
        if self._cur_option is not None:
            self._cur_option["text"] += data
        if self._cur_button is not None:
            self._cur_button["text"] += data


# ===========================================================================
# TIER 1 & TIER 2 & TIER 3 & TIER 4 OPAQUE-BOX E2E SUITE (75 TESTS)
# ===========================================================================

class TestE2EWebpageAI(unittest.TestCase):
    """75 opaque-box E2E tests covering F1-F6 across Tiers 1-4."""

    cluster: LiveUvicornCluster

    @classmethod
    def setUpClass(cls) -> None:
        cls.cluster = LiveUvicornCluster()
        try:
            cls.cluster.start(timeout_s=90.0)
        except Exception:
            cls.cluster.stop()
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        cls.cluster.stop()

    def setUp(self) -> None:
        self.cluster.mock_state.reset()
        self._saved_env = dict(os.environ)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_env)

    def _set_groq_env(self) -> None:
        for k in (
            "LLM_PROVIDER",
            "GROQ_MODEL",
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_MODEL",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
        ):
            os.environ.pop(k, None)
        os.environ["LLM_PROVIDER"] = "groq"
        os.environ["GROQ_API_KEY"] = "gsk_e2e_test_key"

    def _run_groq_probe(self, handler_fn):
        """Runs FastAPI TestClient with stdlib urllib.request.urlopen intercepted."""
        self._set_groq_env()
        captured: list[dict] = []

        def fake_urlopen(req, *args, **kwargs):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            body = json.loads(req.data.decode("utf-8")) if getattr(req, "data", None) else {}
            rec = {
                "url": url,
                "headers": {k.lower(): v for k, v in getattr(req, "headers", {}).items()},
                "json": body,
            }
            captured.append(rec)
            return handler_fn(len(captured), url, body, rec)

        client = TestClient(app)
        return client, captured, patch("urllib.request.urlopen", side_effect=fake_urlopen)

    # =======================================================================
    # TIER 1: ISOLATED HAPPY PATHS (30 TESTS: T1-F1-01 .. T1-F6-05)
    # =======================================================================

    # --- Tier 1 / F1: Default Model Routing ---

    def test_t1_f1_01_simplify_omitted_model_routes_groq_default(self):
        """T1-F1-01: Omitted model in /simplify routes to llama-3.3-70b-versatile, never 'default'."""
        def on_req(idx, url, body, rec):
            return _MockHTTPResponse({"choices": [{"message": {"content": SIMPLE_PROSE_A}}]})

        client, captured, p = self._run_groq_probe(on_req)
        with p:
            resp = client.post("/simplify", json={"text": COMPLEX_PROSE_A, "mode": "llm"})
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertEqual(len(captured), 1)
        self.assertIn("api.groq.com/openai/v1/chat/completions", captured[0]["url"])
        self.assertNotEqual(captured[0]["json"].get("model"), "default")
        self.assertEqual(captured[0]["json"].get("model"), "llama-3.3-70b-versatile")
        self.assertEqual(data["simplified_text"], SIMPLE_PROSE_A)

    def test_t1_f1_02_simplify_null_model_routes_provider_default(self):
        """T1-F1-02: model=null in live uvicorn /simplify resolves to provider default, never 'default'."""
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A, "mode": "llm", "model": None},
        )
        self.assertEqual(status, 200, data)
        reqs = self.cluster.mock_state.snapshot_requests()
        self.assertEqual(len(reqs), 1)
        model_sent = reqs[0]["json"].get("model")
        self.assertIsInstance(model_sent, str)
        self.assertTrue(len(model_sent) > 0)
        self.assertNotEqual(model_sent.lower(), "default")

    def test_t1_f1_03_simplify_batch_omitted_model_routes_default(self):
        """T1-F1-03: Omitted model in /simplify/batch routes to llama-3.3-70b-versatile for all items."""
        def on_req(idx, url, body, rec):
            text = body["messages"][-1]["content"]
            out = SIMPLE_PROSE_A if "administrative committee" in text else SIMPLE_PROSE_B
            return _MockHTTPResponse({"choices": [{"message": {"content": out}}]})

        client, captured, p = self._run_groq_probe(on_req)
        with p:
            resp = client.post("/simplify/batch", json={"texts": [COMPLEX_PROSE_A, COMPLEX_PROSE_B], "mode": "llm"})
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertEqual(data["processed"], 2)
        self.assertEqual(len(captured), 2)
        for rec in captured:
            self.assertNotEqual(rec["json"].get("model"), "default")
            self.assertEqual(rec["json"].get("model"), "llama-3.3-70b-versatile")

    def test_t1_f1_04_explicit_model_override_forwarded(self):
        """T1-F1-04: Explicit non-default model override is forwarded verbatim."""
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A, "mode": "llm", "model": "llama-3.1-8b-instant"},
        )
        self.assertEqual(status, 200, data)
        reqs = self.cluster.mock_state.snapshot_requests()
        self.assertEqual(reqs[0]["json"].get("model"), "llama-3.1-8b-instant")

    def test_t1_f1_05_groq_model_404_rotates_to_next_valid_default(self):
        """T1-F1-05: Groq 404 model_not_found on 1st default model rotates to valid 2nd default."""
        def on_req(idx, url, body, rec):
            if idx == 1:
                raise _make_urlopen_http_error(
                    url, 404, {"error": {"message": "The model does not exist", "code": "model_not_found"}}
                )
            return _MockHTTPResponse({"choices": [{"message": {"content": SIMPLE_PROSE_A}}]})

        client, captured, p = self._run_groq_probe(on_req)
        with p:
            resp = client.post("/simplify", json={"text": COMPLEX_PROSE_A, "mode": "llm"})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertGreaterEqual(len(captured), 2)
        self.assertEqual(captured[0]["json"].get("model"), "llama-3.3-70b-versatile")
        self.assertNotEqual(captured[1]["json"].get("model"), "default")
        self.assertNotEqual(captured[1]["json"].get("model"), captured[0]["json"].get("model"))
        self.assertEqual(resp.json()["selected_engine"], "llm")

    # --- Tier 1 / F2: AI-First Primary Mode & Secondary Modes ---

    def test_t1_f2_01_simplify_omitted_mode_defaults_to_llm(self):
        """T1-F2-01: Omitting mode in POST /simplify defaults to 'llm' (Full AI)."""
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A},
        )
        self.assertEqual(status, 200, data)
        self.assertEqual(len(self.cluster.mock_state.snapshot_requests()), 1)
        self.assertEqual(data["mode"], "llm")
        self.assertEqual(data["selected_engine"], "llm")
        self.assertEqual(data["simplified_text"], SIMPLE_PROSE_A)
        self.assertFalse(data["fallback_used"])

    def test_t1_f2_02_batch_omitted_mode_defaults_to_llm(self):
        """T1-F2-02: Omitting mode in POST /simplify/batch defaults to 'llm'."""
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [COMPLEX_PROSE_A]},
        )
        self.assertEqual(status, 200, data)
        self.assertEqual(data["mode"], "llm")
        self.assertEqual(len(self.cluster.mock_state.snapshot_requests()), 1)
        self.assertEqual(data["results"][0]["selected_engine"], "llm")

    def test_t1_f2_03_ai_alias_normalizes_to_llm(self):
        """T1-F2-03: mode='ai' and mode='AI' normalize to 'llm' on both endpoints."""
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        s1, _, d1 = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A, "mode": "ai"},
        )
        s2, _, d2 = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [COMPLEX_PROSE_A], "mode": "AI"},
        )
        self.assertEqual(s1, 200, d1)
        self.assertEqual(s2, 200, d2)
        self.assertEqual(d1["selected_engine"], "llm")
        self.assertEqual(d2["mode"], "llm")
        self.assertEqual(d2["results"][0]["selected_engine"], "llm")
        self.assertEqual(len(self.cluster.mock_state.snapshot_requests()), 2)

    def test_t1_f2_04_rules_secondary_mode_offline_no_llm_call(self):
        """T1-F2-04: Secondary mode='rules' works offline with zero LLM requests."""
        text = "The committee utilized substantial resources in order to facilitate review."
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": text, "mode": "rules"},
        )
        self.assertEqual(status, 200, data)
        self.assertEqual(len(self.cluster.mock_state.snapshot_requests()), 0)
        self.assertEqual(data["selected_engine"], "rules")
        self.assertIn("used", data["simplified_text"].lower())

    def test_t1_f2_05_hybrid_secondary_mode_uses_llm_on_success(self):
        """T1-F2-05: Secondary mode='hybrid' uses LLM when healthy and validation passes."""
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A, "mode": "hybrid"},
        )
        self.assertEqual(status, 200, data)
        self.assertEqual(len(self.cluster.mock_state.snapshot_requests()), 1)
        self.assertEqual(data["selected_engine"], "llm")
        self.assertFalse(data["fallback_used"])
        self.assertEqual(data["simplified_text"], SIMPLE_PROSE_A)

    # --- Tier 1 / F3: Strict AI Error Surfacing & Resilience ---

    def test_t1_f3_01_simplify_llm_upstream_500_surfaces_http_error(self):
        """T1-F3-01: Upstream HTTP 500 in mode='llm' on /simplify surfaces non-2xx error with detail."""
        self.cluster.mock_state.set_sticky_fault(
            status=500, body={"error": {"message": "Upstream internal error"}}
        )
        text = "The organization utilized resources in order to facilitate growth."
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": text, "mode": "llm"},
        )
        self.assertGreaterEqual(status, 400)
        self.assertIsInstance(data, dict)
        self.assertTrue(data.get("detail"))
        self.assertNotIn("used", str(data.get("simplified_text", "")).lower())

    def test_t1_f3_02_batch_llm_upstream_404_surfaces_http_error(self):
        """T1-F3-02: Upstream HTTP 404 in mode='llm' on /simplify/batch surfaces error without rule fallback."""
        self.cluster.mock_state.set_sticky_fault(
            status=404, body={"error": {"message": "The model 'foo' does not exist"}}
        )
        text = "The organization utilized resources in order to facilitate growth."
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [text], "mode": "llm"},
        )
        self.assertGreaterEqual(status, 400)
        self.assertIsInstance(data, dict)
        detail = str(data.get("detail", ""))
        self.assertTrue("does not exist" in detail or "404" in detail, data)

    def test_t1_f3_03_groq_429_retry_then_succeeds(self):
        """T1-F3-03: Groq HTTP 429 (Retry-After: 0) retries cleanly and succeeds on 2nd attempt."""
        def on_req(idx, url, body, rec):
            if idx == 1:
                raise _make_urlopen_http_error(
                    url, 429, {"error": {"message": "Rate limit exceeded"}}, headers={"Retry-After": "0"}
                )
            return _MockHTTPResponse({"choices": [{"message": {"content": SIMPLE_PROSE_A}}]})

        client, captured, p = self._run_groq_probe(on_req)
        with p:
            resp = client.post("/simplify", json={"text": COMPLEX_PROSE_A, "mode": "llm"})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertGreaterEqual(len(captured), 2)
        data = resp.json()
        self.assertEqual(data["selected_engine"], "llm")
        self.assertFalse(data["fallback_used"])
        self.assertEqual(data["simplified_text"], SIMPLE_PROSE_A)

    def test_t1_f3_04_hybrid_mode_still_falls_back_to_rules_on_llm_error(self):
        """T1-F3-04: mode='hybrid' still falls back to rules on upstream HTTP 500."""
        self.cluster.mock_state.set_sticky_fault(
            status=500, body={"error": {"message": "Provider unavailable"}}
        )
        text = "The organization utilized substantial resources in order to facilitate growth."
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [text], "mode": "hybrid"},
        )
        self.assertEqual(status, 200, data)
        self.assertEqual(data["fallback"], 1)
        res = data["results"][0]
        self.assertTrue(res["fallback_used"])
        self.assertEqual(res["selected_engine"], "rules")
        self.assertTrue(res["fallback_reason"])
        self.assertIn("used", res["simplified_text"].lower())

    def test_t1_f3_05_llm_mode_meaning_mismatch_preserves_original_no_rules(self):
        """T1-F3-05: Hallucinated number in mode='llm' keeps original text, never rule substitutions."""
        orig = "The team utilized 500 computational units in order to facilitate verification."
        self.cluster.mock_state.set_map({orig: "The team processed 999 items."})

        s1, _, d1 = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": orig, "mode": "llm"},
        )
        s2, _, d2 = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [orig], "mode": "llm"},
        )
        self.assertEqual(s1, 200, d1)
        self.assertEqual(s2, 200, d2)

        for res in (d1, d2["results"][0]):
            self.assertEqual(res["simplified_text"], orig)
            self.assertIn("500", res["simplified_text"])
            self.assertIn("utilized", res["simplified_text"])
            self.assertNotIn("999", res["simplified_text"])
            self.assertFalse(res["changed"])
            self.assertTrue(res["fallback_used"])
            self.assertEqual(res["selected_engine"], "llm")

    # --- Tier 1 / F4: Aggressive Sensitivity & DOM Token Guards ---

    def test_t1_f4_01_aggressive_accepts_genuine_high_reduction_llm(self):
        """T1-F4-01: sensitivity='aggressive' accepts genuine simplification (FK drop >= 1.5, wmr >= 0.08)."""
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A, "mode": "llm", "sensitivity": "aggressive"},
        )
        self.assertEqual(status, 200, data)
        self.assertTrue(data["changed"])
        self.assertEqual(data["status"], "changed")
        self.assertEqual(data["sensitivity"], "aggressive")
        fk_drop = (
            data["original_readability"]["flesch_kincaid_grade"]
            - data["simplified_readability"]["flesch_kincaid_grade"]
        )
        self.assertGreaterEqual(fk_drop, 1.5)

    def test_t1_f4_02_already_simple_prose_unchanged_in_aggressive(self):
        """T1-F4-02: Already-simple prose echoed unchanged returns changed=False in aggressive."""
        self.cluster.mock_state.echo_unmatched = True
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": ALREADY_SIMPLE_1, "mode": "llm", "sensitivity": "aggressive"},
        )
        self.assertEqual(status, 200, data)
        self.assertFalse(data["changed"])
        self.assertEqual(data["status"], "unchanged")
        self.assertEqual(data["simplified_text"].strip(), ALREADY_SIMPLE_1.strip())

    def test_t1_f4_03_dom_tokens_preserved_through_batch_llm(self):
        """T1-F4-03: [[R1X]] and [[R2X]] tokens preserved across /simplify/batch."""
        self.cluster.mock_state.set_map({DOM_TOKEN_COMPLEX: DOM_TOKEN_SIMPLE})
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [DOM_TOKEN_COMPLEX], "mode": "llm", "sensitivity": "noticeable"},
        )
        self.assertEqual(status, 200, data)
        res = data["results"][0]
        self.assertTrue(res["changed"])
        self.assertEqual(res["simplified_text"].count("[[R1X]]"), 1)
        self.assertEqual(res["simplified_text"].count("[[R2X]]"), 1)
        self.assertFalse(res["fallback_used"])

    def test_t1_f4_04_subtle_sensitivity_captures_single_word_edit(self):
        """T1-F4-04: sensitivity='subtle' accepts single-word edit."""
        self.cluster.mock_state.set_map({PARA_40W_ORIG: PARA_40W_MICRO})
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": PARA_40W_ORIG, "mode": "llm", "sensitivity": "subtle"},
        )
        self.assertEqual(status, 200, data)
        self.assertTrue(data["changed"])
        self.assertEqual(data["status"], "changed")
        self.assertEqual(data["sensitivity"], "subtle")

    def test_t1_f4_05_noticeable_sensitivity_filters_single_micro_edit(self):
        """T1-F4-05: sensitivity='noticeable' filters a single-word micro-edit in 60w paragraph."""
        self.cluster.mock_state.set_map({PARA_60W_ORIG: PARA_60W_MICRO})
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": PARA_60W_ORIG, "mode": "llm", "sensitivity": "noticeable"},
        )
        self.assertEqual(status, 200, data)
        self.assertFalse(data["changed"])
        self.assertEqual(data["status"], "unchanged")
        self.assertEqual(data["sensitivity"], "noticeable")

    # --- Tier 1 / F5: Chrome Extension Extraction & AI-First UI Contract ---

    def test_t1_f5_01_popup_html_defaults_to_llm_first(self):
        """T1-F5-01: popup.html lists & selects 'llm' first; test-page.html has Full AI primary CTA."""
        with open(os.path.join(_CHROME_DIR, "popup.html"), "r", encoding="utf-8") as f:
            popup_html = f.read()
        with open(os.path.join(_CHROME_DIR, "test-page.html"), "r", encoding="utf-8") as f:
            test_page_html = f.read()

        insp = _SimpleHTMLInspector()
        insp.feed(popup_html)
        for sid in ("mode-select", "scratchpad-mode-select"):
            opts = insp.selects.get(sid, [])
            self.assertGreaterEqual(len(opts), 3, f"Missing options in #{sid}")
            self.assertEqual(opts[0]["value"], "llm", f"#{sid} first option must be 'llm', got {opts}")
            self.assertTrue(opts[0]["selected"], f"#{sid} 'llm' option must be selected by default")
            values = [o["value"] for o in opts]
            self.assertIn("hybrid", values[1:])
            self.assertIn("rules", values[1:])

        tp_insp = _SimpleHTMLInspector()
        tp_insp.feed(test_page_html)
        ai_btns = [
            b for b in tp_insp.buttons
            if "ai" in b["text"].lower() or "llm" in b["id"].lower() or "ai" in b["id"].lower()
        ]
        self.assertTrue(
            len(ai_btns) > 0 and ("llm" in test_page_html.lower()),
            "test-page.html must expose a Full AI ('llm') primary toolbar button",
        )

    def test_t1_f5_02_content_js_prefers_largest_article_container(self):
        """T1-F5-02: content.js selects the largest <article> when a short teaser <article> appears first."""
        html = """<!DOCTYPE html><html><body>
          <article id="teaser">
            <p id="teaser-p">Breaking regional bulletin summary with enough words to exceed sixty characters and ten words total for teaser testing.</p>
          </article>
          <article id="main-article">
            <p id="main-p1">Although the administrative committee utilized substantial computational resources in order to facilitate a comprehensive evaluation, the methodology worked.</p>
            <p id="main-p2">In accordance with municipal regulatory frameworks, certified engineering organizations must implement comprehensive verification procedures across metropolitan districts.</p>
            <p id="main-p3">Prior to the installation of grid-connected arrays, specialized engineers evaluate whether distributed power conversion systems can sustain stability.</p>
          </article>
        </body></html>"""
        self.cluster.mock_state.echo_unmatched = True
        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "apiUrl": self.cluster.base_url}}],
        })
        self.assertEqual(len(res["fetchCalls"]), 1)
        sent = res["fetchCalls"][0]["body"]["texts"]
        self.assertEqual(len(sent), 3, f"Expected 3 paragraphs from largest <article>, got {sent}")
        self.assertFalse(any("teaser testing" in t for t in sent))

    def test_t1_f5_03_content_js_masks_and_restores_links_citations(self):
        """T1-F5-03: content.js masks <a>, <strong>, <sup> as [[R1X]]..[[R3X]] and restores original HTML."""
        html = """<!DOCTYPE html><html><body><article>
          <p id="p1">The engineering personnel utilized <a href="https://example.com/silicon">monocrystalline silicon</a> and <strong>distributed power systems</strong> during testing.<sup class="reference"><a href="#c1">[1]</a></sup></p>
        </article></body></html>"""
        masked_expected = (
            "The engineering personnel utilized [[R1X]] and [[R2X]] during testing.[[R3X]]"
        )
        simp_expected = (
            "The skilled engineers used [[R1X]] and [[R2X]] in tests.[[R3X]]"
        )
        self.cluster.mock_state.set_map({masked_expected: simp_expected})
        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "sensitivity": "subtle", "apiUrl": self.cluster.base_url}}],
            "inspectIds": ["p1"],
        })
        sent_text = res["fetchCalls"][0]["body"]["texts"][0]
        self.assertIn("[[R1X]]", sent_text)
        self.assertIn("[[R2X]]", sent_text)
        self.assertIn("[[R3X]]", sent_text)
        self.assertNotIn("<a ", sent_text)
        self.assertNotIn("<strong>", sent_text)

        p1_html = res["snapshot"]["p1"]["innerHTML"]
        self.assertIn('href="https://example.com/silicon"', p1_html)
        self.assertIn("<strong>distributed power systems</strong>", p1_html)
        self.assertIn('class="reference"', p1_html)
        self.assertIsNone(re.search(r"\[\[R\d+X\]\]", p1_html))

    def test_t1_f5_04_content_js_collapses_html_whitespace(self):
        """T1-F5-04: content.js collapses internal HTML newlines/tabs/spaces before sending batch."""
        html = """<!DOCTYPE html><html><body><article>
          <p id="ws-p">
             Substantial\t\tcomputational
             resources   were utilized to evaluate distributed network nodes across regional data centers.
          </p>
        </article></body></html>"""
        self.cluster.mock_state.echo_unmatched = True
        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "apiUrl": self.cluster.base_url}}],
        })
        sent = res["fetchCalls"][0]["body"]["texts"][0]
        self.assertNotIn("\n", sent)
        self.assertNotIn("\t", sent)
        self.assertIsNone(re.search(r"\s{2,}", sent), f"Whitespace not collapsed: {sent!r}")
        self.assertEqual(sent, sent.strip())

    def test_t1_f5_05_content_js_default_mode_is_llm_and_omits_default_model(self):
        """T1-F5-05: Calling SIMPLIFY_PAGE without mode defaults to 'llm' and never sends model='default'."""
        html = f"<!DOCTYPE html><html><body><article><p id='p1'>{COMPLEX_PROSE_A}</p></article></body></html>"
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "apiUrl": self.cluster.base_url}}],
        })
        body = res["fetchCalls"][0]["body"]
        self.assertEqual(body.get("mode"), "llm")
        self.assertNotEqual(body.get("model"), "default")
        self.assertTrue("model" not in body or body["model"] is None)

    # --- Tier 1 / F6: Live Server & Real-World Article E2E ---

    def test_t1_f6_01_live_uvicorn_health_and_cors(self):
        """T1-F6-01: Live uvicorn GET /health returns 200, provider='openai', and CORS header."""
        status, hdrs, data = http_json(
            f"{self.cluster.base_url}/health",
            headers={"Origin": "chrome-extension://test-id"},
        )
        self.assertEqual(status, 200, data)
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["provider"], "openai")
        self.assertIn("version", data)
        self.assertIn("access-control-allow-origin", hdrs)

    def test_t1_f6_02_live_uvicorn_single_simplify_roundtrip(self):
        """T1-F6-02: Live uvicorn POST /simplify roundtrip with omitted mode & model."""
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A},
        )
        self.assertEqual(status, 200, data)
        self.assertEqual(data["selected_engine"], "llm")
        self.assertTrue(data["changed"])
        self.assertLess(
            data["simplified_readability"]["flesch_kincaid_grade"],
            data["original_readability"]["flesch_kincaid_grade"],
        )
        self.assertEqual(len(self.cluster.mock_state.snapshot_requests()), 1)

    def test_t1_f6_03_live_uvicorn_batch_mixed_prose_and_skipped(self):
        """T1-F6-03: Live uvicorn POST /simplify/batch handles [complex, whitespace, simple]."""
        self.cluster.mock_state.set_map({
            COMPLEX_PROSE_A: SIMPLE_PROSE_A,
            ALREADY_SIMPLE_1: ALREADY_SIMPLE_1,
        })
        status, _, data = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [COMPLEX_PROSE_A, "   ", ALREADY_SIMPLE_1], "mode": "llm"},
        )
        self.assertEqual(status, 200, data)
        self.assertEqual(data["total"], 3)
        self.assertEqual(data["skipped"], 1)
        self.assertEqual(data["processed"], 2)
        self.assertEqual(data["changed"], 1)
        self.assertEqual(data["unchanged"], 1)
        self.assertEqual(data["fallback"], 0)

    def test_t1_f6_04_live_node_content_js_to_live_uvicorn_roundtrip(self):
        """T1-F6-04: Node content.js talks to live uvicorn, mutates DOM, and RESTORE_PAGE reverts cleanly."""
        html = f"""<!DOCTYPE html><html><body><article>
          <p id="a1">{STD_1_MASKED.replace('[[R1X]]', '<a href="https://example.com/c">consensus</a>').replace('[[R2X]]', '<strong>quorum</strong>')}</p>
          <p id="a2">{STD_2_MASKED.replace('[[R1X]]', '<em>guidelines</em>').replace('[[R2X]]', '<a href="https://example.com/h">hospitals</a>')}</p>
        </article></body></html>"""
        self.cluster.mock_state.set_map({
            STD_1_MASKED: STD_1_SIMP,
            STD_2_MASKED: STD_2_SIMP,
        })
        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [
                {"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "apiUrl": self.cluster.base_url}},
            ],
            "inspectIds": ["a1", "a2"],
        })
        self.assertTrue(res["actionResults"][0]["success"])
        self.assertEqual(res["actionResults"][0]["stats"]["changed"], 2)
        self.assertEqual(len(res["changedEls"]), 2)
        self.assertIn('href="https://example.com/c"', res["snapshot"]["a1"]["innerHTML"])

        # Now run simplify + restore in same session
        res2 = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [
                {"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "apiUrl": self.cluster.base_url}},
                {"type": "message", "payload": {"action": "RESTORE_PAGE"}},
            ],
            "inspectIds": ["a1", "a2"],
        })
        self.assertTrue(res2["actionResults"][1]["success"])
        self.assertEqual(len(res2["changedEls"]), 0)
        self.assertIn("utilized substantial computational resources", res2["snapshot"]["a1"]["innerHTML"])

    def test_t1_f6_05_live_popup_js_scratchpad_to_live_uvicorn(self):
        """T1-F6-05: Node popup.js talks to live uvicorn /health and /simplify via scratchpad."""
        with open(os.path.join(_CHROME_DIR, "popup.html"), "r", encoding="utf-8") as f:
            popup_html = f.read()
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        res = run_extension_vm({
            "html": popup_html,
            "loadPopupJs": os.path.join(_CHROME_DIR, "popup.js"),
            "rewriteOrigin": self.cluster.base_url,
            "actions": [
                {"type": "set_value", "id": "scratchpad-input", "value": COMPLEX_PROSE_A},
                {"type": "click", "id": "btn-scratchpad-simplify", "waitMs": 150},
            ],
            "inspectIds": ["api-status-text", "scratchpad-mode-select", "output-simplified-text"],
        })
        self.assertIn("Connected", res["snapshot"]["api-status-text"]["textContent"])
        self.assertEqual(res["snapshot"]["scratchpad-mode-select"]["value"], "llm")
        self.assertEqual(res["snapshot"]["output-simplified-text"]["textContent"], SIMPLE_PROSE_A)

    # =======================================================================
    # TIER 2: BOUNDARY, CORNER & NEGATIVE CASES (30 TESTS: T2-F1-01 .. T2-F6-05)
    # =======================================================================

    # --- Tier 2 / F1: Default Model Routing Boundaries ---

    def test_t2_f1_01_literal_default_string_never_forwarded(self):
        """T2-F1-01: Literal model='default' never reaches Groq upstream."""
        def on_req(idx, url, body, rec):
            return _MockHTTPResponse({"choices": [{"message": {"content": SIMPLE_PROSE_A}}]})

        client, captured, p = self._run_groq_probe(on_req)
        with p:
            resp = client.post("/simplify", json={"text": COMPLEX_PROSE_A, "mode": "llm", "model": "default"})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertNotEqual(captured[0]["json"].get("model"), "default")
        self.assertEqual(captured[0]["json"].get("model"), "llama-3.3-70b-versatile")

    def test_t2_f1_02_empty_and_whitespace_model_never_forwarded(self):
        """T2-F1-02: model='' and model='   ' resolve to provider default, never empty/'default'."""
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        s1, _, _ = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A, "mode": "llm", "model": ""},
        )
        s2, _, _ = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [COMPLEX_PROSE_A], "mode": "llm", "model": "   "},
        )
        self.assertEqual(s1, 200)
        self.assertEqual(s2, 200)
        reqs = self.cluster.mock_state.snapshot_requests()
        self.assertEqual(len(reqs), 2)
        for r in reqs:
            m = r["json"].get("model", "")
            self.assertTrue(m.strip())
            self.assertNotEqual(m.strip().lower(), "default")

    def test_t2_f1_03_case_insensitive_default_string_normalized(self):
        """T2-F1-03: model='DEFAULT' and model=' Default ' normalize to Groq default."""
        def on_req(idx, url, body, rec):
            return _MockHTTPResponse({"choices": [{"message": {"content": SIMPLE_PROSE_A}}]})

        client, captured, p = self._run_groq_probe(on_req)
        with p:
            r1 = client.post("/simplify/batch", json={"texts": [COMPLEX_PROSE_A], "mode": "llm", "model": "DEFAULT"})
            r2 = client.post("/simplify/batch", json={"texts": [COMPLEX_PROSE_A], "mode": "llm", "model": " Default "})
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r2.status_code, 200, r2.text)
        for rec in captured:
            self.assertNotIn("default", str(rec["json"].get("model", "")).lower())
            self.assertEqual(rec["json"].get("model"), "llama-3.3-70b-versatile")

    def test_t2_f1_04_nonexistent_explicit_model_404_surfaces_error(self):
        """T2-F1-04: Explicit nonexistent model returning 404 surfaces non-200 error without rule fallback."""
        def on_req(idx, url, body, rec):
            raise _make_urlopen_http_error(
                url, 404, {"error": {"message": "The model 'nonexistent-model' does not exist"}}
            )

        client, captured, p = self._run_groq_probe(on_req)
        with p:
            resp = client.post("/simplify", json={"text": COMPLEX_PROSE_A, "mode": "llm", "model": "nonexistent-model"})
        self.assertGreaterEqual(resp.status_code, 400)
        detail = str(resp.json().get("detail", ""))
        self.assertTrue("nonexistent-model" in detail or "404" in detail, resp.text)

    def test_t2_f1_05_groq_prioritizes_llama33_70b_versatile_first(self):
        """T2-F1-05: Groq default routing attempts 'llama-3.3-70b-versatile' first."""
        def on_req(idx, url, body, rec):
            return _MockHTTPResponse({"choices": [{"message": {"content": SIMPLE_PROSE_A}}]})

        client, captured, p = self._run_groq_probe(on_req)
        with p:
            resp = client.post("/simplify", json={"text": COMPLEX_PROSE_A, "mode": "llm"})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(captured[0]["json"].get("model"), "llama-3.3-70b-versatile")

    # --- Tier 2 / F2: Mode Routing Negative & Boundary Cases ---

    def test_t2_f2_01_invalid_mode_strings_rejected_422(self):
        """T2-F2-01: Invalid mode strings rejected with HTTP 422 on both endpoints."""
        for bad in ("auto", "gpt4", "quantum", "invalid_mode"):
            s1, _, d1 = http_json(
                f"{self.cluster.base_url}/simplify",
                method="POST",
                payload={"text": COMPLEX_PROSE_A, "mode": bad},
            )
            s2, _, d2 = http_json(
                f"{self.cluster.base_url}/simplify/batch",
                method="POST",
                payload={"texts": [COMPLEX_PROSE_A], "mode": bad},
            )
            self.assertEqual(s1, 422, f"/simplify mode={bad!r} -> {s1}: {d1}")
            self.assertEqual(s2, 422, f"/simplify/batch mode={bad!r} -> {s2}: {d2}")

    def test_t2_f2_02_mixed_case_modes_accepted(self):
        """T2-F2-02: Mixed-case valid modes ('LLM', 'Hybrid', 'Rules', 'Ai') accepted."""
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})
        for raw_mode, expected_engine in [("LLM", "llm"), ("Hybrid", "llm"), ("Rules", "rules"), ("Ai", "llm")]:
            s, _, d = http_json(
                f"{self.cluster.base_url}/simplify",
                method="POST",
                payload={"text": COMPLEX_PROSE_A, "mode": raw_mode},
            )
            self.assertEqual(s, 200, f"mode={raw_mode!r}: {d}")
            self.assertEqual(d["selected_engine"], expected_engine)

    def test_t2_f2_03_empty_batch_list_in_llm_mode(self):
        """T2-F2-03: Empty texts=[] batch returns 200 with zero counts and zero LLM calls."""
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [], "mode": "llm"},
        )
        self.assertEqual(s, 200, d)
        self.assertEqual(d["total"], 0)
        self.assertEqual(d["processed"], 0)
        self.assertEqual(d["results"], [])
        self.assertEqual(len(self.cluster.mock_state.snapshot_requests()), 0)

    def test_t2_f2_04_batch_all_whitespace_items_no_llm_calls(self):
        """T2-F2-04: All blank/short items in batch are skipped with zero LLM calls."""
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": ["", "   \n\t ", "ab"], "mode": "llm"},
        )
        self.assertEqual(s, 200, d)
        self.assertEqual(d["total"], 3)
        self.assertEqual(d["skipped"], 3)
        self.assertEqual(d["processed"], 0)
        self.assertEqual(len(self.cluster.mock_state.snapshot_requests()), 0)

    def test_t2_f2_05_single_simplify_empty_or_whitespace_422(self):
        """T2-F2-05: POST /simplify with whitespace-only text returns HTTP 422."""
        s, _, _ = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": "   \n  "},
        )
        self.assertEqual(s, 422)

    # --- Tier 2 / F3: Strict AI Error Surfacing Negative & Corner Cases ---

    def test_t2_f3_01_missing_api_key_in_llm_mode_raises_http_error(self):
        """T2-F3-01: Missing API key in mode='llm' surfaces non-2xx HTTP error without rules."""
        isolated = LiveUvicornCluster(
            env_overrides={
                "LLM_PROVIDER": "groq",
                "GROQ_API_KEY": "",
                "OPENAI_API_KEY": "",
                "OPENAI_BASE_URL": "",
                "ANTHROPIC_API_KEY": "",
                "GEMINI_API_KEY": "",
                "GOOGLE_API_KEY": "",
            },
            use_mock_openai=False,
        )
        isolated.start(timeout_s=90.0)
        self.addCleanup(isolated.stop)

        s1, _, d1 = http_json(
            f"{isolated.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A, "mode": "llm"},
        )
        s2, _, d2 = http_json(
            f"{isolated.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [COMPLEX_PROSE_A], "mode": "llm"},
        )
        self.assertGreaterEqual(s1, 400, d1)
        self.assertGreaterEqual(s2, 400, d2)
        self.assertTrue(isinstance(d1, dict) and d1.get("detail"))
        self.assertTrue(isinstance(d2, dict) and d2.get("detail"))

    def test_t2_f3_02_invalid_api_key_401_surfaces_detail_in_batch(self):
        """T2-F3-02: HTTP 401 Invalid API Key in batch mode='llm' surfaces error detail."""
        self.cluster.mock_state.set_sticky_fault(
            status=401, body={"error": {"message": "Invalid API Key"}}
        )
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [COMPLEX_PROSE_A, COMPLEX_PROSE_B], "mode": "llm"},
        )
        self.assertGreaterEqual(s, 400, d)
        detail = str(d.get("detail", ""))
        self.assertTrue("Invalid API Key" in detail or "401" in detail, d)

    def test_t2_f3_03_persistent_429_exhausts_retries_and_surfaces_error(self):
        """T2-F3-03: Persistent Groq 429 exhausts bounded retries and surfaces HTTP 429/5xx error."""
        def on_req(idx, url, body, rec):
            raise _make_urlopen_http_error(
                url, 429, {"error": {"message": "Rate limit reached"}}, headers={"Retry-After": "0"}
            )

        client, captured, p = self._run_groq_probe(on_req)
        with p:
            resp = client.post("/simplify", json={"text": COMPLEX_PROSE_A, "mode": "llm"})
        self.assertIn(resp.status_code, (429, 500, 502, 503), resp.text)
        self.assertGreaterEqual(len(captured), 3)
        self.assertLessEqual(len(captured), 20)
        self.assertTrue(resp.json().get("detail"))

    def test_t2_f3_04_malformed_provider_json_or_empty_choices_surfaces_error(self):
        """T2-F3-04: Empty choices or invalid JSON from LLM provider surfaces HTTP 5xx error."""
        self.cluster.mock_state.enqueue(
            {"status": 200, "body": {"choices": []}},
            {"status": 200, "raw_body": "{bad json"},
        )
        s1, _, d1 = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A, "mode": "llm"},
        )
        s2, _, d2 = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A, "mode": "llm"},
        )
        self.assertGreaterEqual(s1, 500, d1)
        self.assertGreaterEqual(s2, 500, d2)
        self.assertTrue(d1.get("detail") and d2.get("detail"))

    def test_t2_f3_05_dropped_dom_token_in_llm_mode_never_substitutes_rules(self):
        """T2-F3-05: Dropped [[R1X]] token in mode='llm' keeps original text, never rule substitutions."""
        orig = "The team utilized [[R1X]] in order to facilitate [[R2X]] operations."
        self.cluster.mock_state.set_map({orig: "The team used [[R2X]] tools."})
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": orig, "mode": "llm"},
        )
        self.assertEqual(s, 200, d)
        self.assertEqual(d["simplified_text"], orig)
        self.assertIn("utilized", d["simplified_text"])
        self.assertIn("[[R1X]]", d["simplified_text"])
        self.assertFalse(d["changed"])
        self.assertTrue(d["fallback_used"])
        self.assertEqual(d["selected_engine"], "llm")

    # --- Tier 2 / F4: Aggressive Sensitivity & Token Boundary Cases ---

    def test_t2_f4_01_aggressive_rejects_trivial_sentence_split_low_grade_drop(self):
        """T2-F4-01: aggressive rejects sentence split with wmr >= 0.08 when FK drop < 1.5."""
        self.cluster.mock_state.set_map({TRIVIAL_SPLIT_ORIG: TRIVIAL_SPLIT_SIMP})
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": TRIVIAL_SPLIT_ORIG, "mode": "llm", "sensitivity": "aggressive"},
        )
        self.assertEqual(s, 200, d)
        self.assertFalse(d["changed"])
        self.assertEqual(d["status"], "unchanged")

    def test_t2_f4_02_aggressive_rejects_high_grade_drop_with_tiny_word_mod_ratio(self):
        """T2-F4-02: aggressive rejects punctuation-only high FK drop when word_mod_ratio < 0.08."""
        self.cluster.mock_state.set_map({HIGH_DROP_TINY_WMR_ORIG: HIGH_DROP_TINY_WMR_SIMP})
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": HIGH_DROP_TINY_WMR_ORIG, "mode": "llm", "sensitivity": "aggressive"},
        )
        self.assertEqual(s, 200, d)
        self.assertFalse(d["changed"])
        self.assertEqual(d["status"], "unchanged")

    def test_t2_f4_03_dom_token_does_not_cause_spacy_false_sentence_split(self):
        """T2-F4-03: [[R1X]] [[R2X]] [[R3X]] tokens do not trick aggressive into false significance."""
        self.cluster.mock_state.set_map({DOM_3TOK_ORIG: DOM_3TOK_MICRO})
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": DOM_3TOK_ORIG, "mode": "llm", "sensitivity": "aggressive"},
        )
        self.assertEqual(s, 200, d)
        self.assertFalse(d["changed"])
        self.assertEqual(d["status"], "unchanged")
        self.assertEqual(d["selected_engine"], "llm")
        self.assertFalse(d["fallback_used"])
        for tok in ("[[R1X]]", "[[R2X]]", "[[R3X]]"):
            self.assertIn(tok, d["simplified_text"])

    def test_t2_f4_04_duplicated_or_invented_dom_tokens_rejected(self):
        """T2-F4-04: Duplicated [[R1X]] or invented [[R99X]] rejected without rule substitution."""
        orig = "The team utilized [[R1X]] in order to facilitate review."
        self.cluster.mock_state.set_map({orig: "The team used [[R1X]] and [[R1X]] and [[R99X]]."})
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": orig, "mode": "llm"},
        )
        self.assertEqual(s, 200, d)
        self.assertEqual(d["simplified_text"].count("[[R1X]]"), 1)
        self.assertNotIn("[[R99X]]", d["simplified_text"])
        self.assertEqual(d["simplified_text"], orig)
        self.assertFalse(d["changed"])
        self.assertTrue(d["fallback_used"])
        self.assertEqual(d["selected_engine"], "llm")

    def test_t2_f4_05_invalid_sensitivity_rejected_422(self):
        """T2-F4-05: Non-enum sensitivities ('balanced', 'conservative', 'extreme') return HTTP 422."""
        for bad in ("balanced", "conservative", "extreme"):
            s1, _, _ = http_json(
                f"{self.cluster.base_url}/simplify",
                method="POST",
                payload={"text": COMPLEX_PROSE_A, "sensitivity": bad},
            )
            s2, _, _ = http_json(
                f"{self.cluster.base_url}/simplify/batch",
                method="POST",
                payload={"texts": [COMPLEX_PROSE_A], "sensitivity": bad},
            )
            self.assertEqual(s1, 422, f"/simplify sensitivity={bad!r}")
            self.assertEqual(s2, 422, f"/simplify/batch sensitivity={bad!r}")

    # --- Tier 2 / F5: Chrome Extension Edge & Negative Cases ---

    def test_t2_f5_01_content_js_skips_hidden_elements_via_computed_style(self):
        """T2-F5-01: content.js excludes display:none (!important), visibility:hidden, opacity:0, [hidden], and contenteditable."""
        html = """<!DOCTYPE html><html><body><article>
          <p style="display:none">Hidden display none paragraph with enough words to pass the sixty character filter easily.</p>
          <p style="display: none !important">Hidden important display none paragraph with enough words to pass the sixty character filter easily.</p>
          <p style="visibility:hidden">Hidden visibility paragraph with enough words to pass the sixty character filter easily.</p>
          <p style="opacity:0">Hidden opacity zero paragraph with enough words to pass the sixty character filter easily.</p>
          <p hidden>Hidden attribute paragraph with enough words to pass the sixty character filter easily.</p>
          <div contenteditable="true"><p>Editable inherited paragraph with enough words to pass the sixty character filter easily.</p></div>
          <p id="vis">Visible paragraph that has plenty of real prose words so it should be extracted and sent cleanly.</p>
        </article></body></html>"""
        self.cluster.mock_state.echo_unmatched = True
        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "apiUrl": self.cluster.base_url}}],
        })
        sent = res["fetchCalls"][0]["body"]["texts"]
        self.assertEqual(len(sent), 1, f"Hidden paragraphs leaked into extraction: {sent}")
        self.assertIn("Visible paragraph", sent[0])

    def test_t2_f5_02_content_js_skips_nested_li_and_aria_chrome(self):
        """T2-F5-02: content.js skips nav/dialog/.comments/.breadcrumb and nested <li> duplicates."""
        html = """<!DOCTYPE html><html><body><main>
          <nav><p>Navigation menu description paragraph with enough characters and words to look like prose.</p></nav>
          <div role="dialog"><p>Cookie consent modal dialog explanation paragraph with enough characters and words to look like prose.</p></div>
          <div class="comments"><p>User comment section paragraph with enough characters and words that should be excluded.</p></div>
          <div class="breadcrumb"><p>Home section breadcrumb navigation paragraph with enough words to exceed minimum threshold.</p></div>
          <ul>
            <li id="outer">Outer list item explaining photovoltaic engineering principles in detail with enough prose words:
              <ul><li id="inner">Nested inner list item with detailed engineering specifications exceeding sixty characters easily.</li></ul>
            </li>
          </ul>
          <p id="prose">Main scientific prose paragraph explaining distributed electrical engineering concepts across multiple regional test sites.</p>
        </main></body></html>"""
        self.cluster.mock_state.echo_unmatched = True
        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "apiUrl": self.cluster.base_url}}],
        })
        sent = res["fetchCalls"][0]["body"]["texts"]
        joined = "\n".join(sent)
        for forbidden in ("Navigation menu", "Cookie consent", "User comment", "Home section breadcrumb", "Outer list item"):
            self.assertNotIn(forbidden, joined, f"Excluded chrome or parent nested-li leaked: {sent}")
        self.assertEqual(len(sent), 2, f"Expected inner <li> and main prose without outer+inner duplication: {sent}")
        self.assertIn("Nested inner list", joined)
        self.assertIn("Main scientific prose", joined)

    def test_t2_f5_03_content_js_skips_link_only_and_short_post_strip_nodes(self):
        """T2-F5-03: content.js skips pure link-only paragraphs and short prose after stripping [[R1X]]."""
        html = """<!DOCTYPE html><html><body><article>
          <p id="link-only"><a href="/x">Click here to read the full comprehensive solar engineering documentation portal now</a></p>
          <p id="short-post-strip">See <a href="/a">comprehensive solar engineering portal reference guide</a> today.</p>
          <p id="real-prose">Substantial engineering investigations confirmed that solar panels improve regional grid reliability across diverse climates.</p>
        </article></body></html>"""
        self.cluster.mock_state.echo_unmatched = True
        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "apiUrl": self.cluster.base_url}}],
        })
        sent = res["fetchCalls"][0]["body"]["texts"]
        self.assertEqual(len(sent), 1, f"Link-only/short-post-strip leaked: {sent}")
        self.assertIn("Substantial engineering investigations", sent[0])

    def test_t2_f5_04_content_js_halts_batch_on_llm_http_error_surfaces_detail(self):
        """T2-F5-04: On HTTP 404 detail in mode='llm', content.js halts chunk 2 and surfaces detail."""
        paragraphs = "".join(
            f"<p id='p{i}'>Paragraph number {i} utilizes substantial computational resources in order to facilitate distributed engineering reviews across nodes.</p>"
            for i in range(8)
        )
        html = f"<!DOCTYPE html><html><body><article>{paragraphs}</article></body></html>"
        self.cluster.mock_state.set_sticky_fault(
            status=404, body={"error": {"message": "Groq error: model not found"}}
        )
        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "apiUrl": self.cluster.base_url}}],
        })
        self.assertEqual(len(res["fetchCalls"]), 1, "Chunk 2 must be halted immediately after fatal AI HTTP error")
        action_res = res["actionResults"][0]
        self.assertFalse(action_res["success"])
        err_str = str(action_res.get("error", ""))
        self.assertIn("model not found", err_str)
        self.assertNotIn("port 8000", err_str.lower())
        self.assertIsNotNone(res["toastInfo"])
        self.assertIn("error", res["toastInfo"]["className"])
        self.assertNotIn("port 8000", res["toastInfo"]["textContent"].lower())

    def test_t2_f5_05_popup_js_displays_http_error_detail_not_offline_banner(self):
        """T2-F5-05: popup.js renders error status with exact detail on HTTP 429 (not 'Backend Offline')."""
        with open(os.path.join(_CHROME_DIR, "popup.html"), "r", encoding="utf-8") as f:
            popup_html = f.read()
        self.cluster.mock_state.set_sticky_fault(
            status=429, body={"error": {"message": "Upstream Groq 429 rate limit"}}
        )
        res = run_extension_vm({
            "html": popup_html,
            "loadPopupJs": os.path.join(_CHROME_DIR, "popup.js"),
            "rewriteOrigin": self.cluster.base_url,
            "actions": [
                {"type": "set_value", "id": "scratchpad-input", "value": f"Rate-limit error check: {COMPLEX_PROSE_A}"},
                {"type": "click", "id": "btn-scratchpad-simplify", "waitMs": 150},
            ],
            "inspectIds": ["scratchpad-status", "scratchpad-status-text", "api-status-text"],
        })
        st = res["snapshot"]["scratchpad-status"]
        txt = res["snapshot"]["scratchpad-status-text"]["textContent"]
        self.assertFalse(st["hidden"])
        self.assertIn("status-error", st["className"])
        self.assertIn("Upstream Groq 429 rate limit", txt)
        self.assertNotIn("offline", txt.lower())

    # --- Tier 2 / F6: Live Server & Real-World Edge Cases ---

    def test_t2_f6_01_live_uvicorn_oversized_batch_50_paragraphs(self):
        """T2-F6-01: Live uvicorn processes 50 paragraphs in one /simplify/batch call."""
        self.cluster.mock_state.echo_unmatched = True
        texts = [
            f"Paragraph {i}: {COMPLEX_PROSE_A}" if i % 2 == 0 else f"Paragraph {i}: {ALREADY_SIMPLE_1}"
            for i in range(50)
        ]
        self.cluster.mock_state.set_map({f"Paragraph {i}: {COMPLEX_PROSE_A}": f"Item {i}: {SIMPLE_PROSE_A}" for i in range(0, 50, 2)})
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": texts, "mode": "llm"},
            timeout=30.0,
        )
        self.assertEqual(s, 200, d)
        self.assertEqual(d["total"], 50)
        self.assertEqual(d["processed"], 50)
        self.assertEqual(len(d["results"]), 50)

    def test_t2_f6_02_live_uvicorn_upstream_timeout_surfaces_5xx(self):
        """T2-F6-02: Abruptly dropped upstream TCP socket surfaces 5xx and keeps server healthy."""
        self.cluster.mock_state.set_sticky_fault(close_abruptly=True)
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A, "mode": "llm"},
        )
        self.assertGreaterEqual(s, 500, d)
        self.assertTrue(isinstance(d, dict) and d.get("detail"))
        hs, _, hd = http_json(f"{self.cluster.base_url}/health")
        self.assertEqual(hs, 200)
        self.assertEqual(hd["status"], "ok")

    def test_t2_f6_03_live_uvicorn_unicode_curly_apostrophes_and_dashes(self):
        """T2-F6-03: Curly quotes, apostrophes, and em-dashes round-trip cleanly in UTF-8."""
        text = "“The researcher’s methodology—although complex—utilized substantial computational resources in order to facilitate evaluation.”"
        simp = "“The researcher's method—though hard—used big computers to help test it.”"
        self.cluster.mock_state.set_map({text: simp})
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": text, "mode": "llm"},
        )
        self.assertEqual(s, 200, d)
        self.assertEqual(d["simplified_text"], simp)

    def test_t2_f6_04_live_uvicorn_concurrent_batch_requests(self):
        """T2-F6-04: 3 concurrent /simplify/batch requests succeed with zero cross-request bleed."""
        self.cluster.mock_state.set_map({
            COMPLEX_PROSE_A: SIMPLE_PROSE_A,
            COMPLEX_PROSE_B: SIMPLE_PROSE_B,
        })

        def fire(idx: int):
            texts = [COMPLEX_PROSE_A] * (idx + 1)
            return http_json(
                f"{self.cluster.base_url}/simplify/batch",
                method="POST",
                payload={"texts": texts, "mode": "llm"},
            )

        with ThreadPoolExecutor(max_workers=3) as pool:
            outcomes = list(pool.map(fire, [0, 1, 2]))

        for idx, (s, _, d) in enumerate(outcomes):
            self.assertEqual(s, 200, d)
            self.assertEqual(d["total"], idx + 1)
            self.assertEqual(len(d["results"]), idx + 1)
            for item in d["results"]:
                self.assertEqual(item["simplified_text"], SIMPLE_PROSE_A)

    def test_t2_f6_05_live_groq_env_skip_guard_and_contract(self):
        """T2-F6-05: Subprocess loading .env GROQ_API_KEY reports provider='groq' on /health."""
        env_path = os.path.join(_ROOT_DIR, ".env")
        if not os.path.isfile(env_path):
            self.skipTest(".env not present in workspace")
        with open(env_path, "r", encoding="utf-8") as f:
            has_groq = any(line.strip().startswith("GROQ_API_KEY=") and len(line.strip().split("=", 1)[1].strip("'\" ")) > 0 for line in f)
        if not has_groq:
            self.skipTest(".env does not define a non-empty GROQ_API_KEY")

        # Verify T4-05 has the expected skipUnless guard
        self.assertTrue(
            hasattr(self, "test_t4_05_real_world_live_groq_e2e_guarded"),
            "T4-05 guarded live Groq test must exist",
        )
        # Spawn uvicorn with cleared provider overrides so dotenv loads .env GROQ_API_KEY
        groq_cluster = LiveUvicornCluster(env_overrides={}, use_mock_openai=False)
        groq_cluster.start(timeout_s=90.0)
        self.addCleanup(groq_cluster.stop)
        s, _, d = http_json(f"{groq_cluster.base_url}/health")
        self.assertEqual(s, 200, d)
        self.assertEqual(d["provider"], "groq")

    # =======================================================================
    # TIER 3: PAIRWISE CROSS-FEATURE COMBINATIONS (10 TESTS: T3-01 .. T3-10)
    # =======================================================================

    def test_t3_01_mode_x_model_routing_matrix(self):
        """T3-01: Pairwise matrix over mode x model against Groq transport."""
        def on_req(idx, url, body, rec):
            return _MockHTTPResponse({"choices": [{"message": {"content": SIMPLE_PROSE_A}}]})

        client, captured, p = self._run_groq_probe(on_req)
        modes = [None, "llm", "ai", "hybrid", "rules"]
        models = [None, "", "default", "llama-3.1-8b-instant"]
        with p:
            for m_mode in modes:
                for m_model in models:
                    captured.clear()
                    payload: dict = {"text": COMPLEX_PROSE_A}
                    if m_mode is not None:
                        payload["mode"] = m_mode
                    if m_model is not None:
                        payload["model"] = m_model
                    resp = client.post("/simplify", json=payload)
                    self.assertEqual(resp.status_code, 200, f"mode={m_mode} model={m_model}: {resp.text}")
                    if m_mode == "rules":
                        self.assertEqual(len(captured), 0)
                        self.assertEqual(resp.json()["selected_engine"], "rules")
                    else:
                        self.assertEqual(len(captured), 1)
                        sent_model = captured[0]["json"].get("model", "")
                        self.assertTrue(sent_model.strip())
                        self.assertNotEqual(sent_model.lower(), "default")
                        if m_model == "llama-3.1-8b-instant":
                            self.assertEqual(sent_model, "llama-3.1-8b-instant")

    def test_t3_02_mode_x_error_handling_llm_vs_hybrid(self):
        """T3-02: Identical 404 and 500 upstream faults surface error in 'llm' vs rule fallback in 'hybrid'."""
        for fault_code in (404, 500):
            self.cluster.mock_state.set_sticky_fault(
                status=fault_code, body={"error": {"message": f"Upstream failure {fault_code}"}}
            )
            for ep, payload_base in (
                ("/simplify", {"text": COMPLEX_PROSE_A}),
                ("/simplify/batch", {"texts": [COMPLEX_PROSE_A]}),
            ):
                s_llm, _, d_llm = http_json(
                    f"{self.cluster.base_url}{ep}",
                    method="POST",
                    payload={**payload_base, "mode": "llm"},
                )
                self.assertGreaterEqual(s_llm, 400, f"{ep} llm fault {fault_code}: {d_llm}")
                self.assertTrue(d_llm.get("detail"))

                s_hyb, _, d_hyb = http_json(
                    f"{self.cluster.base_url}{ep}",
                    method="POST",
                    payload={**payload_base, "mode": "hybrid"},
                )
                self.assertEqual(s_hyb, 200, d_hyb)
                item = d_hyb if ep == "/simplify" else d_hyb["results"][0]
                self.assertEqual(item["selected_engine"], "rules")
                self.assertTrue(item["fallback_used"])

    def test_t3_03_sensitivity_x_dom_tokens_x_llm(self):
        """T3-03: Pairwise sensitivity x DOM token preservation x micro/major/dropped-token outputs."""
        # (a) Single-word micro-edit keeping tokens -> changed only in subtle
        self.cluster.mock_state.set_map({DOM_45W_ORIG: DOM_45W_MICRO})
        for sens, expected_changed in [("subtle", True), ("noticeable", False), ("aggressive", False)]:
            s, _, d = http_json(
                f"{self.cluster.base_url}/simplify",
                method="POST",
                payload={"text": DOM_45W_ORIG, "mode": "llm", "sensitivity": sens},
            )
            self.assertEqual(s, 200, d)
            self.assertEqual(d["changed"], expected_changed, f"micro sens={sens}: {d}")

        # (b) Major simplification keeping tokens -> changed in all 3
        self.cluster.mock_state.set_map({DOM_TOKEN_COMPLEX: DOM_TOKEN_SIMPLE})
        for sens in ("subtle", "noticeable", "aggressive"):
            s, _, d = http_json(
                f"{self.cluster.base_url}/simplify",
                method="POST",
                payload={"text": DOM_TOKEN_COMPLEX, "mode": "llm", "sensitivity": sens},
            )
            self.assertEqual(s, 200, d)
            self.assertTrue(d["changed"], f"major sens={sens}: {d}")
            self.assertIn("[[R1X]]", d["simplified_text"])
            self.assertIn("[[R2X]]", d["simplified_text"])

        # (c) Dropped token -> original preserved without rules
        self.cluster.mock_state.set_map({DOM_TOKEN_COMPLEX: "The engineers used [[R2X]] here."})
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": DOM_TOKEN_COMPLEX, "mode": "llm", "sensitivity": "aggressive"},
        )
        self.assertEqual(s, 200, d)
        self.assertFalse(d["changed"])
        self.assertEqual(d["simplified_text"], DOM_TOKEN_COMPLEX)
        self.assertTrue(d["fallback_used"])
        self.assertEqual(d["selected_engine"], "llm")

    def test_t3_04_batch_x_sensitivity_x_mixed_outcomes(self):
        """T3-04: Batch in mode='llm', sensitivity='aggressive' with mixed outcomes."""
        self.cluster.mock_state.set_map({
            ALREADY_SIMPLE_1: ALREADY_SIMPLE_1,
            TRIVIAL_SPLIT_ORIG: TRIVIAL_SPLIT_SIMP,
            COMPLEX_PROSE_A: SIMPLE_PROSE_A,
        })
        s, _, d = http_json(
            f"{self.cluster.base_url}/simplify/batch",
            method="POST",
            payload={
                "texts": [ALREADY_SIMPLE_1, TRIVIAL_SPLIT_ORIG, COMPLEX_PROSE_A, "   "],
                "mode": "llm",
                "sensitivity": "aggressive",
            },
        )
        self.assertEqual(s, 200, d)
        self.assertEqual(d["total"], 4)
        self.assertEqual(d["skipped"], 1)
        self.assertEqual(d["processed"], 3)
        self.assertEqual(d["changed"], 1)
        self.assertEqual(d["unchanged"], 2)
        self.assertEqual(d["fallback"], 0)

    def test_t3_05_extension_extraction_x_masking_x_aggressive(self):
        """T3-05: Node content.js masks whitespace-heavy HTML, sends aggressive batch to live uvicorn."""
        p_simple_html = f"<p id='simple-p'>\n   The cat sat on the mat. It was a very sunny\t\tday near <a href='https://example.com/park'>the park</a>.<sup class='reference'>[1]</sup>\n</p>"
        p_complex_html = (
            "<p id='complex-p'>\n  The engineering personnel utilized\t\t"
            "<a href='https://example.com/a'>advanced telemetry</a> in order to facilitate "
            "comprehensive evaluation of <a href='https://example.com/b'>distributed systems</a> "
            "across operational environments.\n</p>"
        )
        html = f"<!DOCTYPE html><html><body><article>{p_simple_html}{p_complex_html}</article></body></html>"
        self.cluster.mock_state.echo_unmatched = True
        self.cluster.mock_state.set_map({DOM_TOKEN_COMPLEX: DOM_TOKEN_SIMPLE})
        # Also map the exact complex masked text above
        complex_masked = (
            "The engineering personnel utilized [[R1X]] in order to facilitate "
            "comprehensive evaluation of [[R2X]] across operational environments."
        )
        complex_simp = "The skilled engineers used [[R1X]] to help test [[R2X]] across local systems."
        self.cluster.mock_state.set_map({complex_masked: complex_simp})

        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "sensitivity": "aggressive", "apiUrl": self.cluster.base_url}}],
            "inspectIds": ["simple-p", "complex-p"],
        })
        body = res["fetchCalls"][0]["body"]
        self.assertEqual(body["sensitivity"], "aggressive")
        self.assertNotIn("model", body)
        for t in body["texts"]:
            self.assertIsNone(re.search(r"\s{2,}", t))
        self.assertNotIn("readable-page-changed", res["snapshot"]["simple-p"]["className"])
        self.assertIn("readable-page-changed", res["snapshot"]["complex-p"]["className"])
        self.assertIn('href="https://example.com/a"', res["snapshot"]["complex-p"]["innerHTML"])

    def test_t3_06_extension_chunking_x_error_surfacing_x_llm_vs_hybrid(self):
        """T3-06: 7 paragraphs (chunks 5+2) hitting HTTP 429 on chunk 2 in llm vs hybrid."""
        paras = "".join(
            f"<p id='p{i}'>Paragraph {i}: {COMPLEX_PROSE_A}</p>" for i in range(7)
        )
        html = f"<!DOCTYPE html><html><body><article>{paras}</article></body></html>"
        mapping = {f"Paragraph {i}: {COMPLEX_PROSE_A}": f"Item {i}: {SIMPLE_PROSE_A}" for i in range(7)}

        # In mode='llm', fail chunk 2 (item 6 -> 6th LLM request) with persistent 429
        self.cluster.mock_state.set_map(mapping)
        for _ in range(5):
            self.cluster.mock_state.enqueue({
                "status": 200,
                "body": {"choices": [{"message": {"content": SIMPLE_PROSE_A}}]},
            })
        self.cluster.mock_state.set_sticky_fault(
            status=429, body={"error": {"message": "Rate limit exceeded on chunk 2"}}, headers={"Retry-After": "0"}
        )

        res_llm = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "apiUrl": self.cluster.base_url}}],
        })
        self.assertFalse(res_llm["actionResults"][0]["success"])
        self.assertIn("Rate limit exceeded on chunk 2", str(res_llm["actionResults"][0].get("error", "")))
        self.assertIsNotNone(res_llm["toastInfo"])
        self.assertIn("error", res_llm["toastInfo"]["className"])
        self.assertNotIn("port 8000", res_llm["toastInfo"]["textContent"].lower())

        # In mode='hybrid', chunk 2 falls back to rules cleanly
        self.cluster.mock_state.reset()
        self.cluster.mock_state.set_map(mapping)
        for _ in range(5):
            self.cluster.mock_state.enqueue({
                "status": 200,
                "body": {"choices": [{"message": {"content": SIMPLE_PROSE_A}}]},
            })
        self.cluster.mock_state.set_sticky_fault(
            status=429, body={"error": {"message": "Rate limit exceeded on chunk 2"}}, headers={"Retry-After": "0"}
        )
        res_hyb = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "hybrid", "apiUrl": self.cluster.base_url}}],
        })
        self.assertTrue(res_hyb["actionResults"][0]["success"])
        self.assertGreaterEqual(res_hyb["actionResults"][0]["stats"]["fallback"], 1)

    def test_t3_07_retry_429_x_batch_x_model_routing(self):
        """T3-07: Groq batch with model='default' + transient 429 on item 2 succeeds with valid model."""
        def on_req(idx, url, body, rec):
            if idx == 2:
                raise _make_urlopen_http_error(
                    url, 429, {"error": {"message": "Transient rate limit"}}, headers={"Retry-After": "0"}
                )
            return _MockHTTPResponse({"choices": [{"message": {"content": SIMPLE_PROSE_A}}]})

        client, captured, p = self._run_groq_probe(on_req)
        with p:
            resp = client.post(
                "/simplify/batch",
                json={"texts": [COMPLEX_PROSE_A, COMPLEX_PROSE_B], "mode": "llm", "model": "default"},
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        data = resp.json()
        self.assertEqual(data["processed"], 2)
        self.assertEqual(data["fallback"], 0)
        self.assertGreaterEqual(len(captured), 3)
        for rec in captured:
            self.assertNotEqual(rec["json"].get("model"), "default")
            self.assertEqual(rec["json"].get("model"), "llama-3.3-70b-versatile")

    def test_t3_08_popup_ui_selection_x_backend_api_contract(self):
        """T3-08: popup.js Tesla-style level cards drive content.js against live uvicorn with locked 'fast' speed."""
        with open(os.path.join(_CHROME_DIR, "popup.html"), "r", encoding="utf-8") as f:
            popup_html = f.read()
        # Combine popup controls + page article in DOM for integrated popup+content VM execution
        combined_html = popup_html.replace("</body>", f"<article><p id='p1'>{COMPLEX_PROSE_A}</p></article></body>")
        self.cluster.mock_state.set_map({COMPLEX_PROSE_A: SIMPLE_PROSE_A})

        res = run_extension_vm({
            "html": combined_html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "loadPopupJs": os.path.join(_CHROME_DIR, "popup.js"),
            "rewriteOrigin": self.cluster.base_url,
            "actions": [
                {"type": "click", "id": "level-card-standard", "waitMs": 20},
                {"type": "click", "id": "btn-toggle-simplification", "waitMs": 200},
            ],
            "inspectIds": ["mode-select", "level-card-standard", "level-card-ultra-easy", "stat-changed", "stat-processed"],
        })
        self.assertEqual(res["snapshot"]["mode-select"]["value"], "llm")
        self.assertIn("active", res["snapshot"]["level-card-standard"]["className"])
        self.assertNotIn("active", res["snapshot"]["level-card-ultra-easy"]["className"])
        batch_reqs = [c for c in res["fetchCalls"] if c["url"].endswith("/simplify/batch")]
        self.assertEqual(len(batch_reqs), 1)
        self.assertEqual(batch_reqs[0]["body"]["mode"], "llm")
        self.assertEqual(batch_reqs[0]["body"]["level"], "balanced")
        self.assertEqual(batch_reqs[0]["body"]["sensitivity"], "subtle")
        self.assertEqual(batch_reqs[0]["body"]["speed"], "fast")
        self.assertNotEqual(batch_reqs[0]["body"].get("model"), "default")
        self.assertEqual(res["snapshot"]["stat-changed"]["textContent"], "1")
        self.assertEqual(res["snapshot"]["stat-processed"]["textContent"], "1")

    def test_t3_09_meaning_check_x_dom_tokens_x_llm_vs_hybrid(self):
        """T3-09: Hallucinated number with valid [[R1X]] token: llm preserves original vs hybrid uses rules."""
        orig = "The system processed 500 packets via [[R1X]]."
        hallucinated = "The system handled 999 packets via [[R1X]]."
        self.cluster.mock_state.set_map({orig: hallucinated})

        s_llm, _, d_llm = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": orig, "mode": "llm"},
        )
        self.assertEqual(s_llm, 200, d_llm)
        self.assertEqual(d_llm["simplified_text"], orig)
        self.assertFalse(d_llm["changed"])
        self.assertTrue(d_llm["fallback_used"])
        self.assertEqual(d_llm["selected_engine"], "llm")

        s_hyb, _, d_hyb = http_json(
            f"{self.cluster.base_url}/simplify",
            method="POST",
            payload={"text": orig, "mode": "hybrid"},
        )
        self.assertEqual(s_hyb, 200, d_hyb)
        self.assertEqual(d_hyb["selected_engine"], "rules")
        self.assertIn("500", d_hyb["simplified_text"])
        self.assertIn("[[R1X]]", d_hyb["simplified_text"])

    def test_t3_10_test_page_html_x_extraction_x_ai_cta(self):
        """T3-10: test-page.html Wikipedia & standard sections extract cleanly and toolbar offers Full AI CTA."""
        with open(os.path.join(_CHROME_DIR, "test-page.html"), "r", encoding="utf-8") as f:
            tp_html = f.read()

        insp = _SimpleHTMLInspector()
        insp.feed(tp_html)
        ai_ctas = [b for b in insp.buttons if "ai" in b["text"].lower() or "llm" in b["id"].lower()]
        self.assertGreater(len(ai_ctas), 0, "test-page.html toolbar must expose a Full AI (llm) CTA button")

        self.cluster.mock_state.set_map({
            WIKI_1_MASKED: WIKI_1_SIMP,
            WIKI_2_MASKED: WIKI_2_SIMP,
            WIKI_3_MASKED: WIKI_3_SIMP,
            WIKI_SPAN_MASKED: WIKI_SPAN_SIMP,
        })
        res = run_extension_vm({
            "html": tp_html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [{"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "apiUrl": self.cluster.base_url}}],
        })
        sent = res["fetchCalls"][0]["body"]["texts"]
        self.assertEqual(len(sent), 4, f"Expected 4 Wikipedia prose paragraphs, got {len(sent)}: {sent}")
        joined = "\n".join(sent)
        for excluded in ("For other solar energy", "Edmond Becquerel", "Contents", "Coordinates:", "Comptes Rendus", "Renewable Energy Topics", "Categories:"):
            self.assertNotIn(excluded, joined)

    # =======================================================================
    # TIER 4: REAL-WORLD APPLICATION SCENARIOS (5 TESTS: T4-01 .. T4-05)
    # =======================================================================

    def test_t4_01_real_world_wikipedia_test_page_article_e2e(self):
        """T4-01: Full Wikipedia Solar Photovoltaics article (test-page.html #section-wiki) E2E."""
        with open(os.path.join(_CHROME_DIR, "test-page.html"), "r", encoding="utf-8") as f:
            tp_html = f.read()

        self.cluster.mock_state.set_map({
            WIKI_1_MASKED: WIKI_1_SIMP,
            WIKI_2_MASKED: WIKI_2_SIMP,
            WIKI_3_MASKED: WIKI_3_SIMP,
            WIKI_SPAN_MASKED: WIKI_SPAN_SIMP,
        })
        res = run_extension_vm({
            "html": tp_html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [
                {"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "sensitivity": "noticeable", "apiUrl": self.cluster.base_url}},
            ],
            "inspectIds": ["wiki-prose-1", "wiki-prose-2", "wiki-prose-3", "wiki-prose-span", "wiki-short-caption"],
        })
        self.assertTrue(res["actionResults"][0]["success"])
        self.assertEqual(res["actionResults"][0]["stats"]["changed"], 4)
        self.assertEqual(len(res["changedEls"]), 4)
        for pid in ("wiki-prose-1", "wiki-prose-2", "wiki-prose-3", "wiki-prose-span"):
            self.assertIn("readable-page-changed", res["snapshot"][pid]["className"])
            self.assertIsNone(re.search(r"\[\[R\d+X\]\]", res["snapshot"][pid]["innerHTML"]))
        self.assertIn('href="https://example.com/silicon"', res["snapshot"]["wiki-prose-1"]["innerHTML"])
        self.assertIn("readable-word-diff", res["snapshot"]["wiki-prose-1"]["innerHTML"])
        self.assertNotIn("readable-page-changed", res["snapshot"]["wiki-short-caption"]["className"])

        # Now verify RESTORE_PAGE restores byte-identical original HTML
        res_restore = run_extension_vm({
            "html": tp_html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [
                {"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "sensitivity": "noticeable", "apiUrl": self.cluster.base_url}},
                {"type": "message", "payload": {"action": "RESTORE_PAGE"}},
            ],
            "inspectIds": ["wiki-prose-1", "wiki-prose-2"],
        })
        self.assertEqual(len(res_restore["changedEls"]), 0)
        self.assertIn("Photovoltaic solar energy systems utilize substantial semiconductor", res_restore["snapshot"]["wiki-prose-1"]["innerHTML"])

    def test_t4_02_real_world_academic_article_with_distractor_containers(self):
        """T4-02: Academic article + teaser <article> + hidden abstract + nav/comments/nested-li distractors."""
        html = f"""<!DOCTYPE html><html><body>
          <nav><p>Global journal header navigation paragraph exceeding sixty characters for distractor verification.</p></nav>
          <article id="teaser-card">
            <p id="teaser-p">Short editorial teaser summarizing distributed systems research across university laboratories today.</p>
          </article>
          <article id="academic-main">
            <header><p>Published in Journal of Distributed Computing, Volume 18, Autumn Issue, Peer Reviewed.</p></header>
            <div style="display:none"><p>Hidden abstract container paragraph with enough prose length to test computed style filtering.</p></div>
            <p id="std-prose-1">{STD_1_MASKED.replace('[[R1X]]', '<a href="https://example.com/consensus">distributed Byzantine fault tolerance</a>').replace('[[R2X]]', '<strong>high-availability quorum mechanisms</strong>')}</p>
            <p id="std-prose-2">{STD_2_MASKED.replace('[[R1X]]', '<em>rigorous regulatory guidelines</em>').replace('[[R2X]]', '<a href="https://example.com/hospital">leading university medical centers</a>')}</p>
            <div id="comments"><p>Reader comment praising the distributed consensus article with plenty of prose words for testing.</p></div>
            <footer><p>Copyright notice and editorial policy statement exceeding sixty characters for footer filtering.</p></footer>
          </article>
        </body></html>"""
        self.cluster.mock_state.set_map({
            STD_1_MASKED: STD_1_SIMP,
            STD_2_MASKED: STD_2_SIMP,
        })
        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [
                {"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "sensitivity": "aggressive", "apiUrl": self.cluster.base_url}},
            ],
            "inspectIds": ["std-prose-1", "std-prose-2"],
        })
        sent = res["fetchCalls"][0]["body"]["texts"]
        self.assertEqual(len(sent), 2, f"Expected only 2 academic paragraphs, got: {sent}")
        self.assertTrue(res["actionResults"][0]["success"])
        self.assertEqual(res["actionResults"][0]["stats"]["changed"], 2)
        self.assertIn('href="https://example.com/consensus"', res["snapshot"]["std-prose-1"]["innerHTML"])
        self.assertIn("<strong>high-availability quorum mechanisms</strong>", res["snapshot"]["std-prose-1"]["innerHTML"])

    def test_t4_03_real_world_multi_chunk_12_paragraph_article_with_transient_429(self):
        """T4-03: 12-paragraph multi-domain article (8 complex + 2 simple + 2 link-only) with mid-batch 429."""
        complex_paras = []
        mapping = {}
        for i in range(8):
            masked = f"Domain study {i}: {DOM_TOKEN_COMPLEX}".replace("[[R2X]]", f"[[R1X]]")
            # Keep 1 link token [[R1X]] per paragraph
            orig_masked = (
                f"Section {i}: The engineering personnel utilized [[R1X]] in order to facilitate "
                f"comprehensive evaluation across distributed regional operational environments."
            )
            simp_masked = (
                f"Section {i}: The skilled engineers used [[R1X]] to help test "
                f"local systems across all regions."
            )
            mapping[orig_masked] = simp_masked
            html_p = (
                f"<p id='c{i}'>Section {i}: The engineering personnel utilized "
                f"<a href='https://example.com/{i}'>system module {i}</a> in order to facilitate "
                f"comprehensive evaluation across distributed regional operational environments.</p>"
            )
            complex_paras.append(html_p)

        mapping[ALREADY_SIMPLE_2] = ALREADY_SIMPLE_2
        mapping[ALREADY_SIMPLE_3] = ALREADY_SIMPLE_3

        html = f"""<!DOCTYPE html><html><body><article>
          {''.join(complex_paras[:4])}
          <p id="s1">{ALREADY_SIMPLE_2}</p>
          <p id="s2">{ALREADY_SIMPLE_3}</p>
          <p id="l1"><a href="/doc1">Explore the comprehensive multi-domain solar engineering technical reference guide online</a></p>
          <p id="l2"><a href="/doc2">Download the complete regulatory compliance handbook for distributed energy resources</a></p>
          {''.join(complex_paras[4:])}
        </article></body></html>"""

        self.cluster.mock_state.set_map(mapping)
        # Note: MockOpenAI receives 10 LLM calls (2 chunks of 5). Inject a transient 429 on 6th LLM call (chunk 2 item 1)
        # Queue 5 normal responses by reading from map? Better: wrap via 200 not needed if we test chunk-level HTTP 429?
        # Wait: openai provider in llm_simplifier.py retries transient 429 inside call_openai_compatible!
        # Let's enqueue 5 normal responses for chunk 1, then one 429 (Retry-After: 0) on call 6, then map handles rest!
        for i in range(4):
            self.cluster.mock_state.enqueue({
                "status": 200,
                "body": {"choices": [{"message": {"content": f"Section {i}: The skilled engineers used [[R1X]] to help test local systems across all regions."}}]},
            })
        self.cluster.mock_state.enqueue({
            "status": 200,
            "body": {"choices": [{"message": {"content": ALREADY_SIMPLE_2}}]},
        })
        self.cluster.mock_state.enqueue({
            "status": 429,
            "body": {"error": {"message": "Rate limit exceeded"}},
            "headers": {"Retry-After": "0"},
        })

        res = run_extension_vm({
            "html": html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [
                {"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "llm", "sensitivity": "aggressive", "apiUrl": self.cluster.base_url}},
            ],
        })
        self.assertEqual(len(res["fetchCalls"]), 2, "10 eligible paragraphs should be sent in 2 chunks (5+5)")
        self.assertEqual(len(res["fetchCalls"][0]["body"]["texts"]), 5)
        self.assertEqual(len(res["fetchCalls"][1]["body"]["texts"]), 5)
        action_res = res["actionResults"][0]
        self.assertTrue(action_res["success"], action_res)
        stats = action_res["stats"]
        self.assertEqual(stats["processed"], 10)
        self.assertEqual(stats["changed"], 8)
        self.assertEqual(stats["unchanged"], 2)
        self.assertEqual(stats["fallback"], 0)
        self.assertGreaterEqual(len(self.cluster.mock_state.snapshot_requests()), 11)

    def test_t4_04_real_world_webpage_fatal_ai_error_surfaces_in_ui(self):
        """T4-04: 17-para webpage hitting fatal 404 after hero chunk halts final chunk in 'llm' vs rules in 'hybrid'."""
        with open(os.path.join(_CHROME_DIR, "popup.html"), "r", encoding="utf-8") as f:
            popup_html = f.read()
        paras = "".join(
            f"<p id='p{i}'>Paragraph {i}: {COMPLEX_PROSE_A}</p>" for i in range(17)
        )
        combined_html = popup_html.replace("</body>", f"<article>{paras}</article></body>")
        mapping = {f"Paragraph {i}: {COMPLEX_PROSE_A}": f"Item {i}: {SIMPLE_PROSE_A}" for i in range(17)}
        self.cluster.mock_state.set_map(mapping)
        # Hero chunk (2 paras) makes 1 packed LLM call; subsequent chunks hit sticky 404
        self.cluster.mock_state.enqueue({
            "status": 200,
            "body": {"choices": [{"message": {"content": json.dumps({"0": f"Item 0: {SIMPLE_PROSE_A}", "1": f"Item 1: {SIMPLE_PROSE_A}"})}}]},
        })
        self.cluster.mock_state.set_sticky_fault(
            status=404, body={"error": {"message": "The model 'bad-model' does not exist"}}
        )

        res_llm = run_extension_vm({
            "html": combined_html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "loadPopupJs": os.path.join(_CHROME_DIR, "popup.js"),
            "rewriteOrigin": self.cluster.base_url,
            "actions": [
                {"type": "click", "id": "btn-toggle-simplification", "waitMs": 300},
            ],
            "inspectIds": ["status-container", "status-message"],
        })
        batch_calls = [c for c in res_llm["fetchCalls"] if c["url"].endswith("/simplify/batch")]
        # 17 paras with hero=2, chunk=5, pipeline=2 -> 4 chunks total (2+5+5+5); chunk 4 must be halted
        self.assertLess(len(batch_calls), 4, "Final chunk must NOT be sent after fatal error in llm mode")
        self.assertIsNotNone(res_llm["toastInfo"])
        self.assertIn("error", res_llm["toastInfo"]["className"])
        self.assertIn("bad-model", res_llm["toastInfo"]["textContent"])
        self.assertNotIn("port 8000", res_llm["toastInfo"]["textContent"].lower())
        self.assertIn("status-error", res_llm["snapshot"]["status-container"]["className"])
        self.assertIn("bad-model", res_llm["snapshot"]["status-message"]["textContent"])

        # Re-run in hybrid mode -> completes all 4 chunks (5+5+5+2) with rule fallback
        self.cluster.mock_state.reset()
        self.cluster.mock_state.set_map(mapping)
        for i in range(5):
            self.cluster.mock_state.enqueue({
                "status": 200,
                "body": {"choices": [{"message": {"content": f"Item {i}: {SIMPLE_PROSE_A}"}}]},
            })
        self.cluster.mock_state.set_sticky_fault(
            status=404, body={"error": {"message": "The model 'bad-model' does not exist"}}
        )
        res_hyb = run_extension_vm({
            "html": combined_html,
            "loadContentJs": os.path.join(_CHROME_DIR, "content.js"),
            "actions": [
                {"type": "message", "payload": {"action": "SIMPLIFY_PAGE", "mode": "hybrid", "apiUrl": self.cluster.base_url}},
            ],
        })
        self.assertEqual(len(res_hyb["fetchCalls"]), 4)
        self.assertTrue(res_hyb["actionResults"][0]["success"])
        self.assertGreaterEqual(res_hyb["actionResults"][0]["stats"]["fallback"], 12)

    @unittest.skipUnless(
        os.environ.get("RUN_LIVE_GROQ_E2E") == "1",
        "Set RUN_LIVE_GROQ_E2E=1 to run live Groq E2E verification against .env GROQ_API_KEY",
    )
    def test_t4_05_real_world_live_groq_e2e_guarded(self):
        """T4-05: Guarded live Groq E2E against running uvicorn api:app with .env GROQ_API_KEY."""
        live_cluster = LiveUvicornCluster(env_overrides={}, use_mock_openai=False)
        live_cluster.start(timeout_s=90.0)
        self.addCleanup(live_cluster.stop)

        hs, _, hd = http_json(f"{live_cluster.base_url}/health")
        self.assertEqual(hs, 200, hd)
        self.assertEqual(hd["provider"], "groq")

        s1, _, d1 = http_json(
            f"{live_cluster.base_url}/simplify",
            method="POST",
            payload={"text": COMPLEX_PROSE_A},
            timeout=30.0,
        )
        self.assertEqual(s1, 200, d1)
        self.assertEqual(d1["selected_engine"], "llm")
        self.assertTrue(d1["changed"])
        self.assertLess(
            d1["simplified_readability"]["flesch_kincaid_grade"],
            d1["original_readability"]["flesch_kincaid_grade"],
        )

        s2, _, d2 = http_json(
            f"{live_cluster.base_url}/simplify/batch",
            method="POST",
            payload={"texts": [WIKI_1_MASKED, ALREADY_SIMPLE_1], "mode": "llm", "sensitivity": "aggressive"},
            timeout=30.0,
        )
        self.assertEqual(s2, 200, d2)
        self.assertEqual(d2["results"][0]["selected_engine"], "llm")
        for tok in ("[[R1X]]", "[[R2X]]", "[[R3X]]"):
            self.assertIn(tok, d2["results"][0]["simplified_text"])
        self.assertFalse(d2["results"][1]["changed"])


if __name__ == "__main__":
    unittest.main()
