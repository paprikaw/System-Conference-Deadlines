from __future__ import annotations

import json
import os
import re
import time
import csv
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

from pydantic import BaseModel
from openai import OpenAI
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode
from threading import Lock
import httpx
from bs4 import BeautifulSoup
from bs4.element import Tag
from dateutil import parser as dateparser
from rich.progress import Progress


class DeadlineMeta(BaseModel):
    name: str
    acronym: str
    year: int
    homepage_url: Optional[str] = None
    deadline: Optional[str] = None
    notification_date: Optional[str] = None
    location: Optional[str] = None


# NOTE: We rely on OpenAI Web Search tool instead of custom scraping.


class Agent:
    _log_lock: Lock = Lock()

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None, verbose: bool = True, allow_upgrade: bool = True):
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OpenAI_KEY"))
        self.model = model or (os.getenv("OPENAI_MODEL") or os.getenv("OPENAI_REASONING_MODEL") or "gpt-4o-mini")
        self.verbose = verbose
        self.allow_upgrade = allow_upgrade
        # track token usage per agent instance
        self._tokens_in: int = 0
        self._tokens_out: int = 0

    def _log(self, *args, **kwargs):
        if not self.verbose:
            return
        from rich import print as rprint
        with Agent._log_lock:
            rprint(*args, **kwargs)

    def _add_tokens(self, input_tokens: Optional[int], output_tokens: Optional[int]):
        try:
            if isinstance(input_tokens, int):
                self._tokens_in += input_tokens
            if isinstance(output_tokens, int):
                self._tokens_out += output_tokens
        except Exception:
            pass

    def _responses_create(self, *, model: str, system: str, user: str, tools: Optional[tuple] = None, context: str = ""):
        """Call OpenAI responses.create with retry/backoff on 429 or rate-limit errors."""
        max_attempts = 5
        last_error: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                if self.verbose:
                    self._log({"prompt_in": {"context": context or "call", "model": model, "system": system, "user": user}})
                resp = self.client.responses.create(
                    model=model,
                    input=[
                        {"role": "system", "content": [{"type": "input_text", "text": system}]},
                        {"role": "user", "content": [{"type": "input_text", "text": user}]},
                    ],
                    tools=tools or (),
                )
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    it = getattr(usage, "input_tokens", None) or getattr(usage, "prompt_tokens", None)
                    ot = getattr(usage, "output_tokens", None) or getattr(usage, "completion_tokens", None)
                    self._add_tokens(it, ot)
                if self.verbose:
                    txt = getattr(resp, "output_text", None)
                    self._log({"prompt_out": {"context": context or "call", "model": model, "text": txt}})
                return resp
            except Exception as e:
                last_error = e
                msg = (str(e) or "").lower()
                status_code = getattr(e, "status_code", None)
                code_attr = getattr(e, "code", None)
                is_rate_limited = status_code == 429 or "rate limit" in msg or (isinstance(code_attr, str) and "rate_limit" in code_attr)
                if is_rate_limited and attempt < max_attempts:
                    # parse suggested wait like "try again in 627ms"
                    wait_seconds = 0.5 * (2 ** (attempt - 1))
                    try:
                        m = re.search(r"try again in\s+(\d+)ms", str(e), flags=re.IGNORECASE)
                        if m:
                            wait_seconds = max(wait_seconds, int(m.group(1)) / 1000.0)
                    except Exception:
                        pass
                    wait_seconds = min(wait_seconds, 15.0)
                    if self.verbose:
                        self._log(f"[yellow]Rate limited[/] context={context} attempt={attempt}/{max_attempts} wait={wait_seconds:.2f}s")
                    time.sleep(wait_seconds)
                    continue
                raise
        if last_error:
            raise last_error
        raise RuntimeError("OpenAI responses.create failed without raising an error")

    @staticmethod
    def _as_str(val: Any) -> Optional[str]:
        """Best-effort normalization of heterogeneous values into a compact string."""
        if val is None:
            return None
        if isinstance(val, str):
            return val.strip()
        if isinstance(val, (int, float, bool)):
            return str(val)
        if isinstance(val, dict):
            for key in ("url", "href", "link"):
                if key in val and isinstance(val[key], (str, int, float)):
                    return str(val[key])
            parts: List[str] = []
            for key in ("venue", "city", "state", "region", "country"):
                v = val.get(key)
                if isinstance(v, (str, int, float)) and str(v).strip():
                    parts.append(str(v).strip())
            if parts:
                return ", ".join(parts)
            return ", ".join(f"{k}:{v}" for k, v in val.items())
        if isinstance(val, (list, tuple, set)):
            items: List[str] = []
            for x in val:
                s = Agent._as_str(x)
                if s:
                    items.append(s)
            return ", ".join(items)
        return str(val)

    @staticmethod
    def _pick_nearest_date(value: Any, *, allow_past_same_year: bool = True) -> Optional[str]:
        """Selects the nearest relevant date string from a value or list of values.
        Future dates are preferred; if none, pick the most recent past within current year if allowed.
        Returns ISO-8601 string if parsed; otherwise None.
        """
        if value is None:
            return None
        candidates: List[str] = []
        if isinstance(value, (list, tuple, set)):
            for x in value:
                s = Agent._as_str(x)
                if s:
                    candidates.append(s)
        else:
            s = Agent._as_str(value)
            if s:
                parts = re.split(r"[\n;\|]|\bor\b|\band\b|,", s, flags=re.IGNORECASE)
                for p in parts:
                    if p and p.strip():
                        candidates.append(p.strip())
        parsed: List[Tuple[datetime, str]] = []
        for cand in candidates:
            try:
                dt = dateparser.parse(cand, fuzzy=True)
                if dt:
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    parsed.append((dt, cand))
            except Exception:
                continue
        if not parsed:
            return None
        now = datetime.now(timezone.utc)
        future = sorted([(dt, s) for dt, s in parsed if dt >= now], key=lambda x: x[0])
        if future:
            dt = future[0][0]
        else:
            if not allow_past_same_year:
                return None
            past_same_year = [(dt, s) for dt, s in parsed if dt.year == now.year and dt < now]
            if not past_same_year:
                return None
            dt = sorted(past_same_year, key=lambda x: x[0])[-1][0]
        if dt.hour == 0 and dt.minute == 0 and dt.second == 0:
            return dt.date().isoformat()
        return dt.isoformat()

    @staticmethod
    def _ensure_aoe(s: Optional[str]) -> Optional[str]:
        """If datetime string lacks time, assume 23:59 AoE (-12:00)."""
        if not s:
            return s
        if 'T' not in s:
            return s + 'T23:59:00-12:00'
        if re.match(r"^\d{4}-\d{2}-\d{2}T00:00:00(Z|\+00:00)?$", s):
            return s.replace("T00:00:00", "T23:59:00-12:00").replace("Z", "")
        return s

    def _normalize_url(self, s: Optional[str]) -> Optional[str]:
        if not s:
            return None
        txt = str(s).strip()
        # Extract first http(s) URL in the text (handles markdown or extra text)
        m = re.search(r"https?://[^\s)\]]+", txt)
        if not m:
            return None
        url = m.group(0)
        try:
            parts = urlparse(url)
            # Drop utm_* tracking params
            q = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not k.lower().startswith("utm_")]
            clean = parts._replace(query=urlencode(q))
            return urlunparse(clean)
        except Exception:
            return url

    def _focused_fetch(self, name: str, acronym: str, year: int, *, model: Optional[str] = None) -> Dict[str, Any]:
        sys = (
            "You are a precise research assistant."
            " Return ONLY the official homepage URL and the Full Paper submission deadline for the relevant edition."
            " Accuracy over recency: never guess or substitute other dates."
        )
        today_iso = datetime.now(timezone.utc).date().isoformat()
        schema = {
            "type": "object",
            "properties": {
                "homepage_url": {"type": "string"},
                "submission_deadline": {"type": "string"},
                "abstract_deadline": {"type": "string"}
            },
            "required": ["homepage_url"],
            "additionalProperties": False,
        }
        prompt = (
            f"Conference: {name} ({acronym})\n"
            f"Edition year hint: {year}.\n"
            f"Today (UTC): {today_iso}.\n"
            "Instructions:\n"
            "- Use web_search to find the official homepage. Prefer official domains (conference site, ACM, IEEE, USENIX).\n"
            "- Extract ONLY the Full Paper (or Paper) submission deadline. EXCLUDE acceptance/notification/camera-ready/registration.\n"
            "- If multiple submission cycles exist, choose the nearest FUTURE submission; sometimes you can found the current year's conference homepage but the conference has passed, if found, should also check if the next year's conference page exists. if the next year's conference page is not exist, choose the most recent PAST submission within the current calendar year in the current year's conference page. You should always prioritize the accuracy, Never guessing and replace with a wrong date.\n"
            "- If you cannot find the submission deadline in anyway(even in the last year's conference page), leave submission_deadline empty rather than guessing.\n"
            "- Output format requirements (STRICT):\n"
            "  * Return EXACTLY a single JSON object. No prose, no markdown.\n"
            "  * Keys: homepage_url, submission_deadline, abstract_deadline (optional).\n"
            "  * homepage_url: a single absolute https URL string. No markdown, no anchors, no extra text, no query tracking.\n"
            "  * submission_deadline / abstract_deadline: ISO-8601 string. If time omitted on the site, assume 23:59 AoE (-12:00).\n"
        )
        try:
            mdl = model or self.model
            resp = self._responses_create(model=mdl, system=sys, user=prompt, tools=({"type": "web_search"},), context="focused_fetch")
            if self.verbose:
                usage = getattr(resp, "usage", None)
                it = getattr(usage, "input_tokens", None) or getattr(usage, "prompt_tokens", None) if usage else None
                ot = getattr(usage, "output_tokens", None) or getattr(usage, "completion_tokens", None) if usage else None
                self._log(f"[magenta]Focused fetch[/]: model={mdl} in={it} out={ot}")
                self._add_tokens(it, ot)
            txt = getattr(resp, "output_text", None)
            if not txt:
                parts = getattr(resp, "output", None)
                if parts and isinstance(parts, list):
                    buf = []
                    for p in parts:
                        for c in p.get("content", []) or []:
                            t = c.get("text") or c.get("output_text")
                            if t:
                                buf.append(t)
                    txt = "\n".join(buf).strip()
            if not txt:
                return {}
            if self.verbose:
                self._log({
                    "prompt_out": {
                        "context": "focused_fetch",
                        "model": mdl,
                        "text": txt,
                    }
                })
            try:
                data = json.loads(txt)
            except Exception:
                cleaned = txt.strip()
                if cleaned.startswith("```"):
                    cleaned = re.sub(r"^```[a-zA-Z0-9_-]*", "", cleaned)
                    if cleaned.endswith("```"):
                        cleaned = cleaned[:-3]
                start = cleaned.find("{")
                end = cleaned.rfind("}")
                if start != -1 and end != -1 and end > start:
                    blob = cleaned[start : end + 1]
                    data = json.loads(blob)
                else:
                    data = {}
            if not isinstance(data, dict):
                return {}
            if self.verbose:
                self._log({"focused_result": data})
            return data
        except Exception:
            return {}

    def extract_metadata(self, name: str, acronym: str, year: int) -> DeadlineMeta:
        sys = (
            "You are an expert academic conference research agent."
            " Your task: use the web search tool to find the official conference homepage for the relevant edition, then extract homepage URL and submission-related deadline(s)."
            " Accuracy first: only return dates explicitly labeled as Abstract Submission or Full Paper Submission."
            " Do NOT use acceptance/notification/camera-ready/registration as substitutes."
        )

        json_contract = {
            "type": "object",
            "properties": {
                "homepage_url": {"type": "string"},
                "abstract_deadline": {"type": "string"},
                "submission_deadline": {"type": "string"},
                "notification_date": {"type": "string"},
                "location": {"type": "string"},
            },
            "required": ["homepage_url", "submission_deadline"],
            "additionalProperties": False,
        }
        today_iso = datetime.now(timezone.utc).date().isoformat()
        prompt = (
            f"Conference: {name} ({acronym})\n"
            f"Edition year hint: {year}.\n"
            f"Today (UTC): {today_iso}.\n"
            "Instructions:\n"
            "- Find the official homepage for the upcoming or current edition around the given year (prefer official domains; ACM/IEEE/USENIX if applicable).\n"
            "- Extract Abstract Submission and Full Paper Submission only if explicitly shown.\n"
            "- If multiple submission cycles exist, choose the nearest FUTURE submission; sometimes you can found the current year's conference homepage but the conference has passed, if found, should also check if the next year's conference page exists. if the next year's conference page is not exist, choose the most recent PAST submission within the current calendar year in the current year's conference page. You should always prioritize the accuracy, Never guessing and replace with a wrong date.\n"
            "- If the homepage lacks dates, locate an 'Important Dates' or 'CFP/Call for Papers' page on the same domain.\n"
            "- Output format requirements (STRICT):\n"
            "  * Return EXACTLY a single JSON object. No prose, no markdown, no comments.\n"
            "  * Keys allowed: homepage_url, submission_deadline, abstract_deadline, notification_date, location.\n"
            "  * homepage_url: a single absolute https URL string. No markdown or additional text.\n"
            "  * submission_deadline / abstract_deadline / notification_date: ISO-8601 string. If time omitted, assume 23:59 AoE (-12:00).\n"
            "  * If submission_deadline exists, include abstract_deadline when it exists separately on the site.\n"
        )

        # helper to run one model attempt and return (data, debug)
        def _run_once(model_name: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
            debug: Dict[str, Any] = {"model": "gpt-5", "input_tokens": None, "output_tokens": None}
            resp = None
            try:
                resp = self._responses_create(model="gpt-5", system=sys, user=prompt, tools=({"type": "web_search"},), context="extract_metadata")
                # tokens
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    try:
                        # Try dataclass-like access
                        it = getattr(usage, "input_tokens", None) or getattr(usage, "prompt_tokens", None)
                        ot = getattr(usage, "output_tokens", None) or getattr(usage, "completion_tokens", None)
                        debug["input_tokens"] = it
                        debug["output_tokens"] = ot
                        self._add_tokens(it, ot)
                    except Exception:
                        pass
                txt = getattr(resp, "output_text", None)
                if not txt:
                    parts = getattr(resp, "output", None)
                    if parts and isinstance(parts, list):
                        buf = []
                        for p in parts:
                            for c in p.get("content", []) or []:
                                t = c.get("text") or c.get("output_text")
                                if t:
                                    buf.append(t)
                        txt = "\n".join(buf).strip()
                debug["output_preview"] = (txt or "")[:500]
                if not txt:
                    return None, debug
                if self.verbose:
                    self._log({
                        "prompt_out": {
                            "context": "extract_metadata",
                            "model": "gpt-5",
                            "text": txt,
                        }
                    })

                data = None
                try:
                    data = json.loads(txt)
                except Exception:
                    cleaned = txt.strip()
                    if cleaned.startswith("```"):
                        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*", "", cleaned)
                        if cleaned.endswith("```"):
                            cleaned = cleaned[:-3]
                    start = cleaned.find("{")
                    end = cleaned.rfind("}")
                    if start != -1 and end != -1 and end > start:
                        blob = cleaned[start:end+1]
                        data = json.loads(blob)
                if not isinstance(data, dict):
                    return None, debug
                return data, debug
            except Exception as e:
                # Capture detailed API error context (insufficient_quota, auth, rate limit, etc.)
                err: Dict[str, Any] = {"type": e.__class__.__name__, "message": str(e)}
                try:
                    status_code = getattr(e, "status_code", None)
                    if status_code is None:
                        # Some exceptions expose response.status_code
                        resp_obj = getattr(e, "response", None)
                        if resp_obj is not None:
                            status_code = getattr(resp_obj, "status_code", None)
                    if status_code is not None:
                        err["status_code"] = status_code
                except Exception:
                    pass
                try:
                    code_attr = getattr(e, "code", None)
                    if code_attr:
                        err["code"] = code_attr
                except Exception:
                    pass
                # Hint for common quota/auth issues
                msg_low = (str(e) or "").lower()
                if "insufficient_quota" in msg_low or "insufficient quota" in msg_low or "account is out of quota" in msg_low:
                    err["hint"] = "OpenAI 余额/配额不足 (insufficient_quota)"
                elif "authentication" in msg_low or "invalid api key" in msg_low:
                    err["hint"] = "鉴权失败 (检查 OPENAI_API_KEY)"
                elif "rate limit" in msg_low or "429" in msg_low:
                    err["hint"] = "触发限流 (稍后重试或降低并发)"
                debug["error"] = err
                if self.verbose:
                    self._log({"api_error": {"conference": f"{name} ({acronym})", **err}})
                return None, debug

        # Single-model path (gpt-5 only)
        best_data: Optional[Dict[str, Any]] = None
        last_debug: Dict[str, Any] = {}
        if self.verbose:
            self._log(f"[yellow]Processing[/]: {name} ({acronym}) year={year}")
        data, dbg = _run_once("gpt-5")
        last_debug = dbg
        if self.verbose:
            self._log(f"[cyan]Model[/]: {dbg.get('model')} in={dbg.get('input_tokens')} out={dbg.get('output_tokens')}")
        if not isinstance(data, dict):
            if self.verbose:
                self._log(f"[red]FAIL[/] {name} ({acronym}) reason=api_or_parse_error debug={last_debug}")
            return DeadlineMeta(name=name, acronym=acronym, year=year)

            # Normalize string-like fields
            string_fields = [
                "homepage_url",
                "abstract_deadline",
                "submission_deadline",
                "notification_date",
                "location",
            ]
            for k in string_fields:
                if k in data and data[k] is not None and not isinstance(data[k], str):
                    data[k] = Agent._as_str(data[k])

            # Choose nearest valid dates for each date-like field
            for k in ("abstract_deadline", "submission_deadline", "notification_date"):
                if k in data and data[k]:
                    data[k] = Agent._pick_nearest_date(data[k], allow_past_same_year=True)

            # Ensure AoE time for deadlines missing explicit time component
            if data.get("submission_deadline"):
                data["submission_deadline"] = Agent._ensure_aoe(data["submission_deadline"])  
            if data.get("abstract_deadline"):
                data["abstract_deadline"] = Agent._ensure_aoe(data["abstract_deadline"])  

            # Normalize and validate homepage_url
            orig_url = data.get("homepage_url")
            norm_url = self._normalize_url(orig_url)
            data["homepage_url"] = norm_url
            url_ok = norm_url is not None

            # Heuristic sanity check: submission should be before notification
            def _parse_dt(s: Optional[str]) -> Optional[datetime]:
                try:
                    if not s:
                        return None
                    return dateparser.parse(s)
                except Exception:
                    return None

            sub_dt = _parse_dt(data.get("submission_deadline"))
            noti_dt = _parse_dt(data.get("notification_date"))
            suspicious = False
            if not sub_dt and noti_dt:
                suspicious = True
            if sub_dt and noti_dt and sub_dt >= noti_dt:
                suspicious = True

            # Attempt to repair using lightweight scraper when suspicious
            if suspicious and norm_url:
                if self.verbose:
                    self._log("[yellow]Sanity check[/]: submission >= notification or missing → attempting scrape fix…")
                scraped = self._scrape_deadlines(norm_url)
                if isinstance(scraped, dict):
                    # prefer scraped submission/notification if present and more sensible
                    s_sub = scraped.get("submission_deadline")
                    s_not = scraped.get("notification_date")
                    s_sub_dt = _parse_dt(s_sub)
                    s_not_dt = _parse_dt(s_not)
                    changed = False
                    if s_sub_dt and (not sub_dt or (noti_dt and s_sub_dt < noti_dt)):
                        data["submission_deadline"] = Agent._ensure_aoe(s_sub)
                        changed = True
                    if s_not_dt and (not noti_dt or (sub_dt and s_not_dt > sub_dt)):
                        data["notification_date"] = Agent._ensure_aoe(s_not)
                        changed = True
                    if self.verbose and changed:
                        self._log({"scrape_fix": {"submission_deadline": data.get("submission_deadline"), "notification_date": data.get("notification_date")}})

            # Enforce: if submission exists, abstract must exist. Try focused fetch merge first.
            if data.get("submission_deadline") and not data.get("abstract_deadline"):
                if self.verbose:
                    self._log("submission present but abstract missing → confirming if separate abstract exists…")
                fix = self._focused_fetch(name, acronym, year, model="gpt-5")
                if isinstance(fix, dict) and fix.get("abstract_deadline"):
                    data["abstract_deadline"] = Agent._pick_nearest_date(fix.get("abstract_deadline"), allow_past_same_year=True)

            # Validate result
            valid = bool(url_ok and (data.get("abstract_deadline") or data.get("submission_deadline")))

            if self.verbose:
                self._log({"normalized": data, "valid": valid})
            if not valid:
                # No point retrying another model; continue with empty result
                if self.verbose:
                    has_dates = bool(data.get("abstract_deadline") or data.get("submission_deadline"))
                    self._log(
                        f"[red]FAIL[/] {name} ({acronym}) reason=invalid_result url_ok={url_ok} has_dates={has_dates}"
                    )
                return DeadlineMeta(name=name, acronym=acronym, year=year)

        best_data = data
        data = best_data
        # Finalize single deadline selection: prefer paper submission over abstract
        final_deadline = data.get("submission_deadline") or data.get("abstract_deadline")
        if self.verbose:
            self._log(
                f"[green]SUCCESS[/] {name} ({acronym}) deadline={final_deadline} homepage={data.get('homepage_url')}"
            )
        return DeadlineMeta(
            name=name,
            acronym=acronym,
            year=year,
            homepage_url=data.get("homepage_url"),
            deadline=final_deadline,
            notification_date=data.get("notification_date"),
            location=data.get("location"),
        )

    def _scrape_deadlines(self, homepage_url: str) -> Dict[str, Optional[str]]:
        """Best-effort HTML scrape to find abstract/submission/notification dates.
        Scans homepage and up to a few likely subpages (important dates / cfp / submission).
        """
        def absolutize(url: str, base: str) -> str:
            try:
                from urllib.parse import urljoin
                return urljoin(base, url)
            except Exception:
                return url

        keywords = [
            "important", "dates", "cfp", "call-for-papers", "call for papers", "submission", "submissions"
        ]
        seen = set()
        queue = [homepage_url]
        results: Dict[str, List[str]] = {"abstract": [], "submission": [], "notification": []}
        try:
            with httpx.Client(timeout=10.0, follow_redirects=True, headers={"User-Agent": "deadline-agent/0.1"}) as client:
                # fetch homepage
                r = client.get(homepage_url)
                if r.status_code // 100 != 2:
                    return {}
                seen.add(homepage_url)
                soup = BeautifulSoup(r.text, "lxml")
                # find candidate links
                links: List[str] = []
                for a in soup.find_all("a", href=True):
                    if not isinstance(a, Tag):
                        continue
                    href_val = a.get("href")
                    if not isinstance(href_val, str):
                        continue
                    text_str = a.get_text() or ""
                    text_l = text_str.lower()
                    href_l = href_val.lower()
                    if any(k in text_l or k in href_l for k in keywords):
                        full = absolutize(href_val, homepage_url)
                        links.append(full)
                # limit to a few pages
                for url in links[:3]:
                    if url in seen:
                        continue
                    seen.add(url)
                    try:
                        rr = client.get(url)
                        if rr.status_code // 100 != 2:
                            continue
                    except Exception:
                        continue
                    page = rr.text
                    # simple line-based scan
                    for line in page.splitlines():
                        low = line.lower()
                        target = None
                        if any(t in low for t in ["full paper submission", "paper submission", "submission deadline"]):
                            target = "submission"
                        elif "abstract" in low and "submission" in low:
                            target = "abstract"
                        elif "notification" in low:
                            target = "notification"
                        if not target:
                            continue
                        # extract date-like substring
                        try:
                            dt = dateparser.parse(line, fuzzy=True)
                            if dt:
                                # store original line or normalized date text
                                results[target].append(line.strip())
                        except Exception:
                            continue
                out: Dict[str, Optional[str]] = {}
                # pick nearest with our chooser
                for key_map, out_key in (("abstract", "abstract_deadline"), ("submission", "submission_deadline"), ("notification", "notification_date")):
                    vals = results.get(key_map) or []
                    if vals:
                        chosen = Agent._pick_nearest_date(vals, allow_past_same_year=True)
                        if chosen:
                            out[out_key] = chosen
                return out
        except Exception:
            return {}

def run_batch(input_csv: str, output_csv: str, year: Optional[int] = None, model: Optional[str] = None, verbose: bool = False, workers: int = 10, allow_upgrade: bool = False):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    items: List[Dict[str, str]] = []
    with open(input_csv, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            items.append(row)

    if year is None:
        from datetime import datetime
        year = datetime.utcnow().year

    # Process concurrently
    rows: List[DeadlineMeta] = [None] * len(items)  # type: ignore
    def work(i: int, row: Dict[str, str]) -> Tuple[int, DeadlineMeta]:
        local_agent = Agent(model=model, verbose=verbose, allow_upgrade=allow_upgrade)
        # Accept both {name, Name} and {title, Title} as conference name
        name = (
            row.get("name")
            or row.get("Name")
            or row.get("title")
            or row.get("Title")
            or ""
        )
        acronym = row.get("acronym") or row.get("Acronym") or ""
        if verbose:
            from rich import print as rprint
            rprint(f"[bold]>>> Processing[/] {name} ({acronym}) target_year={int(row.get('core_year') or year)}")
        meta = local_agent.extract_metadata(name=name, acronym=acronym, year=int(row.get("core_year") or year))
        if verbose:
            from rich import print as rprint
            rprint(f"[blue]Tokens[/] {name} ({acronym}) in={local_agent._tokens_in} out={local_agent._tokens_out}")
        return i, meta

    progress_ctx = Progress() if not verbose else None
    # success/fail tracking
    success_names: List[str] = []
    failure_names: List[str] = []
    try:
        if progress_ctx:
            progress_ctx.start()
            task = progress_ctx.add_task("Collecting", total=len(items))
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(items)))) as ex:
            futures = {ex.submit(work, i, row): i for i, row in enumerate(items)}
            for f in as_completed(futures):
                try:
                    i, meta = f.result()
                except Exception as e:
                    # Insert an empty row on failure to keep order
                    i = futures[f]
                    meta = DeadlineMeta(name=items[i].get("name", ""), acronym=items[i].get("acronym", ""), year=int(items[i].get("core_year") or year))
                    if verbose:
                        from rich import print as rprint
                        rprint(f"[red]FAIL[/] {meta.name} ({meta.acronym}) reason=worker_exception err={e}")
                rows[i] = meta
                # classify success/failure for summary
                ok = bool(getattr(meta, "homepage_url", None) or getattr(meta, "deadline", None))
                target_name = meta.name or (items[i].get("Title") or items[i].get("name") or "")
                if ok:
                    success_names.append(target_name)
                else:
                    failure_names.append(target_name)
                if progress_ctx:
                    progress_ctx.advance(task)
    except KeyboardInterrupt:
        # Best-effort cancellation and graceful shutdown
        pass
    finally:
        if progress_ctx:
            progress_ctx.stop()

    # Backfill any missing rows (e.g., interrupted execution) with empty records to avoid None writes
    safe_rows: List[DeadlineMeta] = []
    for i, m in enumerate(rows):
        if isinstance(m, DeadlineMeta):
            safe_rows.append(m)
        else:
            r = items[i]
            safe_rows.append(
                DeadlineMeta(
                    name=(r.get("name") or r.get("Name") or r.get("title") or r.get("Title") or ""),
                    acronym=(r.get("acronym") or r.get("Acronym") or ""),
                    year=int(r.get("core_year") or year),
                )
            )

    # write CSV
    fieldnames = list(DeadlineMeta.model_fields.keys())
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for m in safe_rows:
            w.writerow(m.model_dump())

    # summary
    try:
        from rich import print as rprint
        total = len(items)
        rprint(
            f"[bold]Summary[/] total={total} success={len(success_names)} fail={len(failure_names)}"
        )
        if failure_names:
            show = ", ".join(x for x in failure_names[:10] if x)
            more = "" if len(failure_names) <= 10 else f" (+{len(failure_names)-10} more)"
            rprint(f"[yellow]Failed[/]: {show}{more}")
    except Exception:
        pass


__all__ = ["DeadlineMeta", "run_batch", "Agent"]
