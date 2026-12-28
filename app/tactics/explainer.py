"""Coaching explanations.

The default explainer is template-based and deterministic. An optional local
language model (an Ollama-compatible HTTP endpoint on localhost) can *rephrase*
the deterministic explanation; it receives only the engine's outputs, its reply
is rejected if it introduces numbers that were not in the input, and it can
never change the state, confidence or recommendations. It is disabled by
default and no cloud service is used.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import urllib.request
from typing import Optional
from urllib.parse import urlparse

from app.common.models import Recommendation
from app.tactics.maneuver_engine import ManeuverDef, ManeuverState, ManeuverStatus

log = logging.getLogger(__name__)

_NUM = re.compile(r"\d+(?:\.\d+)?")


def explain(status: ManeuverStatus, definition: ManeuverDef, recs: list[Recommendation],
            learning_mode: bool = False) -> str:
    lines = [f"{definition.name} -- {status.state.value}"]
    if status.state is ManeuverState.UNCERTAIN:
        lines.append(status.instruction)
    else:
        lines.append(f"Phase {status.phase_index + 1}/{len(status.phases)}: {status.phase_name}. {status.instruction}")
        if status.why:
            lines.append(f"Why: {status.why}")
    if status.conditions and status.state not in (ManeuverState.COMPLETE,):
        waiting = [c for c in status.conditions if c.result is not True]
        if waiting:
            lines.append("Waiting for: " + "; ".join(f"{c.text} (now {c.observed})" for c in waiting[:3]))
    if recs:
        top = recs[0]
        lines.append(f"Coach: {top.action}")
    if learning_mode:
        lines.append("")
        lines.append(f"Purpose: {definition.purpose}")
        lines.append("Phases: " + " -> ".join(p.name for p in definition.phases))
        if definition.precondition_text:
            lines.append("Use it when: " + "; ".join(definition.precondition_text))
        if definition.common_mistakes:
            lines.append("Common mistakes: " + "; ".join(definition.common_mistakes))
        rec = definition.recovery.get("instruction")
        if rec:
            lines.append(f"If it goes wrong: {rec}")
        if definition.uncertainty_notes:
            lines.append("Limits of what KAGE can see: " + "; ".join(definition.uncertainty_notes))
    return "\n".join(lines)


def validate_rephrase(source: str, candidate: str) -> bool:
    """Reject LLM output that invents numbers or is empty/oversized."""
    if not candidate or len(candidate) > 3 * len(source) + 200:
        return False
    src_nums = set(_NUM.findall(source))
    return all(n in src_nums for n in _NUM.findall(candidate))


class LocalLlmRephraser:
    """Asynchronously rephrases explanations with a localhost-only model."""

    def __init__(self, endpoint: str, model: str, timeout_s: float = 6.0) -> None:
        host = urlparse(endpoint).hostname or ""
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Only a local (localhost) model endpoint is allowed")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout_s
        self._busy = False
        self._last_source = ""
        self.result: Optional[str] = None
        self.status = "idle"

    def request(self, source: str) -> None:
        if self._busy or source == self._last_source:
            return
        self._busy = True
        self._last_source = source
        threading.Thread(target=self._run, args=(source,), name="llm", daemon=True).start()

    def _run(self, source: str) -> None:
        prompt = ("Rephrase this flight-training coaching note in two short, friendly sentences. "
                  "Do not add any numbers, facts, targets or advice that are not present.\n\n" + source)
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False}).encode()
        try:
            req = urllib.request.Request(self.endpoint + "/api/generate", body,
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                text = json.loads(resp.read().decode()).get("response", "").strip()
            if validate_rephrase(source, text):
                self.result, self.status = text, "ok"
            else:
                self.result, self.status = None, "rejected (introduced unsupported content)"
        except Exception as exc:  # noqa: BLE001
            self.result, self.status = None, f"unavailable: {exc}"
        finally:
            self._busy = False
