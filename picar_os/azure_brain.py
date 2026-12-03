"""Driver agent on Azure OpenAI (works on an Azure for Students subscription).

Same tools, same safety layers and the same tool executor (AgentTools) as the Claude
driver - only the model API differs. Uses the Azure OpenAI v1 Chat Completions API:

    POST https://<resource>.openai.azure.com/openai/v1/chat/completions
    api-key: <Azure AI services key>
    {"model": "<deployment name>", "messages": [...], "tools": [...], "reasoning_effort": "none"}

Camera images from the `look` tool are passed as an image_url user message right after
the tool results (tool messages themselves are text-only in this API).
"""
from __future__ import annotations

import json
import logging
import time

import requests

from . import secrets

log = logging.getLogger(__name__)
MAX_STEPS = 10
MAX_HISTORY = 48
TIMEOUT_S = 45
RETRY_STATUS = (429, 500, 502, 503, 504)   # transient: one retry after a short wait
MAX_RETRY_WAIT_S = 5.0


class AzureBrainError(RuntimeError):
    pass


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t.get("input_schema", {"type": "object", "properties": {}})}}
            for t in tools]


class AzureBrainAgent:
    def __init__(self, tools, store, memory, system_prompt: str, tool_defs: list[dict]) -> None:
        self.tools, self.store, self.memory = tools, store, memory
        self.system_prompt = system_prompt
        self.tool_defs = to_openai_tools(tool_defs)
        self.messages: list[dict] = []
        self.session = requests.Session()

    # ------------------------------------------------------------- config
    def key(self) -> str | None:
        return secrets.get("azure_openai_key") or secrets.get("azure_ai_key")

    def configured(self) -> bool:
        s = self.store.s
        return bool(s.azure_openai_endpoint and s.azure_openai_deployment and self.key())

    @property
    def model_label(self) -> str:
        return f"Azure OpenAI ({self.store.s.azure_openai_deployment})"

    def reset(self) -> None:
        self.messages = []

    def _system(self) -> dict:
        text = self.system_prompt
        if self.memory.notes:
            text += "\n\nThings the user asked you to remember:\n- " + "\n- ".join(self.memory.notes)
        return {"role": "system", "content": text}

    def _send(self, url: str, body: dict) -> requests.Response:
        try:
            return self.session.post(url, headers={"api-key": self.key(), "Content-Type": "application/json"},
                                     json=body, timeout=TIMEOUT_S)
        except requests.RequestException as exc:
            raise AzureBrainError(f"no connection to Azure OpenAI ({exc.__class__.__name__})") from exc

    @staticmethod
    def _retry_after(r: requests.Response) -> float:
        try:
            wait = float((getattr(r, "headers", None) or {}).get("retry-after", 1.0))
        except (TypeError, ValueError):
            wait = 1.0
        return max(0.0, min(MAX_RETRY_WAIT_S, wait)) if wait == wait else 1.0

    def _post(self, messages: list[dict]) -> dict:
        s = self.store.s
        body = {"model": s.azure_openai_deployment, "messages": messages, "tools": self.tool_defs,
                "max_completion_tokens": 2000}
        if s.azure_brain_effort != "default":
            body["reasoning_effort"] = s.azure_brain_effort
        url = s.azure_openai_endpoint.rstrip("/") + "/openai/v1/chat/completions"
        r = self._send(url, body)
        if r.status_code == 400 and "reasoning_effort" in r.text and "reasoning_effort" in body:
            body.pop("reasoning_effort")           # model without reasoning controls: retry plainly
            r = self._send(url, body)
        if r.status_code in RETRY_STATUS and not self.tools.abort.is_set():
            time.sleep(self._retry_after(r))       # rate limit / transient outage: one more try
            if not self.tools.abort.is_set():
                r = self._send(url, body)
        if not r.ok:
            hint = {401: "the key was rejected", 404: "deployment or endpoint not found",
                    429: "rate limit or quota reached - try again shortly"}.get(r.status_code, "")
            try:
                err = r.json().get("error")
                detail = str(err.get("message", "") if isinstance(err, dict) else err or "")[:200]
            except (ValueError, AttributeError):
                detail = r.text[:200]
            raise AzureBrainError(f"Azure OpenAI HTTP {r.status_code} {hint} {detail}".strip())
        try:
            data = r.json()
            choice = data["choices"][0]
            if not isinstance(choice.get("message"), dict):
                raise TypeError("no message")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise AzureBrainError("Azure OpenAI returned an unreadable response") from exc
        return data

    # ------------------------------------------------------------- loop
    def respond(self, text: str, on_text, on_tool) -> str:
        if not self.configured():
            raise AzureBrainError("Azure OpenAI is not configured")
        if len(self.messages) > MAX_HISTORY:
            self.messages = []
        state = json.dumps(self.tools.status_dict())
        self.messages.append({"role": "user", "content": f"{text}\n\n<car_state>{state}</car_state>"})
        final = ""
        for _ in range(MAX_STEPS):
            data = self._post([self._system()] + self.messages)
            choice = data["choices"][0]
            msg = choice["message"]
            if choice.get("finish_reason") == "content_filter":
                final = "Sorry, I can't help with that."
                on_text(final)
                self.messages.append({"role": "assistant", "content": final})
                break
            calls = msg.get("tool_calls") or []
            entry = {"role": "assistant", "content": msg.get("content") or ""}
            if calls:
                entry["tool_calls"] = calls
            self.messages.append(entry)
            said = (msg.get("content") or "").strip()
            if said:
                final = said
                on_text(said)
            if not calls:
                break
            images = []
            for call in calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    if not isinstance(args, dict):
                        raise ValueError
                except ValueError:
                    content, err = f"Invalid arguments for {name}: expected a JSON object.", True
                    args = {}
                else:
                    if self.tools.abort.is_set():
                        content, err = "Cancelled: the emergency stop was pressed.", True
                    else:
                        content, err = self.tools.run(name, args)
                if isinstance(content, list):          # image + text from `look`
                    text_part = " ".join(b.get("text", "") for b in content if b.get("type") == "text")
                    for b in content:
                        if b.get("type") == "image":
                            src = b["source"]
                            images.append(f"data:{src['media_type']};base64,{src['data']}")
                    content = text_part + " (The camera image follows in the next message.)"
                on_tool(name, args, content if isinstance(content, str) else "(camera image)", not err)
                self.messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                      "content": ("ERROR: " if err else "") + str(content)})
            if images:
                self.messages.append({"role": "user", "content": [{"type": "text", "text": "Camera image from look:"}]
                                      + [{"type": "image_url", "image_url": {"url": u, "detail": "low"}} for u in images]})
            if self.tools.abort.is_set():
                break
        return final
