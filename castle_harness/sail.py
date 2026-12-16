"""Budgeted SAIL Chat Completions transport used by actors and reflectors."""

import base64
import io
import json
import os
import sqlite3
import uuid
from pathlib import Path
from urllib import error, request
from PIL import Image

from castle_harness.backends import EpisodeTokenLimit, OpenAIBackend

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
ENDPOINT = "https://api.sailresearch.com/v1/chat/completions"
# Nanodollars per token at the ASAP tier. Reserve a full uncached context.
INPUT, CACHED, OUTPUT = 90, 6, 300
MAX_OUTPUT = 4096
RESERVATION = 1048576 * INPUT + MAX_OUTPUT * OUTPUT


class Ledger:
    def __init__(self, path, dollars, calls):
        if not 0 < dollars <= 20 or not 0 < calls <= 6500:
            raise ValueError("invalid SAIL limits")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.limit, self.calls = round(dollars * 1e9), calls
        with self.db:
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS limits(id INTEGER PRIMARY KEY, money, calls)"
            )
            self.db.execute(
                "INSERT OR IGNORE INTO limits VALUES (1,?,?)", (self.limit, calls)
            )
            if self.db.execute("SELECT money,calls FROM limits").fetchone() != (
                self.limit,
                calls,
            ):
                raise ValueError("existing SAIL limits differ")
            self.db.execute("""CREATE TABLE IF NOT EXISTS requests(
                id TEXT PRIMARY KEY, status, cost INTEGER, usage TEXT, phase TEXT)""")

    def reserve(self, final, reserve_calls, reserve_dollars):
        request_id = str(uuid.uuid4())
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            cost, calls = self.db.execute(
                "SELECT coalesce(sum(cost),0),count(*) FROM requests"
            ).fetchone()
            if not final:
                cost += round(reserve_dollars * 1e9)
                calls += reserve_calls
            if cost + RESERVATION > self.limit or calls >= self.calls:
                raise RuntimeError("SAIL study budget reached")
            self.db.execute(
                "INSERT INTO requests VALUES (?,?,?,?,?)",
                (
                    request_id,
                    "uncertain",
                    RESERVATION,
                    None,
                    "final" if final else "dev",
                ),
            )
        return request_id

    def finish(self, request_id, status, cost, usage):
        with self.db:
            self.db.execute(
                "UPDATE requests SET status=?,cost=?,usage=? WHERE id=?",
                (status, cost, json.dumps(usage), request_id),
            )

    def summary(self):
        settled, uncertain, reserved, calls = self.db.execute("""
            SELECT coalesce(sum(CASE WHEN status='settled' THEN cost END),0),
            count(CASE WHEN status='uncertain' THEN 1 END),
            coalesce(sum(CASE WHEN status='uncertain' THEN cost END),0),count(*)
            FROM requests""").fetchone()
        return dict(
            settled_nusd=settled,
            uncertain_calls=uncertain,
            reserved_nusd=reserved,
            calls=calls,
        )


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class SailBackend(OpenAIBackend):
    def __init__(
        self,
        ledger,
        *,
        key_file=None,
        transport=None,
        final=False,
        reserve_calls=0,
        reserve_dollars=0,
        timeout=180,
    ):
        self.ledger = ledger
        self.transport = transport or self._submit
        self.key_file = key_file
        self.final = final
        self.reserve_calls = reserve_calls
        self.reserve_dollars = reserve_dollars
        self.timeout = timeout
        self.remaining_tokens = None
        self.previous_messages = []
        self.previous_tools = None
        self.previous_input = 0

    def _admit_episode(self, history, tools):
        """Budget the unchanged prefix at its measured cost and bound the new suffix."""
        if self.remaining_tokens is None:
            return
        prefix = len(self.previous_messages)
        if tools == self.previous_tools and history[:prefix] == self.previous_messages:
            suffix = history[prefix:]
            bound = self.previous_input
        else:
            suffix = history
            bound = len(json.dumps(tools).encode())
        # UTF-8 JSON byte length bounds byte-fallback tokenization of new text.
        # Allow template framing and one token per pixel for each new drawing.
        bound += len(json.dumps(suffix).encode()) + 512 * (1 + len(suffix))
        for msg in suffix:
            if isinstance(msg["content"], list):
                for part in msg["content"]:
                    if part["type"] == "image_url":
                        url = part["image_url"]["url"]
                        if not url.startswith("data:image/"):
                            raise EpisodeTokenLimit("unbounded external image")
                        with Image.open(
                            io.BytesIO(base64.b64decode(url.split(",", 1)[1]))
                        ) as img:
                            bound += img.width * img.height
        if bound + MAX_OUTPUT > self.remaining_tokens:
            raise EpisodeTokenLimit()

    def _submit(self, body, request_id):
        path = self.key_file or os.environ.get("SAIL_KEY_FILE")
        if not path:
            raise ValueError("set SAIL_KEY_FILE to the authorized SAIL credential file")
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": request_id,
            "Authorization": "Bearer " + Path(path).read_text().strip(),
        }
        req = request.Request(ENDPOINT, data=json.dumps(body).encode(), headers=headers)
        with request.build_opener(NoRedirect()).open(
            req, timeout=self.timeout
        ) as response:
            return json.load(response)

    def respond(self, messages, tools):
        history = self._serialize(messages)
        seen_images = set()
        for original, item in zip(messages, history, strict=True):
            if original.get("reasoning_content"):
                item["reasoning_content"] = original["reasoning_content"]
            if isinstance(item["content"], list):
                parts = []
                for part in item["content"]:
                    if part.get("type") == "image_url":
                        url = part["image_url"]["url"]
                        if url in seen_images:
                            continue
                        seen_images.add(url)
                    parts.append(part)
                item["content"] = parts or "The target views are unchanged."
        body = dict(
            model=MODEL,
            messages=history,
            max_tokens=MAX_OUTPUT,
            reasoning_effort="none",
            service_tier="asap",
            temperature=0,
        )
        if tools:
            body.update(tools=tools, tool_choice="auto")
        self._admit_episode(history, tools)
        request_id = self.ledger.reserve(
            self.final, self.reserve_calls, self.reserve_dollars
        )
        try:
            data = self.transport(body, request_id)
        except error.HTTPError as exc:
            try:
                code = json.loads(exc.read()).get("error", {}).get("code")
            except (ValueError, AttributeError):
                code = None
            if exc.code in {400, 401, 403, 404, 422, 429} or (
                exc.code == 503
                and code in {"model_capacity_unavailable", "service_overloaded"}
            ):
                self.ledger.finish(request_id, "refused", 0, {})
                raise RuntimeError(f"SAIL refused request (HTTP {exc.code})") from None
            raise RuntimeError(f"SAIL submission uncertain (HTTP {exc.code})") from None
        except OSError:
            raise RuntimeError(
                "SAIL submission uncertain after transport failure"
            ) from None
        usage = data["usage"]
        inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
        self.previous_input, self.previous_messages, self.previous_tools = (
            inputs,
            history,
            tools,
        )
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if not 0 <= cached <= inputs <= 1048576 or not 0 <= outputs <= MAX_OUTPUT:
            raise RuntimeError(
                "SAIL usage outside reservation, reconciliation required"
            )
        self.ledger.finish(
            request_id,
            "settled",
            (inputs - cached) * INPUT + cached * CACHED + outputs * OUTPUT,
            usage,
        )
        turn, counts = self.parse_completion(data)
        reasoning = data["choices"][0]["message"].get("reasoning_content")
        if reasoning:
            turn["reasoning_content"] = reasoning
        return turn, counts
