#!/usr/bin/env python3
"""Plan-verify agent harness for Physical-Engineering's Last Exam (PLE).

Original implementation written against the public serve protocol
(docs/protocol.md in google-research/ple). Three roles share one
tool-calling loop:

  1. Planner  - explores the project files and writes a structured plan
                (deliverables, paths, method, code clauses, verification).
  2. Worker   - executes the plan, computing with code/solvers inside the
                task container and checking units as it goes.
  3. Verifier - a fresh conversation that re-inspects the deliverables
                against the instruction and plan; issues go back to the
                worker for up to two fix rounds.

Task MCP servers (documents, spreadsheets, email, CAD) are discovered at
session start. Their catalogs can hold hundreds of tools, so the model
searches the catalog by keyword (mcp_search) and calls tools by name
(mcp_call) instead of receiving the whole catalog every turn.

The model is reached through the OpenAI Chat Completions API using the
environment the evaluator injects (OPENAI_BASE_URL / OPENAI_API_KEY /
MODEL_NAME). No keys live in this repository.
"""

import asyncio
import base64
import json
import os
import re
import time

import websockets
from openai import AsyncOpenAI

MODEL = os.environ.get("MODEL_NAME", "")
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
MAX_FRAME = 16 * 2**20

# Time-budget shares of the total task time.
PLAN_SHARE = 0.10          # planner wraps up after this share is used
CHECK_SHARE = 0.25         # worker wraps up when this share remains
VERIFY_SHARE = 0.125       # verifier wraps up when this share remains
WRAP_UP_SEC = 240          # final wrap-up call allowance per step
MIN_STEP_SEC = 120         # do not start a step with less than this left
MAX_FIX_ROUNDS = 2
TOOL_OUTPUT_CAP = 30000    # chars of tool output kept in context
HISTORY_CHAR_BUDGET = 900000

PLANNER = """You are the planner for a physical-engineering task (structural, civil,
electrical, or mechanical). Explore the project files first: list the working
directory recursively, read the brief and every governing document, drawing
extract, schedule, and code excerpt. Use mcp_search/mcp_call when the task
exposes document, spreadsheet, email, or CAD tools.

Then write a structured plan covering:
- every required deliverable, its exact path and format;
- the engineering method for each calculation, naming the governing code
  clauses, load combinations, and tables you will use;
- the input values you found, with their source file and units;
- how each result will be verified (independent hand check, equilibrium,
  unit/dimension check, limiting case);
- risks: missing data, ambiguous callouts, unit traps.

Do not produce deliverables yet. Reply with the plan only."""

WORKER = """You are the worker for a physical-engineering task. Follow the plan, but
correct it when the files contradict it, and say so in your summary.

Rules:
- Compute with code inside the task container (python3) whenever a number
  matters; never do multi-step arithmetic in your head. Save calculation
  scripts next to the deliverables when the brief allows it.
- Track units explicitly in every calculation and convert once, visibly.
  Check dimensions of every final value.
- Cite the governing clause/table for each design decision in the deliverable.
- Read drawings and schedules through the task MCP tools when available;
  do not guess a callout you can look up.
- Produce every deliverable at the exact path and format the brief requires.
  Prefer formats graders extract directly (.md, .csv, .json, .xlsx, .docx,
  .pdf) when the brief lets you choose.
- Before finishing, re-open each deliverable and check it against the brief:
  required sections, values, units, file paths.

Finish with a summary of what you produced, where each file lives, the key
results with units, and any assumption you had to make."""

VERIFIER = """You are an independent verifier for a physical-engineering task. You did
not do the work. Inspect the deliverables in the task container against the
original instruction and the plan.

Check, in order:
1. Every required deliverable exists at the required path and format.
2. Required sections/fields are present and non-empty.
3. Spot-check the governing calculations: re-run or recompute at least the
   headline values independently and compare, including units.
4. Code clauses cited actually govern the check performed.
5. No placeholder text, no invented input values, no unit inconsistencies.

Reply with exactly "PASS" if everything holds. Otherwise reply with a
numbered list of concrete issues, each naming the file, the wrong value or
omission, and what correct looks like. Do not rewrite the deliverables."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command inside the task container (bash -c). "
                           "Each call is a fresh subshell; files persist, cd/env do not.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "integer", "description": "Default 300, max 600."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the task container as text (truncated if large).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text to a file in the task container, creating parent directories.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_search",
            "description": "Search the task's MCP tool catalog (documents, spreadsheets, "
                           "email, CAD) by keyword. Returns matching tool names, "
                           "descriptions, and input schemas.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_call",
            "description": "Call a task MCP tool by the exact name returned from mcp_search, "
                           "with a JSON object of arguments.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["name", "arguments"],
            },
        },
    },
]

READ_ONLY_TOOLS = [t for t in TOOLS if t["function"]["name"] != "write_file"]


def cap(text, limit=TOOL_OUTPUT_CAP):
    if len(text) <= limit:
        return text
    head = text[: limit * 2 // 3]
    tail = text[-(limit // 3):]
    return head + f"\n... [truncated {len(text) - limit} chars] ...\n" + tail


class TaskBridge:
    """Client for the PLE serve protocol over one WebSocket connection."""

    def __init__(self, ws):
        self.ws = ws
        self._seq = 0
        self._pending = {}
        self.cancelled = asyncio.Event()
        self.task = None
        self._reader = None

    async def start(self):
        self.task = json.loads(await self.ws.recv())
        self._reader = asyncio.create_task(self._read_loop())
        return self.task

    async def _read_loop(self):
        try:
            async for raw in self.ws:
                try:
                    msg = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                if msg.get("type") == "cancel":
                    self.cancelled.set()
                    for fut in self._pending.values():
                        if not fut.done():
                            fut.set_exception(TimeoutError("cancelled by evaluator"))
                    self._pending.clear()
                elif msg.get("type") == "result":
                    fut = self._pending.pop(str(msg.get("id")), None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
        except websockets.ConnectionClosed:
            self.cancelled.set()

    async def _send(self, payload):
        await self.ws.send(json.dumps(payload))

    async def log(self, text):
        try:
            await self._send({"type": "log", "text": str(text)[:4000]})
        except Exception:
            pass

    async def usage(self, model, usage):
        if usage is None:
            return
        try:
            await self._send({
                "type": "usage",
                "model": model,
                "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                "cache_read_tokens": int(
                    getattr(getattr(usage, "prompt_tokens_details", None),
                            "cached_tokens", 0) or 0),
            })
        except Exception:
            pass

    async def call(self, request):
        if self.cancelled.is_set():
            raise TimeoutError("cancelled by evaluator")
        self._seq += 1
        rid = str(self._seq)
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self._send({**request, "id": rid})
        return await fut

    async def exec(self, command, timeout_sec=300):
        timeout_sec = max(1, min(int(timeout_sec or 300), 600))
        result = await self.call(
            {"type": "exec", "command": command, "timeout_sec": timeout_sec})
        output = result.get("output", "")
        note = ""
        if result.get("truncated"):
            note += " [output truncated by evaluator]"
        if result.get("timed_out"):
            note += " [command timed out]"
        return f"exit_code={result.get('exit_code')}{note}\n{cap(output)}"

    async def read_file(self, path):
        result = await self.call({"type": "read_file", "path": path})
        if not result.get("ok"):
            return f"error: {result.get('error', 'read failed')}"
        raw = base64.b64decode(result.get("content_b64", ""))
        text = raw.decode("utf-8", errors="replace")
        note = " [truncated]" if result.get("truncated") else ""
        return f"({result.get('size', len(raw))} bytes{note})\n{cap(text)}"

    async def write_file(self, path, content):
        data = content.encode("utf-8")
        result = await self.call({
            "type": "write_file",
            "path": path,
            "content_b64": base64.b64encode(data).decode("ascii"),
            "append": False,
        })
        if not result.get("ok"):
            return f"error: {result.get('error', 'write failed')}"
        return f"wrote {result.get('size', len(data))} bytes to {path}"

    async def http(self, url, payload, headers=None):
        body = json.dumps(payload).encode("utf-8")
        result = await self.call({
            "type": "http",
            "method": "POST",
            "url": url,
            "headers": headers or {},
            "body_b64": base64.b64encode(body).decode("ascii"),
            "timeout_sec": 300,
        })
        return result

    async def done(self, summary):
        try:
            await self._send({"type": "done", "final_message": summary})
        except Exception:
            pass

    async def error(self, message):
        try:
            await self._send({"type": "error", "message": str(message)[:4000]})
        except Exception:
            pass


class McpCatalog:
    """Discovered task MCP tools, searchable by keyword."""

    def __init__(self, bridge, servers):
        self.bridge = bridge
        self.servers = servers or []
        self.tools = {}          # name -> {server, description, schema}
        self._sessions = {}      # server url -> (session_id, protocol_version)

    async def _rpc(self, server, method, params, notification=False):
        url = server["url"]
        headers = {"Accept": "application/json, text/event-stream",
                   "Content-Type": "application/json"}
        session = self._sessions.get(url)
        if session:
            headers["Mcp-Session-Id"] = session[0]
            headers["MCP-Protocol-Version"] = session[1]
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            payload["id"] = f"{method}-{int(time.time() * 1000)}"
        result = await self.bridge.http(url, payload, headers)
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "MCP http request failed"))
        resp_headers = {k.lower(): v for k, v in (result.get("headers") or {}).items()}
        body = base64.b64decode(result.get("body_b64", "")).decode(
            "utf-8", errors="replace")
        if notification:
            return None, resp_headers
        data = self._parse_body(body)
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"MCP error: {json.dumps(data['error'])[:500]}")
        return (data or {}).get("result"), resp_headers

    @staticmethod
    def _parse_body(body):
        body = body.strip()
        if not body:
            return None
        try:
            return json.loads(body)
        except ValueError:
            pass
        # Server-sent events: take the last data: line that parses.
        parsed = None
        for line in body.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                try:
                    parsed = json.loads(line[5:].strip())
                except ValueError:
                    continue
        return parsed

    async def discover(self):
        for server in self.servers:
            try:
                result, headers = await self._rpc(server, "initialize", {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "ple-plan-verify", "version": "1.0"},
                })
                session_id = headers.get("mcp-session-id", "")
                version = (result or {}).get("protocolVersion", "2025-03-26")
                self._sessions[server["url"]] = (session_id, version)
                await self._rpc(server, "notifications/initialized", {},
                                notification=True)
                cursor = None
                while True:
                    params = {"cursor": cursor} if cursor else {}
                    listing, _ = await self._rpc(server, "tools/list", params)
                    for tool in (listing or {}).get("tools", []):
                        self.tools[tool["name"]] = {
                            "server": server,
                            "description": tool.get("description", ""),
                            "schema": tool.get("inputSchema", {}),
                        }
                    cursor = (listing or {}).get("nextCursor")
                    if not cursor:
                        break
            except Exception as exc:  # a broken MCP server must not kill the task
                await self.bridge.log(f"MCP discovery failed for "
                                      f"{server.get('name')}: {exc}")
        await self.bridge.log(f"MCP catalog: {len(self.tools)} tools from "
                              f"{len(self.servers)} server(s)")

    def search(self, query, limit=12):
        if not self.tools:
            return "No MCP tools are available in this task."
        words = [w for w in re.split(r"\W+", query.lower()) if len(w) > 2]
        scored = []
        for name, info in self.tools.items():
            haystack = (name + " " + info["description"]).lower()
            score = sum(2 if w in name.lower() else 1
                        for w in words if w in haystack)
            if score:
                scored.append((score, name, info))
        scored.sort(key=lambda item: (-item[0], item[1]))
        if not scored:
            names = ", ".join(sorted(self.tools)[:40])
            return f"No tools match {query!r}. Sample of catalog: {names}"
        out = []
        for _, name, info in scored[:limit]:
            out.append(f"## {name}\n{info['description'][:600]}\n"
                       f"inputSchema: {json.dumps(info['schema'])[:1200]}")
        return cap("\n\n".join(out))

    async def call_tool(self, name, arguments):
        info = self.tools.get(name)
        if info is None:
            return f"error: unknown MCP tool {name!r}; use mcp_search first"
        try:
            result, _ = await self._rpc(info["server"], "tools/call", {
                "name": name, "arguments": arguments or {}})
        except Exception as exc:
            return f"error: MCP call failed: {exc}"
        parts = []
        for block in (result or {}).get("content", []):
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
            else:
                parts.append(json.dumps(block)[:2000])
        structured = (result or {}).get("structuredContent")
        if structured is not None:
            parts.append(json.dumps(structured)[:8000])
        text = "\n".join(parts) or json.dumps(result)[:4000]
        if (result or {}).get("isError"):
            text = "tool error: " + text
        return cap(text)


class Agent:
    def __init__(self, bridge, catalog, deadline):
        self.bridge = bridge
        self.catalog = catalog
        self.deadline = deadline  # monotonic timestamp or None
        self.client = AsyncOpenAI(timeout=900.0, max_retries=0)

    def remaining(self):
        if self.deadline is None:
            return float("inf")
        return self.deadline - time.monotonic()

    async def _model_call(self, messages, tools):
        delay = 5
        last_exc = None
        for _ in range(6):
            if self.bridge.cancelled.is_set():
                raise TimeoutError("cancelled by evaluator")
            try:
                response = await self.client.chat.completions.create(
                    model=MODEL,
                    messages=self._marked(messages),
                    tools=tools or None,
                    tool_choice="auto" if tools else None,
                    max_tokens=MAX_OUTPUT_TOKENS,
                )
                await self.bridge.usage(MODEL, response.usage)
                return response.choices[0].message
            except TimeoutError:
                raise
            except Exception as exc:
                last_exc = exc
                status = getattr(exc, "status_code", None)
                if status == 400:
                    raise
                await self.bridge.log(f"model call failed ({exc}); "
                                      f"retrying in {delay}s")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 120)
        raise RuntimeError(f"model call failed after retries: {last_exc}")

    @staticmethod
    def _marked(messages):
        """Claude prompt-cache breakpoints on system + newest message."""
        if "claude" not in MODEL.lower():
            return messages
        out = list(messages)
        for i in {0, len(out) - 1}:
            content = out[i].get("content")
            if isinstance(content, str) and content:
                out[i] = {**out[i], "content": [
                    {"type": "text", "text": content,
                     "cache_control": {"type": "ephemeral"}}]}
        return out

    @staticmethod
    def _trim(messages):
        total = sum(len(json.dumps(m, default=str)) for m in messages)
        while total > HISTORY_CHAR_BUDGET and len(messages) > 6:
            # Drop the oldest assistant/tool exchange after the first user turn.
            removed = messages.pop(2)
            total -= len(json.dumps(removed, default=str))
            while len(messages) > 2 and messages[2].get("role") == "tool":
                removed = messages.pop(2)
                total -= len(json.dumps(removed, default=str))
        return messages

    async def _run_tool(self, name, arguments):
        if name == "bash":
            return await self.bridge.exec(arguments.get("command", ""),
                                          arguments.get("timeout_sec", 300))
        if name == "read_file":
            return await self.bridge.read_file(arguments.get("path", ""))
        if name == "write_file":
            return await self.bridge.write_file(arguments.get("path", ""),
                                                arguments.get("content", ""))
        if name == "mcp_search":
            return self.catalog.search(arguments.get("query", ""))
        if name == "mcp_call":
            return await self.catalog.call_tool(arguments.get("name", ""),
                                                arguments.get("arguments") or {})
        return f"error: unknown tool {name!r}"

    async def run(self, system, user, tools, wrap_up_at):
        """One role conversation; wraps up when remaining() <= wrap_up_at."""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        final_text = ""
        while True:
            if self.bridge.cancelled.is_set():
                raise TimeoutError("cancelled by evaluator")
            wrapping_up = self.remaining() <= wrap_up_at
            if wrapping_up:
                messages.append({
                    "role": "user",
                    "content": "Time budget for this step is nearly used. Stop "
                               "using tools and reply with your final text now.",
                })
            message = await self._model_call(self._trim(messages),
                                             None if wrapping_up else tools)
            tool_calls = getattr(message, "tool_calls", None) or []
            if message.content:
                final_text = message.content
            if not tool_calls or wrapping_up:
                return final_text
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [{
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name,
                                 "arguments": tc.function.arguments},
                } for tc in tool_calls],
            })
            for tc in tool_calls:
                try:
                    arguments = json.loads(tc.function.arguments or "{}")
                except ValueError:
                    arguments = {}
                try:
                    output = await self._run_tool(tc.function.name, arguments)
                except TimeoutError:
                    raise
                except Exception as exc:
                    output = f"error: tool {tc.function.name} failed: {exc}"
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": str(output)})


async def solve(bridge):
    task = bridge.task
    instruction = task.get("instruction", "")
    workdir = task.get("workdir", "/app")
    limits = task.get("limits") or {}
    timeout = limits.get("agent_timeout_sec")
    started = time.monotonic()
    deadline = started + timeout if timeout else None
    total = timeout or 6 * 3600

    catalog = McpCatalog(bridge, task.get("mcp_servers") or [])
    await catalog.discover()
    agent = Agent(bridge, catalog, deadline)
    summary = "No deliverable summary was produced."

    def share_left(fraction):
        return total * fraction

    try:
        # 1. Planner
        plan = ""
        if agent.remaining() > MIN_STEP_SEC:
            plan = await agent.run(
                PLANNER,
                f"Working directory: {workdir}\n\nTask instruction:\n{instruction}",
                READ_ONLY_TOOLS,
                wrap_up_at=total * (1 - PLAN_SHARE),
            )
            await bridge.log(f"planner finished ({len(plan)} chars)")

        # 2. Worker
        summary = await agent.run(
            WORKER,
            f"Working directory: {workdir}\n\nTask instruction:\n{instruction}"
            f"\n\nPlan:\n{plan or '(no plan; explore first)'}",
            TOOLS,
            wrap_up_at=share_left(CHECK_SHARE),
        )
        await bridge.log("worker finished")

        # 3. Verifier + fix rounds
        for round_no in range(MAX_FIX_ROUNDS):
            if agent.remaining() <= total * VERIFY_SHARE + MIN_STEP_SEC:
                await bridge.log("skipping verification: time budget")
                break
            verdict = await agent.run(
                VERIFIER,
                f"Working directory: {workdir}\n\nTask instruction:\n{instruction}"
                f"\n\nPlan:\n{plan}\n\nWorker summary:\n{summary}",
                READ_ONLY_TOOLS,
                wrap_up_at=share_left(VERIFY_SHARE),
            )
            await bridge.log(f"verifier round {round_no + 1}: "
                             f"{verdict.strip()[:200]}")
            if verdict.strip().upper().startswith("PASS"):
                break
            if agent.remaining() <= WRAP_UP_SEC + MIN_STEP_SEC:
                summary += ("\n\nVerifier issues left unfixed (time):\n"
                            + verdict)
                break
            summary = await agent.run(
                WORKER,
                f"Working directory: {workdir}\n\nTask instruction:\n{instruction}"
                f"\n\nPlan:\n{plan}\n\nYour previous summary:\n{summary}"
                f"\n\nAn independent verifier found these issues. Fix every "
                f"one, then reply with an updated summary:\n{verdict}",
                TOOLS,
                wrap_up_at=WRAP_UP_SEC,
            )
    except TimeoutError:
        await bridge.log("cancelled/timeout; sending best summary so far")
    except Exception as exc:
        await bridge.log(f"harness error: {exc!r}")
        summary += f"\n\nHarness error before completion: {exc}"
    await bridge.done(summary)


async def session(ws):
    bridge = TaskBridge(ws)
    try:
        await bridge.start()
        await solve(bridge)
    except Exception as exc:
        await bridge.error(f"harness failed to start: {exc}")


async def main():
    port = int(os.environ["PORT"])
    async with websockets.serve(session, "0.0.0.0", port,
                                max_size=MAX_FRAME, ping_interval=None):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
