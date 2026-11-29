"""
ThreadForge MCP Server
Multi-model conversational chatbot with persistent threads,
model routing/fallback, context compression, and GitHub storage.
"""

from __future__ import annotations

import json
import os
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

STORAGE_REPO = os.getenv("THREADFORGE_STORAGE_REPO", "save-data")
STORAGE_ROOT = os.getenv("THREADFORGE_STORAGE_ROOT", "Chatbot MCP data")
SERVER_VERSION = "v0.1.8"
# Strip stray spaces/quotes: a token pasted into a settings page often carries them
GITHUB_TOKEN = (os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN") or "").strip().strip('"').strip("'") or None
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Top-tier model pool for random selection + fallback order
# (Current Gemini models as of Oct 2026)
TOP_TIER_MODELS = [
    "gemini-2.5-flash",       # verified working with this key (test_models)
    "gemini-3.1-flash-lite",  # verified working with this key (test_models)
    "gemini-3.8-flash",       # newer; often 503 high demand, kept as a fallback
    "gemini-3.1-pro-preview", # needs v1beta; for harder tasks, may not be free-tier
]

# Optional override without a code change: THREADFORGE_MODELS="model-a,model-b"
_models_override = [m.strip() for m in os.getenv("THREADFORGE_MODELS", "").split(",") if m.strip()]
if _models_override:
    TOP_TIER_MODELS = _models_override

CHEAP_COMPRESS_MODEL = _models_override[0] if _models_override else "gemini-2.5-flash"

mcp = FastMCP(
    name="ThreadForge",
    instructions=(
        "You are ThreadForge, a persistent multi-model chatbot MCP server. "
        "Use the chat tool for conversations. Always continue existing threads "
        "when a thread_id is provided. "
        "Artifacts are shared memory: use list_artifacts, get_artifact, "
        "save_artifact, update_artifact, and delete_artifact so both you and "
        "the host agent can see, edit, and remove the same files without "
        "needing direct GitHub access."
    ),
)

# ---------------------------------------------------------------------------
# GitHub storage helpers (via raw GitHub API so we don't depend on Niplex at runtime)
# ---------------------------------------------------------------------------

import httpx

GITHUB_API = "https://api.github.com"
OWNER = "Aj-Niplex"


def _gh_headers() -> dict[str, str]:
    h = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if GITHUB_TOKEN:
        h["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return h


def _check_github(r: "httpx.Response") -> None:
    """Raise a clear error for GitHub auth problems, otherwise the normal HTTP error."""
    if r.status_code == 401:
        raise RuntimeError(
            "GitHub rejected the token (401 Bad credentials). GITHUB_TOKEN on this server "
            "is expired, revoked, mistyped, or the server has not restarted since it was changed."
        )
    if r.status_code == 403:
        raise RuntimeError(
            "GitHub refused the request (403). The token is valid but lacks permission "
            "(needs Contents: read and write on the storage repo) or hit a rate limit."
        )
    r.raise_for_status()


def _gh_get_file(path: str) -> Optional[dict]:
    """Return {content, sha} or None if not found."""
    url = f"{GITHUB_API}/repos/{OWNER}/{STORAGE_REPO}/contents/{path}"
    with httpx.Client(timeout=30) as client:
        r = client.get(url, headers=_gh_headers())
        if r.status_code == 404:
            return None
        _check_github(r)
        data = r.json()
        import base64
        content = base64.b64decode(data["content"]).decode("utf-8")
        return {"content": content, "sha": data["sha"]}


def _gh_put_file(path: str, content: str, message: str, sha: Optional[str] = None) -> None:
    url = f"{GITHUB_API}/repos/{OWNER}/{STORAGE_REPO}/contents/{path}"
    import base64
    body: dict[str, Any] = {
        "message": message,
        "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
    }
    if sha:
        body["sha"] = sha
    with httpx.Client(timeout=30) as client:
        r = client.put(url, headers=_gh_headers(), json=body)
        _check_github(r)


def _gh_delete_file(path: str, message: str, sha: str) -> None:
    url = f"{GITHUB_API}/repos/{OWNER}/{STORAGE_REPO}/contents/{path}"
    body = {"message": message, "sha": sha}
    with httpx.Client(timeout=30) as client:
        r = client.request("DELETE", url, headers=_gh_headers(), json=body)
        _check_github(r)


def _gh_list_dir(path: str) -> list[dict]:
    """List files/dirs at path. Returns [] if missing."""
    url = f"{GITHUB_API}/repos/{OWNER}/{STORAGE_REPO}/contents/{path}"
    with httpx.Client(timeout=30) as client:
        r = client.get(url, headers=_gh_headers())
        if r.status_code == 404:
            return []
        _check_github(r)
        data = r.json()
        return data if isinstance(data, list) else []


def _artifact_filename(kind: str, title: str) -> str:
    safe_title = "".join(c if c.isalnum() or c in "-_ " else "_" for c in title)[:80]
    return f"{kind}_{safe_title.replace(' ', '_')}.md"


def _artifact_path(thread_id: str, filename: str) -> str:
    # allow either bare filename or full relative path under artifacts/
    name = filename.split("/")[-1]
    return _thread_path(thread_id, f"artifacts/{name}")


def _thread_path(thread_id: str, filename: str) -> str:
    return f"{STORAGE_ROOT}/{thread_id}/{filename}"


def load_thread(thread_id: str) -> dict:
    """Load messages + metadata for a thread. Creates empty structure if missing."""
    meta_path = _thread_path(thread_id, "metadata.json")
    msg_path = _thread_path(thread_id, "messages.json")

    meta_raw = _gh_get_file(meta_path)
    msg_raw = _gh_get_file(msg_path)

    if meta_raw is None:
        return {
            "thread_id": thread_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "model_preference": None,
            "messages": [],
            "summary": "",
        }

    meta = json.loads(meta_raw["content"])
    messages = json.loads(msg_raw["content"]) if msg_raw else []
    meta["messages"] = messages
    meta["_meta_sha"] = meta_raw["sha"]
    meta["_msg_sha"] = msg_raw["sha"] if msg_raw else None
    return meta


def save_thread(thread: dict) -> None:
    """Persist messages.json, metadata.json and conversation.md."""
    thread_id = thread["thread_id"]
    now = datetime.now(timezone.utc).isoformat()
    thread["updated_at"] = now

    messages = thread.pop("messages", [])
    meta_sha = thread.pop("_meta_sha", None)
    msg_sha = thread.pop("_msg_sha", None)

    # metadata (without messages)
    meta = {k: v for k, v in thread.items() if not k.startswith("_")}
    _gh_put_file(
        _thread_path(thread_id, "metadata.json"),
        json.dumps(meta, indent=2),
        f"ThreadForge: update metadata {thread_id}",
        sha=meta_sha,
    )

    # messages
    _gh_put_file(
        _thread_path(thread_id, "messages.json"),
        json.dumps(messages, indent=2),
        f"ThreadForge: update messages {thread_id}",
        sha=msg_sha,
    )

    # human-readable markdown (best-effort; don't fail the whole save)
    try:
        md_lines = [
            f"# Thread {thread_id}",
            f"Created: {meta.get('created_at', '')}",
            f"Updated: {now}",
            "",
        ]
        for m in messages:
            role = m.get("role", "unknown").upper()
            md_lines.append(f"## {role}")
            md_lines.append(m.get("content", ""))
            md_lines.append("")
        md_path = _thread_path(thread_id, "conversation.md")
        md_existing = _gh_get_file(md_path)
        md_sha = md_existing["sha"] if md_existing else None
        _gh_put_file(
            md_path,
            "\n".join(md_lines),
            f"ThreadForge: update conversation.md {thread_id}",
            sha=md_sha,
        )
    except Exception:
        pass  # messages.json + metadata are the source of truth

    # restore for caller
    thread["messages"] = messages


# ---------------------------------------------------------------------------
# Model calling (Gemini first; easy to extend)
# ---------------------------------------------------------------------------

def _genai_client(api_version: Optional[str] = None, timeout_s: Optional[float] = None):
    """Gemini client. Defaults to v1beta (v1 rejects system instructions and has no preview models). Override with GEMINI_API_VERSION."""
    from google import genai
    from google.genai import types

    # v1beta is required for system instructions and for preview models
    version = api_version or os.getenv("GEMINI_API_VERSION") or "v1beta"
    opts: dict = {}
    if version:
        opts["api_version"] = version
    if timeout_s:
        opts["timeout"] = int(timeout_s * 1000)  # the SDK counts in milliseconds
    if opts:
        return genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(**opts))
    return genai.Client(api_key=GEMINI_API_KEY)


def _redact(e: Exception) -> str:
    """Error text with the Gemini key hidden, safe to show in replies."""
    return str(e).replace(GEMINI_API_KEY or "\0", "***")


def call_model(model: str, messages: list[dict], system: str = "") -> str:
    """Call the selected model. Currently Gemini via google-genai."""
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set")

    from google import genai
    from google.genai import types

    client = _genai_client()

    # Convert OpenAI-style messages to Gemini contents
    history = []
    for m in messages[:-1]:  # all but last
        role = "user" if m["role"] == "user" else "model"
        history.append(types.Content(role=role, parts=[types.Part(text=m["content"])]))

    last = messages[-1]["content"] if messages else ""

    chat = client.chats.create(
        model=model,
        history=history,
        config=types.GenerateContentConfig(
            system_instruction=system or None,
        ) if system else None,
    )
    response = chat.send_message(last)
    return response.text or ""


def choose_model(preferred: Optional[str] = None) -> list[str]:
    """Return ordered list of models to try (preferred first, then random top-tier, then rest)."""
    pool = list(TOP_TIER_MODELS)
    if preferred and preferred in pool:
        pool.remove(preferred)
        return [preferred] + pool
    random.shuffle(pool)
    return pool


def call_with_fallback(messages: list[dict], preferred: Optional[str] = None, system: str = "") -> tuple[str, str]:
    """Try models in order until one succeeds. Returns (reply, model_used)."""
    models = choose_model(preferred)
    errors: list[str] = []
    for model in models:
        try:
            reply = call_model(model, messages, system=system)
            if reply and reply.strip():
                return reply, model
            errors.append(f"{model}: empty reply")
        except Exception as e:
            errors.append(f"{model}: {_redact(e)[:160]}")
            continue
    raise RuntimeError("All models failed. " + " | ".join(errors))


# ---------------------------------------------------------------------------
# Context compression (cheap model, background style)
# ---------------------------------------------------------------------------

def maybe_compress(thread: dict, max_messages: int = 30) -> None:
    """If history is long, compress older messages into summary using cheap model."""
    messages = thread.get("messages", [])
    if len(messages) <= max_messages:
        return

    # Keep last N, compress the rest
    to_compress = messages[:-12]
    recent = messages[-12:]

    text = "\n".join(f"{m['role']}: {m['content']}" for m in to_compress)
    prompt = [
        {"role": "user", "content": (
            "Summarize the following conversation history into a concise paragraph "
            "that preserves key facts, decisions, and open questions. "
            "Do not add commentary.\n\n" + text
        )}
    ]
    try:
        summary, _ = call_with_fallback(prompt, preferred=CHEAP_COMPRESS_MODEL)
        thread["summary"] = (thread.get("summary") or "") + "\n" + summary
        thread["messages"] = [
            {"role": "system", "content": f"[Compressed earlier context]\n{thread['summary']}"}
        ] + recent
    except Exception:
        # compression is best-effort; keep full history if it fails
        pass


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------

@mcp.tool()
def chat(
    message: str,
    thread_id: Optional[str] = None,
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> str:
    """
    Send a message to the multi-model chatbot and receive a reply.

    - If thread_id is omitted a new thread is created and returned.
    - If thread_id is provided the full history is loaded and the conversation continues.
    - model: optional preferred model name (otherwise random top-tier + fallback).
    - Returns Markdown containing the reply and the thread_id for continuation.
    """
    if not thread_id:
        thread_id = str(uuid.uuid4())

    thread = load_thread(thread_id)
    preferred = model or thread.get("model_preference")

    # append user message
    thread.setdefault("messages", []).append({
        "role": "user",
        "content": message,
        "ts": datetime.now(timezone.utc).isoformat(),
    })

    maybe_compress(thread)

    system = system_prompt or (
        "You are a helpful, concise, and capable AI assistant. "
        "Maintain continuity with the conversation history."
    )
    if thread.get("summary"):
        system += f"\n\nEarlier context summary:\n{thread['summary']}"

    reply, used_model = call_with_fallback(
        thread["messages"],
        preferred=preferred,
        system=system,
    )

    thread["messages"].append({
        "role": "assistant",
        "content": reply,
        "model": used_model,
        "ts": datetime.now(timezone.utc).isoformat(),
    })

    save_thread(thread)

    return (
        f"**Thread ID:** `{thread_id}`\n"
        f"**Model:** `{used_model}`\n"
        f"**Server:** `{SERVER_VERSION}`\n\n"
        f"{reply}\n\n"
        f"---\n*Continue this conversation by calling `chat` again with the same thread_id.*"
    )


# Extra names to probe in test_models (taken from list_models output for this key)
CANDIDATE_MODELS = [
    "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash",
    "gemini-3.1-flash-lite", "gemini-2.5-flash-lite", "gemini-flash-latest", "gemma-4-31b-it",
]


@mcp.tool()
def test_models(models: str = "") -> str:
    """
    Send a tiny prompt to each model in parallel (20s limit each) and report OK or the
    error plus the time taken. models: comma-separated names; empty = the configured
    list plus a few newer candidates.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor

    if not GEMINI_API_KEY:
        return "GEMINI_API_KEY is not set."
    names = [m.strip() for m in models.split(",") if m.strip()] or (
        TOP_TIER_MODELS + [m for m in CANDIDATE_MODELS if m not in TOP_TIER_MODELS]
    )

    def probe(name: str) -> str:
        t0 = time.time()
        try:
            client = _genai_client(timeout_s=20)
            from google.genai import types

            resp = client.models.generate_content(
                model=name,
                contents="Reply with just the word OK.",
                config=types.GenerateContentConfig(system_instruction="Be terse."),
            )
            text = (resp.text or "").strip()[:40]
            return f"- {name}: OK in {time.time() - t0:.1f}s ({text!r})"
        except Exception as e:
            return f"- {name}: FAIL in {time.time() - t0:.1f}s - {_redact(e)[:140]}"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(probe, names))
    return "# Model test (tiny prompt, 20s limit each)\n\n" + "\n".join(results)


@mcp.tool()
def list_models() -> str:
    """
    List the Gemini models this server's API key can actually use for chat, for each API
    version (v1 and v1beta). Use it to pick working names for THREADFORGE_MODELS.
    """
    if not GEMINI_API_KEY:
        return "GEMINI_API_KEY is not set."
    out = ["# Gemini models that support generateContent", ""]
    for version in ("v1", "v1beta"):
        try:
            client = _genai_client(version)
            names = []
            for m in client.models.list():
                actions = getattr(m, "supported_actions", None) or []
                if "generateContent" in actions:
                    names.append((m.name or "").replace("models/", ""))
            out.append(f"## {version} ({len(names)})")
            out.extend(f"- {n}" for n in sorted(names))
        except Exception as e:
            out.append(f"## {version}: error {_redact(e)[:200]}")
        out.append("")
    out.append(f"Currently configured order: {', '.join(TOP_TIER_MODELS)}")
    return "\n".join(out)


@mcp.tool()
def health() -> str:
    """
    Check ThreadForge itself: server version, which settings are present, and whether
    the GitHub token can actually read the storage repo. Safe and read-only.
    """
    lines = [f"# ThreadForge health ({SERVER_VERSION})", ""]
    lines.append(f"- GEMINI_API_KEY set: {'yes' if GEMINI_API_KEY else 'NO'}")
    lines.append(f"- GITHUB_TOKEN set: {'yes' if GITHUB_TOKEN else 'NO'}")
    lines.append(f"- Storage: {OWNER}/{STORAGE_REPO} / {STORAGE_ROOT}")
    lines.append(f"- Models (in order): {', '.join(TOP_TIER_MODELS)}")
    try:
        with httpx.Client(timeout=15) as client:
            r = client.get(f"{GITHUB_API}/repos/{OWNER}/{STORAGE_REPO}", headers=_gh_headers())
        if r.status_code == 200:
            perms = r.json().get("permissions", {})
            lines.append(f"- GitHub storage repo: OK (push={perms.get('push')})")
        elif r.status_code == 401:
            lines.append("- GitHub storage repo: FAIL 401 - token rejected (expired, revoked or mistyped, or server not restarted after changing it)")
        elif r.status_code == 404:
            lines.append("- GitHub storage repo: FAIL 404 - token cannot see the repo (no token, or this repo was not granted to it)")
        else:
            lines.append(f"- GitHub storage repo: FAIL {r.status_code}")
    except Exception as e:
        lines.append(f"- GitHub storage repo: error {e}")
    return "\n".join(lines)


@mcp.tool()
def list_threads(limit: int = 20) -> str:
    """List recent ThreadForge conversation threads (from the storage repo)."""
    # List the Chatbot MCP data folder via GitHub API
    url = f"{GITHUB_API}/repos/{OWNER}/{STORAGE_REPO}/contents/{STORAGE_ROOT}"
    with httpx.Client(timeout=30) as client:
        r = client.get(url, headers=_gh_headers())
        if r.status_code == 404:
            return "No threads found yet. Start one with the `chat` tool."
        _check_github(r)
        items = r.json()

    dirs = [i["name"] for i in items if i["type"] == "dir"]
    dirs = sorted(dirs, reverse=True)[:limit]

    if not dirs:
        return "No threads found yet."

    lines = ["# Recent Threads", ""]
    for tid in dirs:
        lines.append(f"- `{tid}`")
    return "\n".join(lines)


@mcp.tool()
def get_thread(thread_id: str, full: bool = False) -> str:
    """
    Retrieve a thread's summary or full conversation history.

    full=False → metadata + summary + last few messages
    full=True  → entire conversation as Markdown
    """
    thread = load_thread(thread_id)
    if not thread.get("messages") and not thread.get("created_at"):
        return f"Thread `{thread_id}` not found."

    if full:
        md = [f"# Thread {thread_id}", ""]
        for m in thread.get("messages", []):
            md.append(f"## {m.get('role', '?').upper()}")
            md.append(m.get("content", ""))
            md.append("")
        return "\n".join(md)

    lines = [
        f"# Thread `{thread_id}`",
        f"- Created: {thread.get('created_at', '?')}",
        f"- Updated: {thread.get('updated_at', '?')}",
        f"- Preference: {thread.get('model_preference') or 'random top-tier'}",
        f"- Messages: {len(thread.get('messages', []))}",
        "",
        "## Summary",
        thread.get("summary") or "_(none yet)_",
        "",
        "## Last messages",
    ]
    for m in thread.get("messages", [])[-6:]:
        lines.append(f"**{m.get('role')}**: {m.get('content', '')[:300]}...")
    return "\n".join(lines)


@mcp.tool()
def save_artifact(
    thread_id: str,
    title: str,
    content: str,
    kind: str = "note",
) -> str:
    """
    Create or overwrite an artifact (note, code, decision, reference, etc.)
    inside the thread's artifacts/ folder. Returns the filename so you can
    get/update/delete it later without GitHub access.
    """
    filename = _artifact_filename(kind, title)
    path = _artifact_path(thread_id, filename)
    existing = _gh_get_file(path)
    sha = existing["sha"] if existing else None
    body = (
        f"# {title}\n\n"
        f"Kind: {kind}\n"
        f"Thread: {thread_id}\n"
        f"Filename: {filename}\n"
        f"Updated: {datetime.now(timezone.utc).isoformat()}\n\n"
        f"{content}\n"
    )
    _gh_put_file(path, body, f"ThreadForge: save artifact {filename} in {thread_id}", sha=sha)
    action = "updated" if sha else "created"
    return f"Artifact {action}: `{filename}` (thread `{thread_id}`). Use get_artifact / update_artifact / delete_artifact with this filename."


@mcp.tool()
def list_artifacts(thread_id: str) -> str:
    """
    List all artifacts stored for a thread. Both host agents and ThreadForge
    can call this — no direct GitHub access required.
    """
    items = _gh_list_dir(_thread_path(thread_id, "artifacts"))
    files = [i["name"] for i in items if i.get("type") == "file"]
    if not files:
        return f"No artifacts yet for thread `{thread_id}`. Use save_artifact to create one."
    lines = [f"# Artifacts for thread `{thread_id}`", ""]
    for name in sorted(files):
        lines.append(f"- `{name}`")
    lines.append("")
    lines.append("Use get_artifact(thread_id, filename) to read one.")
    return "\n".join(lines)


@mcp.tool()
def get_artifact(thread_id: str, filename: str) -> str:
    """
    Read the full content of one artifact by filename
    (e.g. note_My_Title.md from list_artifacts).
    """
    path = _artifact_path(thread_id, filename)
    data = _gh_get_file(path)
    if data is None:
        return (
            f"Artifact `{filename}` not found in thread `{thread_id}`. "
            f"Call list_artifacts to see available names."
        )
    return data["content"]


@mcp.tool()
def update_artifact(
    thread_id: str,
    filename: str,
    content: str,
    title: Optional[str] = None,
) -> str:
    """
    Replace the body of an existing artifact. Keeps the same filename.
    Optionally refresh the title line. Fails clearly if the file does not exist.
    """
    path = _artifact_path(thread_id, filename)
    existing = _gh_get_file(path)
    if existing is None:
        return (
            f"Cannot update: `{filename}` not found in thread `{thread_id}`. "
            f"Use save_artifact to create it, or list_artifacts to check names."
        )
    # Infer kind from filename prefix (kind_rest.md)
    base = filename[:-3] if filename.endswith(".md") else filename
    kind = base.split("_", 1)[0] if "_" in base else "note"
    display_title = title or base.split("_", 1)[-1].replace("_", " ")
    body = (
        f"# {display_title}\n\n"
        f"Kind: {kind}\n"
        f"Thread: {thread_id}\n"
        f"Filename: {filename}\n"
        f"Updated: {datetime.now(timezone.utc).isoformat()}\n\n"
        f"{content}\n"
    )
    _gh_put_file(
        path,
        body,
        f"ThreadForge: update artifact {filename} in {thread_id}",
        sha=existing["sha"],
    )
    return f"Artifact updated: `{filename}` in thread `{thread_id}`."


@mcp.tool()
def delete_artifact(thread_id: str, filename: str) -> str:
    """
    Permanently delete an artifact from a thread (recoverable only from Git history).
    """
    path = _artifact_path(thread_id, filename)
    existing = _gh_get_file(path)
    if existing is None:
        return f"Artifact `{filename}` not found in thread `{thread_id}` — nothing to delete."
    _gh_delete_file(
        path,
        f"ThreadForge: delete artifact {filename} in {thread_id}",
        sha=existing["sha"],
    )
    return f"Artifact deleted: `{filename}` from thread `{thread_id}`."



@mcp.tool()
def set_model_preference(thread_id: str, model: Optional[str] = None) -> str:
    """
    Set (or clear) the preferred model for a specific thread.
    Pass model=None to revert to random top-tier selection.
    """
    thread = load_thread(thread_id)
    thread["model_preference"] = model
    save_thread(thread)
    if model:
        return f"Thread `{thread_id}` will prefer model `{model}` (with fallback)."
    return f"Thread `{thread_id}` will use random top-tier models."


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Horizon / production usually expects streamable-http; local dev can use stdio
    transport = os.getenv("MCP_TRANSPORT", "stdio")
    mcp.run(transport=transport)
