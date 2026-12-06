from pathlib import Path
from openai import OpenAI
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import json
import subprocess
import uuid
import uvicorn


# ============================================================
# CONFIG
# ============================================================

WORKSPACE = Path(r"C:\AI_Workspace\Projects").resolve()
LLAMA_BASE_URL = "http://127.0.0.1:8080/v1"
CONTROLLER_HOST = "127.0.0.1"
CONTROLLER_PORT = 8000

# This controller is tuned for the 12,288-token llama-server context we tested.
SERVER_CONTEXT_TOKENS = 12288

# Prevent a single reasoning/tool generation from consuming the whole context.
MAX_OUTPUT_TOKENS = 3400

# Compact the current agent transcript before it gets close to the server limit.
# This is intentionally conservative because the tool schemas also consume tokens.
COMPACT_AT_ESTIMATED_TOKENS = 5000

MAX_HISTORY_TURNS = 4
MAX_HISTORY_CHARS = 14000
MAX_AGENT_ITERATIONS = 60
MAX_RECOVERY_ATTEMPTS = 4
COMMAND_TIMEOUT_SECONDS = 300

# Tool I/O limits keep tool JSON and returned content from exploding the context.
MAX_WRITE_CHARS = 6000
MAX_APPEND_CHARS = 6000
MAX_READ_CHARS = 9000
MAX_COMMAND_OUTPUT_CHARS = 7000
MAX_TREE_CHARS = 7000
MAX_STATE_EVENTS = 36
MAX_STATE_CHARS = 10000


# ============================================================
# CLIENT / APP
# ============================================================

client = OpenAI(base_url=LLAMA_BASE_URL, api_key="local")
app = FastAPI(title="Local Qwen Assistant v4")
CONVERSATIONS = {}


# ============================================================
# SAFE WORKSPACE HELPERS
# ============================================================

def safe_path(relative_path: str) -> Path:
    relative_path = relative_path or ""
    path = (WORKSPACE / relative_path).resolve()
    if path != WORKSPACE and WORKSPACE not in path.parents:
        raise ValueError("Path is outside AI_Workspace\\Projects")
    return path


def relative_name(path: Path) -> str:
    if path == WORKSPACE:
        return ""
    return str(path.relative_to(WORKSPACE))


def list_files(path=""):
    folder = safe_path(path)
    if not folder.exists():
        return []
    if folder.is_file():
        return [relative_name(folder)]
    files = [relative_name(p) for p in folder.rglob("*") if p.is_file()]
    return files[:1000]


def file_tree(path=""):
    folder = safe_path(path)
    if not folder.exists():
        return f"{path or 'Projects'} does not exist."
    if folder.is_file():
        return relative_name(folder)

    lines = []
    root_name = folder.name if folder != WORKSPACE else "Projects"
    lines.append(root_name + "/")

    def walk(current: Path, prefix=""):
        entries = sorted(current.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        for index, entry in enumerate(entries):
            is_last = index == len(entries) - 1
            connector = "└── " if is_last else "├── "
            lines.append(prefix + connector + entry.name + ("/" if entry.is_dir() else ""))
            if entry.is_dir():
                extension = "    " if is_last else "│   "
                walk(entry, prefix + extension)

    walk(folder)
    text = "\n".join(lines)
    if len(text) > MAX_TREE_CHARS:
        text = text[:MAX_TREE_CHARS] + "\n... [tree truncated by controller]"
    return text


def read_file(path, start_line=None, end_line=None):
    file_path = safe_path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"{path} does not exist.")
    if not file_path.is_file():
        raise ValueError(f"{path} is not a file.")

    text = file_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines(keepends=True)

    start = 1 if start_line is None else max(1, int(start_line))
    end = len(lines) if end_line is None else min(len(lines), int(end_line))
    if end < start:
        raise ValueError("end_line must be greater than or equal to start_line")

    selected = "".join(lines[start - 1:end])
    truncated = False
    if len(selected) > MAX_READ_CHARS:
        selected = selected[:MAX_READ_CHARS]
        truncated = True

    return {
        "path": path,
        "start_line": start,
        "end_line": end,
        "total_lines": len(lines),
        "truncated": truncated,
        "content": selected,
        "note": (
            "Output was truncated by the controller. Read a smaller line range next."
            if truncated else ""
        ),
    }


def write_file(path, content):
    if len(content) > MAX_WRITE_CHARS:
        return {
            "success": False,
            "error": (
                f"write_file content is {len(content)} characters; limit is {MAX_WRITE_CHARS}. "
                "Write a smaller first chunk, then use append_file in later tool calls."
            ),
        }

    file_path = safe_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return {
        "success": True,
        "path": relative_name(file_path),
        "chars_written": len(content),
    }


def append_file(path, content):
    if len(content) > MAX_APPEND_CHARS:
        return {
            "success": False,
            "error": (
                f"append_file content is {len(content)} characters; limit is {MAX_APPEND_CHARS}. "
                "Append the file in smaller chunks."
            ),
        }

    file_path = safe_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("a", encoding="utf-8") as handle:
        handle.write(content)
    return {
        "success": True,
        "path": relative_name(file_path),
        "chars_appended": len(content),
    }


def replace_in_file(path, old, new, count=1):
    file_path = safe_path(path)
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"{path} does not exist or is not a file.")

    text = file_path.read_text(encoding="utf-8", errors="replace")
    if old not in text:
        return {
            "success": False,
            "error": "The exact old text was not found. Read the relevant lines and try again.",
        }

    replacement_count = max(1, int(count))
    updated = text.replace(old, new, replacement_count)
    actual = min(text.count(old), replacement_count)
    file_path.write_text(updated, encoding="utf-8")
    return {
        "success": True,
        "path": relative_name(file_path),
        "replacements": actual,
    }


def create_directory(path):
    directory = safe_path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return {"success": True, "path": relative_name(directory)}


def move_path(source, destination):
    source_path = safe_path(source)
    destination_path = safe_path(destination)
    if not source_path.exists():
        raise FileNotFoundError(f"{source} does not exist.")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.replace(destination_path)
    return {"success": True, "source": source, "destination": destination}


def delete_path(path):
    target = safe_path(path)
    if not target.exists():
        return {"success": True, "message": f"{path} did not exist."}
    if target.is_dir():
        import shutil
        shutil.rmtree(target)
    else:
        target.unlink()
    return {"success": True, "deleted": path}


def clip_output(text, limit=MAX_COMMAND_OUTPUT_CHARS):
    text = text or ""
    if len(text) <= limit:
        return text
    half = max(1, limit // 2)
    return (
        text[:half]
        + "\n... [middle truncated by controller] ...\n"
        + text[-half:]
    )


def run_command(command, cwd=""):
    working_dir = safe_path(cwd)
    if not working_dir.exists():
        working_dir.mkdir(parents=True, exist_ok=True)

    vsdevcmd = (
        r"C:\Program Files\Microsoft Visual Studio\18\Community"
        r"\Common7\Tools\VsDevCmd.bat"
    )
    full_command = f'call "{vsdevcmd}" -arch=x64 && {command}'

    result = subprocess.run(
        full_command,
        cwd=working_dir,
        shell=True,
        executable=r"C:\Windows\System32\cmd.exe",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=COMMAND_TIMEOUT_SECONDS,
    )
    return {
        "returncode": result.returncode,
        "stdout": clip_output(result.stdout),
        "stderr": clip_output(result.stderr),
    }


# ============================================================
# TOOLS
# ============================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files beneath a directory in the Projects workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_tree",
            "description": "Show a compact directory tree for a project or directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a UTF-8 text/source file. For large files, request only the line range you need."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                f"Create/overwrite a UTF-8 file. Keep content at or below {MAX_WRITE_CHARS} characters. "
                "For larger files, write the first chunk and use append_file in later calls."
            ),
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
            "name": "append_file",
            "description": (
                f"Append UTF-8 text to a file. Keep each appended chunk at or below {MAX_APPEND_CHARS} characters."
            ),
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
            "name": "replace_in_file",
            "description": (
                "Make a targeted edit by replacing exact text in an existing file. Prefer this over rewriting "
                "an entire file for a small fix."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                    "count": {"type": "integer"},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_directory",
            "description": "Create a project directory or subdirectory.",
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
            "name": "move_path",
            "description": "Move or rename a file/directory inside the Projects workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "destination": {"type": "string"},
                },
                "required": ["source", "destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_path",
            "description": "Delete a file or directory inside the Projects workspace.",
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
            "name": "run_command",
            "description": (
                "Run a command from inside a project directory. The command automatically runs inside "
                "the configured Visual Studio 2026 x64 developer environment. Use cl for C++ compilation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
]


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = f"""
You are a local AI development and technical assistant running on the user's computer.

GENERAL:
- Give complete, rigorous, useful answers.
- Think carefully on complex tasks, but do not spend thousands of tokens narrating internal planning.
- Technical correctness is more important than verbosity.
- You may use Unicode mathematics and compact UTF-8 text diagrams when useful.

PROJECT RULES:
- All projects live inside the Projects workspace.
- Create each new project inside its own directory.
- When asked for a real project, create actual files instead of only pasting code into chat.
- Inspect existing files before making assumptions.
- For a small project, do NOT create _AI_NOTES.md unless it is genuinely useful.
- For a long project, _AI_NOTES.md must stay concise: ideally under 1200 characters. It should contain only current goal, key decisions, completed milestones, blockers, and next step.

CONTEXT / TOOL DISCIPLINE — VERY IMPORTANT:
- Make ONE tool call per assistant turn whenever possible.
- Never attempt to create an entire multi-file project in one giant tool response.
- Keep write_file content <= {MAX_WRITE_CHARS} characters.
- For a larger file, write one chunk, then use append_file in later turns.
- For a small edit, prefer replace_in_file instead of rewriting the whole file.
- For a large file, read only the line range you need.
- After a tool result, proceed to the next concrete step instead of re-explaining the entire plan.
- The controller may compact old tool history. Trust its WORKING STATE summary and reread files from disk when details are needed.

CODING:
- Use appropriate source files, headers, tests, build/config files, and documentation when useful.
- For C++ on this computer, run_command already provides a Visual Studio 2026 x64 developer environment.
- Use cl directly. A normal simple command is: cl /EHsc main.cpp /Fe:main.exe
- For multi-file C++, compile every required .cpp file.

VERIFICATION:
- When possible, actually compile and run code/tests.
- Inspect return codes, stdout, and stderr.
- If something fails, read only the relevant files/lines, patch the issue, and retry.
- Do not claim verification unless it actually happened.

FINAL RESPONSE:
- Once the requested work is complete, stop using tools and give a concise summary.
- Do not paste whole source files into the final chat response when those files already exist on disk.
"""


# ============================================================
# CONTEXT MANAGEMENT
# ============================================================

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


def get_history(session_id: str):
    return CONVERSATIONS.setdefault(session_id, [])


def trimmed_history(session_id: str):
    history = get_history(session_id)[-(MAX_HISTORY_TURNS * 2):]
    result = []
    used = 0
    for item in reversed(history):
        content = str(item.get("content", ""))
        if used + len(content) > MAX_HISTORY_CHARS:
            remaining = MAX_HISTORY_CHARS - used
            if remaining > 500:
                content = content[-remaining:]
                result.append({"role": item["role"], "content": content})
            break
        result.append({"role": item["role"], "content": content})
        used += len(content)
    result.reverse()
    return result


def build_base_messages(session_id: str, user_message: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *trimmed_history(session_id),
        {"role": "user", "content": user_message},
    ]


def message_to_dict(message):
    if isinstance(message, dict):
        return message
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    return {"role": "assistant", "content": str(message)}


def estimate_tokens_from_value(value):
    # Conservative, tokenizer-free estimate. Code/JSON often averages around 3-4 chars/token.
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        text = str(value)
    return max(1, int(len(text) / 3.2))


def estimate_messages_tokens(messages):
    return sum(estimate_tokens_from_value(m) for m in messages)


def path_project(path_value):
    if not path_value:
        return None
    normalized = str(path_value).replace("/", "\\").strip("\\")
    if not normalized:
        return None
    return normalized.split("\\", 1)[0]


def touched_projects_from_args(name, args):
    projects = set()
    for key in ("path", "cwd", "source", "destination"):
        value = args.get(key)
        project = path_project(value)
        if project:
            projects.add(project)
    return projects


def concise_result(name, args, result):
    if not isinstance(result, dict):
        text = str(result)
        return clip_output(text, 900)

    if name == "write_file":
        if result.get("success"):
            return f"wrote {result.get('path')} ({result.get('chars_written', 0)} chars)"
        return f"write failed: {result.get('error', 'unknown error')}"

    if name == "append_file":
        if result.get("success"):
            return f"appended {result.get('chars_appended', 0)} chars to {result.get('path')}"
        return f"append failed: {result.get('error', 'unknown error')}"

    if name == "replace_in_file":
        if result.get("success"):
            return f"patched {result.get('path')} ({result.get('replacements', 0)} replacement(s))"
        return f"patch failed: {result.get('error', 'unknown error')}"

    if name == "read_file":
        return (
            f"read {result.get('path')} lines {result.get('start_line')}-{result.get('end_line')} "
            f"of {result.get('total_lines')}; truncated={result.get('truncated')}"
        )

    if name == "run_command":
        stdout = clip_output(result.get("stdout", ""), 900)
        stderr = clip_output(result.get("stderr", ""), 900)
        return (
            f"command={args.get('command')!r} cwd={args.get('cwd', '')!r} "
            f"returncode={result.get('returncode')} stdout={stdout!r} stderr={stderr!r}"
        )

    if name == "file_tree":
        return clip_output(str(result), 1200)

    if name == "list_files":
        return clip_output(json.dumps(result, ensure_ascii=False), 1000)

    return clip_output(json.dumps(result, ensure_ascii=False, default=str), 900)


def make_state_summary(state_events, touched_projects):
    lines = [
        "CONTROLLER WORKING STATE (authoritative compacted history):",
        "Completed tool actions:",
    ]

    for event in state_events[-MAX_STATE_EVENTS:]:
        lines.append(f"- {event}")

    valid_projects = []
    for project in sorted(touched_projects):
        try:
            project_path = safe_path(project)
            if project_path.exists():
                valid_projects.append(project)
        except Exception:
            pass

    if valid_projects:
        lines.append("Current project tree(s):")
        for project in valid_projects[:3]:
            try:
                lines.append(file_tree(project))
            except Exception as exc:
                lines.append(f"{project}: unable to build tree ({exc})")

    lines.append(
        "Continue the user's task from this state. Reread a file or line range if exact content is needed. "
        "Use one small tool call at a time."
    )

    summary = "\n".join(lines)
    if len(summary) > MAX_STATE_CHARS:
        # Keep the beginning label and the most recent state, which is generally most useful.
        summary = summary[:1200] + "\n... [older state compacted] ...\n" + summary[-(MAX_STATE_CHARS - 1250):]
    return summary


def compact_messages(base_messages, state_events, touched_projects, reason="context management"):
    state = make_state_summary(state_events, touched_projects)
    # Keep one system message at the beginning for maximum chat-template compatibility.
    compacted = [
        {"role": "system", "content": base_messages[0]["content"] + "\n\n" + state},
        *base_messages[1:],
    ]
    print(
        f"[COMPACT] {reason}; estimated prompt tokens now ~{estimate_messages_tokens(compacted)}"
    )
    return compacted


# ============================================================
# TOOL EXECUTION
# ============================================================

def execute_tool(name, args):
    if name == "list_files":
        return list_files(args.get("path", ""))
    if name == "file_tree":
        return file_tree(args.get("path", ""))
    if name == "read_file":
        return read_file(args["path"], args.get("start_line"), args.get("end_line"))
    if name == "write_file":
        return write_file(args["path"], args["content"])
    if name == "append_file":
        return append_file(args["path"], args["content"])
    if name == "replace_in_file":
        return replace_in_file(args["path"], args["old"], args["new"], args.get("count", 1))
    if name == "create_directory":
        return create_directory(args["path"])
    if name == "move_path":
        return move_path(args["source"], args["destination"])
    if name == "delete_path":
        return delete_path(args["path"])
    if name == "run_command":
        return run_command(args["command"], args.get("cwd", ""))
    return {"error": f"Unknown tool: {name}"}


# ============================================================
# CHAT / AGENT LOOP
# ============================================================

@app.post("/chat")
def chat(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    base_messages = build_base_messages(session_id, request.message)
    messages = list(base_messages)

    tool_log = []
    state_events = []
    touched_projects = set()
    compactions = 0
    recoveries = 0

    for iteration in range(1, MAX_AGENT_ITERATIONS + 1):
        estimated = estimate_messages_tokens(messages)
        if estimated >= COMPACT_AT_ESTIMATED_TOKENS and state_events:
            messages = compact_messages(
                base_messages,
                state_events,
                touched_projects,
                reason=f"prompt estimate ~{estimated} tokens",
            )
            compactions += 1

        try:
            response = client.chat.completions.create(
                model="local-model",
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                max_tokens=MAX_OUTPUT_TOKENS,
            )
        except Exception as exc:
            if recoveries >= MAX_RECOVERY_ATTEMPTS:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        f"Local model/server failed after {recoveries} recovery attempts: {exc}"
                    ),
                )

            recoveries += 1
            state_events.append(
                "A model/server generation failed before a valid tool call completed. "
                "No unconfirmed tool action should be assumed. Continue with one smaller tool call. "
                f"Error: {clip_output(str(exc), 700)}"
            )
            messages = compact_messages(
                base_messages,
                state_events,
                touched_projects,
                reason=f"recovery {recoveries} after server/model error",
            )
            compactions += 1
            continue

        choice = response.choices[0]
        msg = choice.message
        finish_reason = getattr(choice, "finish_reason", None)
        assistant_dict = message_to_dict(msg)
        messages.append(assistant_dict)

        if not msg.tool_calls:
            final_text = msg.content or ""

            if finish_reason == "length":
                if recoveries >= MAX_RECOVERY_ATTEMPTS:
                    return {
                        "session_id": session_id,
                        "response": (
                            final_text
                            + "\n\n[Controller stopped after repeated output-limit recoveries.]"
                        ),
                        "files": list_files(),
                        "tool_log": tool_log,
                        "meta": {
                            "iterations": iteration,
                            "compactions": compactions,
                            "recoveries": recoveries,
                        },
                    }

                recoveries += 1
                tail = final_text[-1200:] if final_text else ""
                state_events.append(
                    "The previous assistant response hit the controller output cap before finishing. "
                    "Continue more concisely; do not repeat completed work. "
                    f"Partial tail: {tail!r}"
                )
                messages = compact_messages(
                    base_messages,
                    state_events,
                    touched_projects,
                    reason=f"output-limit recovery {recoveries}",
                )
                compactions += 1
                continue

            history = get_history(session_id)
            history.append({"role": "user", "content": request.message})
            history.append({"role": "assistant", "content": final_text})
            if len(history) > MAX_HISTORY_TURNS * 2:
                del history[:len(history) - MAX_HISTORY_TURNS * 2]

            return {
                "session_id": session_id,
                "response": final_text,
                "files": list_files(),
                "tool_log": tool_log,
                "meta": {
                    "iterations": iteration,
                    "compactions": compactions,
                    "recoveries": recoveries,
                },
            }

        # Execute every returned tool call so the chat protocol remains valid.
        for call in msg.tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                args = {}
                result = {
                    "error": (
                        f"Invalid tool JSON: {exc}. Retry using one smaller tool call."
                    )
                }
            else:
                try:
                    result = execute_tool(name, args)
                except Exception as exc:
                    result = {"error": str(exc)}

            touched_projects.update(touched_projects_from_args(name, args))
            event = f"{name}: {concise_result(name, args, result)}"
            state_events.append(event)

            log_entry = {
                "iteration": iteration,
                "tool": name,
                "args": args,
                "result": result,
            }
            tool_log.append(log_entry)

            # Avoid dumping full file contents to the controller console.
            printable_args = dict(args)
            if "content" in printable_args:
                printable_args["content"] = f"<{len(str(args.get('content', '')))} chars>"
            if "old" in printable_args:
                printable_args["old"] = f"<{len(str(args.get('old', '')))} chars>"
            if "new" in printable_args:
                printable_args["new"] = f"<{len(str(args.get('new', '')))} chars>"
            print(f"[TOOL {iteration}] {name} {json.dumps(printable_args, ensure_ascii=False)}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False, default=str),
                }
            )

        # Compact aggressively after large writes/reads/commands, before the next model call.
        if any(
            call.function.name in {"write_file", "append_file", "read_file", "run_command"}
            for call in msg.tool_calls
        ):
            estimated_after = estimate_messages_tokens(messages)
            if estimated_after >= COMPACT_AT_ESTIMATED_TOKENS:
                messages = compact_messages(
                    base_messages,
                    state_events,
                    touched_projects,
                    reason=f"large tool I/O; estimate ~{estimated_after} tokens",
                )
                compactions += 1

    return {
        "session_id": session_id,
        "response": (
            "The agent reached the maximum number of tool iterations before finishing. "
            "The project files and compacted state remain on disk."
        ),
        "files": list_files(),
        "tool_log": tool_log,
        "meta": {
            "iterations": MAX_AGENT_ITERATIONS,
            "compactions": compactions,
            "recoveries": recoveries,
        },
    }


# ============================================================
# API / UI
# ============================================================

@app.post("/clear/{session_id}")
def clear_session(session_id: str):
    CONVERSATIONS.pop(session_id, None)
    return {"success": True}


@app.get("/projects")
def projects():
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    return {"projects": sorted(p.name for p in WORKSPACE.iterdir() if p.is_dir())}


@app.get("/project-tree/{project_name}")
def project_tree(project_name: str):
    try:
        return {"tree": file_tree(project_name)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Local Qwen Assistant v4</title>
<style>
:root { color-scheme: dark; font-family: Inter, Segoe UI, Arial, sans-serif; }
body { margin:0; background:#111318; color:#e8eaf0; height:100vh; display:grid; grid-template-columns:minmax(0,1fr) 310px; }
#main { display:flex; flex-direction:column; min-width:0; height:100vh; }
header { padding:14px 20px; border-bottom:1px solid #2b2f38; font-weight:700; background:#171a20; display:flex; justify-content:space-between; gap:12px; }
#chat { flex:1; overflow-y:auto; padding:20px; }
.message { max-width:900px; margin:0 auto 18px; padding:14px 16px; border-radius:12px; line-height:1.5; white-space:pre-wrap; overflow-wrap:anywhere; }
.user { background:#242934; }
.assistant { background:#181c23; border:1px solid #2c313b; }
.meta { font-size:12px; opacity:.65; margin-bottom:7px; font-weight:700; }
#composer { padding:14px; border-top:1px solid #2b2f38; background:#171a20; }
textarea { width:100%; min-height:90px; resize:vertical; box-sizing:border-box; padding:12px; border-radius:10px; border:1px solid #353b47; background:#0f1116; color:#fff; font:inherit; }
.buttons { display:flex; gap:8px; margin-top:8px; flex-wrap:wrap; }
button { border:0; border-radius:8px; padding:9px 13px; cursor:pointer; background:#343b49; color:white; font-weight:600; }
button:hover { background:#414959; }
#send { background:#596579; }
#sidebar { border-left:1px solid #2b2f38; background:#15181e; padding:16px; overflow-y:auto; }
#sidebar h3 { margin-top:0; }
.project { padding:10px; background:#1d2129; border-radius:8px; margin-bottom:8px; cursor:pointer; }
.project:hover { background:#252a34; }
.project-name { font-weight:700; overflow-wrap:anywhere; }
.small { font-size:12px; opacity:.65; }
#status { font-size:12px; opacity:.75; margin-top:7px; }
#tree { white-space:pre-wrap; font-family:Consolas, monospace; font-size:12px; line-height:1.4; margin-top:14px; opacity:.85; overflow-wrap:anywhere; }
@media (max-width:850px) { body { grid-template-columns:1fr; } #sidebar { display:none; } }
</style>
</head>
<body>
<div id="main">
<header><span>Local Qwen Assistant v4</span><span class="small">context-managed agent</span></header>
<div id="chat">
<div class="message assistant"><div class="meta">Qwen</div>Local assistant ready. Large project work is automatically compacted so tool history does not fill the model context.</div>
</div>
<div id="composer">
<textarea id="input" placeholder="Ask Qwen something..."></textarea>
<div class="buttons">
<button id="send" onclick="sendMessage()">Send</button>
<button onclick="clearChat()">New chat</button>
<button onclick="refreshProjects()">Refresh projects</button>
</div>
<div id="status">Ready</div>
</div>
</div>
<div id="sidebar">
<h3>Projects</h3>
<div class="small">C:\AI_Workspace\Projects</div><br>
<div id="projects"></div>
<div id="tree"></div>
</div>
<script>
let sessionId = localStorage.getItem("localQwenSessionV4") || null;
function addMessage(role, text) {
    const chat = document.getElementById("chat");
    const div = document.createElement("div");
    div.className = "message " + (role === "user" ? "user" : "assistant");
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = role === "user" ? "You" : "Qwen";
    const body = document.createElement("div");
    body.textContent = text;
    div.appendChild(meta); div.appendChild(body); chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
}
async function sendMessage() {
    const input = document.getElementById("input");
    const status = document.getElementById("status");
    const message = input.value.trim();
    if (!message) return;
    addMessage("user", message); input.value = ""; status.textContent = "Qwen is working...";
    try {
        const response = await fetch("/chat", {
            method:"POST",
            headers:{"Content-Type":"application/json"},
            body:JSON.stringify({message:message, session_id:sessionId})
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || JSON.stringify(data));
        sessionId = data.session_id;
        localStorage.setItem("localQwenSessionV4", sessionId);
        addMessage("assistant", data.response || "(No text response)");
        const meta = data.meta || {};
        status.textContent = `Ready · ${meta.iterations || 0} agent turns · ${meta.compactions || 0} compactions · ${meta.recoveries || 0} recoveries`;
        refreshProjects();
    } catch (error) {
        addMessage("assistant", "ERROR: " + error);
        status.textContent = "Error";
    }
}
async function clearChat() {
    if (sessionId) {
        try { await fetch("/clear/" + encodeURIComponent(sessionId), {method:"POST"}); } catch (_) {}
    }
    sessionId = null;
    localStorage.removeItem("localQwenSessionV4");
    document.getElementById("chat").innerHTML = '<div class="message assistant"><div class="meta">Qwen</div>New local conversation started.</div>';
    document.getElementById("status").textContent = "Ready";
}
async function showTree(project) {
    const tree = document.getElementById("tree");
    tree.textContent = "Loading...";
    try {
        const response = await fetch("/project-tree/" + encodeURIComponent(project));
        const data = await response.json();
        tree.textContent = data.tree || "";
    } catch (error) { tree.textContent = "Unable to load tree."; }
}
async function refreshProjects() {
    const box = document.getElementById("projects");
    try {
        const response = await fetch("/projects");
        const data = await response.json();
        box.innerHTML = "";
        for (const project of data.projects) {
            const div = document.createElement("div"); div.className = "project";
            const name = document.createElement("div"); name.className = "project-name"; name.textContent = project;
            div.onclick = () => showTree(project);
            div.appendChild(name); box.appendChild(div);
        }
        if (data.projects.length === 0) box.textContent = "No projects yet.";
    } catch (error) { box.textContent = "Unable to load projects."; }
}
document.getElementById("input").addEventListener("keydown", function(event) {
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendMessage(); }
});
refreshProjects();
</script>
</body>
</html>'''


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML


if __name__ == "__main__":
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    print(f"Local Qwen Controller v4 -> http://{CONTROLLER_HOST}:{CONTROLLER_PORT}")
    print(f"Configured for ~{SERVER_CONTEXT_TOKENS}-token llama-server context")
    uvicorn.run(app, host=CONTROLLER_HOST, port=CONTROLLER_PORT)
