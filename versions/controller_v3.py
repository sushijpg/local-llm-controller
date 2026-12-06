from pathlib import Path
from openai import OpenAI
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import json
import subprocess
import uuid
import uvicorn

WORKSPACE = Path(r"C:\AI_Workspace\Projects").resolve()
LLAMA_BASE_URL = "http://127.0.0.1:8080/v1"
CONTROLLER_HOST = "127.0.0.1"
CONTROLLER_PORT = 8000
MAX_HISTORY_TURNS = 6
MAX_AGENT_ITERATIONS = 50
COMMAND_TIMEOUT_SECONDS = 300

client = OpenAI(base_url=LLAMA_BASE_URL, api_key="local")
app = FastAPI(title="Local Qwen Assistant")
CONVERSATIONS = {}


def safe_path(relative_path: str) -> Path:
    relative_path = relative_path or ""
    path = (WORKSPACE / relative_path).resolve()
    if path != WORKSPACE and WORKSPACE not in path.parents:
        raise ValueError("Path is outside AI_Workspace\\Projects")
    return path


def list_files(path=""):
    folder = safe_path(path)
    if not folder.exists():
        return []
    if folder.is_file():
        return [str(folder.relative_to(WORKSPACE))]
    return [
        str(p.relative_to(WORKSPACE))
        for p in folder.rglob("*")
        if p.is_file()
    ]


def file_tree(path=""):
    folder = safe_path(path)
    if not folder.exists():
        return f"{path or 'Projects'} does not exist."
    if folder.is_file():
        return str(folder.relative_to(WORKSPACE))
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
    return "\n".join(lines)


def read_file(path):
    file_path = safe_path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"{path} does not exist.")
    if not file_path.is_file():
        raise ValueError(f"{path} is not a file.")
    return file_path.read_text(encoding="utf-8", errors="replace")


def write_file(path, content):
    file_path = safe_path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return {"success": True, "path": str(file_path.relative_to(WORKSPACE))}


def create_directory(path):
    directory = safe_path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return {"success": True, "path": str(directory.relative_to(WORKSPACE))}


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
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def open_in_vscode(path=""):
    target = safe_path(path)
    if not target.exists():
        raise FileNotFoundError(f"{path} does not exist.")
    subprocess.Popen(["code", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {
        "success": True,
        "opened": str(target.relative_to(WORKSPACE)) if target != WORKSPACE else "Projects",
    }


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List every file beneath a directory in the Projects workspace.",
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
            "description": "Show a compact Unicode directory tree for a project or directory.",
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
            "description": "Read a UTF-8 text or source-code file.",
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
            "description": "Create or overwrite a UTF-8 file in the Projects workspace.",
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
            "description": "Move or rename a file or directory inside the Projects workspace.",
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
            "description": "Delete a file or directory from the Projects workspace.",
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
                "Run a command from inside a project directory. Commands automatically run "
                "inside the configured Visual Studio 2026 x64 developer environment. "
                "Use cl for C++ compilation."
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
    {
        "type": "function",
        "function": {
            "name": "open_in_vscode",
            "description": "Open a project or file in Visual Studio Code.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    },
]


SYSTEM_PROMPT = """
You are a local AI development and technical assistant running on the user's computer.

GENERAL:
- Give complete, rigorous, useful answers.
- Think carefully before acting on complex tasks.
- You may use Unicode mathematical symbols such as π, θ, λ, ∑, ∫, √, ≈, ≤, ≥, ∞, →, ↔, and superscripts when useful.
- You may use compact UTF-8 text diagrams and box-drawing characters such as │ ├ └ ─ ┌ ┐ ┘ ┬ ┴ and arrows.
- For mathematics, use readable notation and LaTeX-style expressions when that is clearer.
- Do not replace technical correctness with stylistic imitation.

PROJECT / FILE RULES:
- All projects live inside the Projects workspace.
- Create every new project inside its own directory.
- When the user asks for a real project, create the actual files instead of only pasting code into chat.
- Prefer appropriate multi-file organization for non-trivial software.
- Use file_tree, list_files, and read_file to inspect existing work before making assumptions.
- For long or complicated projects, create or update a file named _AI_NOTES.md inside the project. Use it to record the current goal, important architecture decisions, completed work, known problems, and next steps. Re-read it when continuing a large task so you do not depend entirely on conversation context.

CODING:
- Create appropriate source files, headers, configuration/build files, tests, and documentation when useful.
- For C++ on this computer, run_command already provides a Visual Studio 2026 x64 developer environment.
- Use cl directly. Do not search for Visual Studio or cl.exe unless a direct cl command fails.
- A normal simple compilation command is: cl /EHsc main.cpp /Fe:main.exe
- For multi-file C++ projects, compile all required .cpp files.

VERIFICATION:
- When verification is possible, actually perform it.
- Compile code, run tests, run the resulting executable when appropriate, and inspect stdout/stderr/return codes.
- If something fails, read the relevant files, fix them, and retry.
- Do not claim code works unless it has actually been verified when verification is possible.

TOOL USE:
- Use tools when they make the result more useful.
- Do not merely tell the user to run a command when you can safely run it yourself.
- Do not stop immediately after writing project files if the task also requires compilation or testing.
"""


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


def get_history(session_id: str):
    return CONVERSATIONS.setdefault(session_id, [])


def build_messages(session_id: str, user_message: str):
    history = get_history(session_id)
    recent = history[-(MAX_HISTORY_TURNS * 2):]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *recent,
        {"role": "user", "content": user_message},
    ]


def execute_tool(name, args):
    if name == "list_files":
        return list_files(args.get("path", ""))
    if name == "file_tree":
        return file_tree(args.get("path", ""))
    if name == "read_file":
        return read_file(args["path"])
    if name == "write_file":
        return write_file(args["path"], args["content"])
    if name == "create_directory":
        return create_directory(args["path"])
    if name == "move_path":
        return move_path(args["source"], args["destination"])
    if name == "delete_path":
        return delete_path(args["path"])
    if name == "run_command":
        return run_command(args["command"], args.get("cwd", ""))
    if name == "open_in_vscode":
        return open_in_vscode(args.get("path", ""))
    return {"error": f"Unknown tool: {name}"}


@app.post("/chat")
def chat(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    messages = build_messages(session_id, request.message)
    tool_log = []

    for iteration in range(1, MAX_AGENT_ITERATIONS + 1):
        response = client.chat.completions.create(
            model="local-model",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            final_text = msg.content or ""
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
            }

        for call in msg.tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                args = {}
                result = {"error": f"Invalid tool JSON: {exc}"}
            else:
                try:
                    result = execute_tool(name, args)
                except Exception as exc:
                    result = {"error": str(exc)}

            tool_log.append({
                "iteration": iteration,
                "tool": name,
                "args": args,
                "result": result,
            })

            print(f"[TOOL {iteration}] {name} {json.dumps(args, ensure_ascii=False)}")

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })

    return {
        "session_id": session_id,
        "response": "The agent reached the maximum number of tool iterations before finishing.",
        "files": list_files(),
        "tool_log": tool_log,
    }


@app.post("/clear/{session_id}")
def clear_session(session_id: str):
    CONVERSATIONS.pop(session_id, None)
    return {"success": True}


@app.get("/projects")
def projects():
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    return {"projects": sorted(p.name for p in WORKSPACE.iterdir() if p.is_dir())}


@app.post("/open-vscode/{project_name}")
def open_project_vscode(project_name: str):
    try:
        return open_in_vscode(project_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


HTML = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Local Qwen Assistant</title>
<style>
:root { color-scheme: dark; font-family: Inter, Segoe UI, Arial, sans-serif; }
body { margin:0; background:#111318; color:#e8eaf0; height:100vh; display:grid; grid-template-columns:minmax(0,1fr) 300px; }
#main { display:flex; flex-direction:column; min-width:0; height:100vh; }
header { padding:14px 20px; border-bottom:1px solid #2b2f38; font-weight:700; background:#171a20; }
#chat { flex:1; overflow-y:auto; padding:20px; }
.message { max-width:900px; margin:0 auto 18px; padding:14px 16px; border-radius:12px; line-height:1.5; white-space:pre-wrap; overflow-wrap:anywhere; }
.user { background:#242934; }
.assistant { background:#181c23; border:1px solid #2c313b; }
.meta { font-size:12px; opacity:.65; margin-bottom:7px; font-weight:700; }
#composer { padding:14px; border-top:1px solid #2b2f38; background:#171a20; }
textarea { width:100%; min-height:90px; resize:vertical; box-sizing:border-box; padding:12px; border-radius:10px; border:1px solid #353b47; background:#0f1116; color:#fff; font:inherit; }
.buttons { display:flex; gap:8px; margin-top:8px; }
button { border:0; border-radius:8px; padding:9px 13px; cursor:pointer; background:#343b49; color:white; font-weight:600; }
button:hover { background:#414959; }
#send { background:#596579; }
#sidebar { border-left:1px solid #2b2f38; background:#15181e; padding:16px; overflow-y:auto; }
#sidebar h3 { margin-top:0; }
.project { padding:10px; background:#1d2129; border-radius:8px; margin-bottom:8px; }
.project-name { font-weight:700; overflow-wrap:anywhere; margin-bottom:7px; }
.small { font-size:12px; opacity:.65; }
#status { font-size:12px; opacity:.7; margin-top:7px; }
@media (max-width:850px) { body { grid-template-columns:1fr; } #sidebar { display:none; } }
</style>
</head>
<body>
<div id="main">
<header>Local Qwen Assistant</header>
<div id="chat">
<div class="message assistant"><div class="meta">Qwen</div>Local assistant ready. Ask a question or tell me to create, inspect, compile, test, or modify a project.</div>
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
</div>
<script>
let sessionId = localStorage.getItem("localQwenSession") || null;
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
        if (!response.ok) throw new Error(JSON.stringify(data));
        sessionId = data.session_id;
        localStorage.setItem("localQwenSession", sessionId);
        addMessage("assistant", data.response || "(No text response)");
        status.textContent = "Ready";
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
    localStorage.removeItem("localQwenSession");
    document.getElementById("chat").innerHTML = '<div class="message assistant"><div class="meta">Qwen</div>New local conversation started.</div>';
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
            const button = document.createElement("button"); button.textContent = "Open in VS Code";
            button.onclick = async () => { await fetch("/open-vscode/" + encodeURIComponent(project), {method:"POST"}); };
            div.appendChild(name); div.appendChild(button); box.appendChild(div);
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
    uvicorn.run(app, host=CONTROLLER_HOST, port=CONTROLLER_PORT)
