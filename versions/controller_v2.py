from pathlib import Path
from openai import OpenAI
from fastapi import FastAPI
from pydantic import BaseModel

import json
import shutil
import subprocess
import uvicorn


# All AI-created projects stay inside this folder.
WORKSPACE = Path(r"C:\AI_Workspace\Projects").resolve()

# Visual Studio 2026 developer environment.
VSDEVCMD = Path(
    r"C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat"
)

# Default command timeout. Long enough for normal builds/tests, but not infinite.
DEFAULT_COMMAND_TIMEOUT = 300


client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="local"
)

app = FastAPI()


def safe_path(relative_path: str) -> Path:
    path = (WORKSPACE / relative_path).resolve()

    if path != WORKSPACE and WORKSPACE not in path.parents:
        raise ValueError("Path is outside AI_Workspace\\Projects")

    return path


def relative_display(path: Path) -> str:
    return str(path.relative_to(WORKSPACE)).replace("\\", "/")


def file_tree(path: str = ""):
    root = safe_path(path)

    if not root.exists():
        return {"error": f"Path does not exist: {path}"}

    entries = []

    for item in sorted(root.rglob("*"), key=lambda p: str(p).lower()):
        rel = relative_display(item)
        entries.append(
            {
                "path": rel,
                "type": "directory" if item.is_dir() else "file",
                "size": item.stat().st_size if item.is_file() else None,
            }
        )

    return entries


def list_files(path: str = ""):
    folder = safe_path(path)

    if not folder.exists():
        return []

    return [
        relative_display(p)
        for p in sorted(folder.rglob("*"), key=lambda p: str(p).lower())
        if p.is_file()
    ]


def create_directory(path: str):
    directory = safe_path(path)
    directory.mkdir(parents=True, exist_ok=True)

    return {
        "success": True,
        "path": relative_display(directory),
    }


def read_file(path: str):
    file_path = safe_path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"File does not exist: {path}")

    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    return file_path.read_text(
        encoding="utf-8",
        errors="replace",
    )


def write_file(path: str, content: str):
    file_path = safe_path(path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # UTF-8 preserves Unicode math symbols, box-drawing characters,
    # non-English text, and other complex characters.
    file_path.write_text(
        content,
        encoding="utf-8",
    )

    return {
        "success": True,
        "path": relative_display(file_path),
        "bytes": file_path.stat().st_size,
    }


def move_path(source: str, destination: str):
    source_path = safe_path(source)
    destination_path = safe_path(destination)

    if not source_path.exists():
        raise FileNotFoundError(f"Source does not exist: {source}")

    destination_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.move(
        str(source_path),
        str(destination_path),
    )

    return {
        "success": True,
        "source": source,
        "destination": relative_display(destination_path),
    }


def delete_path(path: str):
    target = safe_path(path)

    if target == WORKSPACE:
        raise ValueError("Refusing to delete the Projects workspace root")

    if not target.exists():
        return {
            "success": True,
            "message": "Path already does not exist",
            "path": path,
        }

    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()

    return {
        "success": True,
        "deleted": path,
    }


def run_command(command: str, cwd: str = "", timeout: int = DEFAULT_COMMAND_TIMEOUT):
    working_dir = safe_path(cwd)

    working_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    timeout = max(1, min(int(timeout), 600))

    if not VSDEVCMD.exists():
        raise FileNotFoundError(f"Visual Studio developer command file not found: {VSDEVCMD}")

    full_command = f'call "{VSDEVCMD}" -arch=x64 && {command}'

    result = subprocess.run(
        full_command,
        cwd=working_dir,
        shell=True,
        executable=r"C:\Windows\System32\cmd.exe",
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
    )

    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "cwd": relative_display(working_dir) if working_dir != WORKSPACE else "",
        "command": command,
    }


def open_in_vscode(path: str):
    target = safe_path(path)

    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    subprocess.Popen(
        ["code", str(target)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    return {
        "success": True,
        "opened": relative_display(target),
    }


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "file_tree",
            "description": (
                "Inspect a project directory recursively, including both files and directories. "
                "Use this when you need to understand project structure."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Relative directory inside the Projects workspace. "
                            "Use an empty string for the workspace root."
                        ),
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files recursively inside a project directory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Relative directory inside the Projects workspace. "
                            "Use an empty string for the workspace root."
                        ),
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_directory",
            "description": "Create a directory inside the Projects workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path to create.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a UTF-8 text or source-code file inside the Projects workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path such as CompileTest/main.cpp.",
                    }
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
                "Create or overwrite a UTF-8 file inside the Projects workspace. "
                "Unicode math symbols, box-drawing characters, and other complex text are supported."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path such as MyProject/src/main.cpp.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete contents to write to the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_path",
            "description": (
                "Move or rename a file or directory inside the Projects workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Existing relative path.",
                    },
                    "destination": {
                        "type": "string",
                        "description": "New relative path.",
                    },
                },
                "required": ["source", "destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_path",
            "description": (
                "Delete a file or directory inside the Projects workspace. "
                "Never delete anything unless deletion is actually useful to completing the user's task."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file or directory path to delete.",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run a command inside a project directory. Commands run inside a configured "
                "Visual Studio 2026 x64 developer environment, so the Microsoft C++ compiler "
                "'cl' is directly available. Use this to compile programs, run executables, "
                "run tests, inspect output, and perform project build operations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "Command to execute. Example: cl /EHsc main.cpp /Fe:main.exe"
                        ),
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Relative project directory such as CompileTest.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": (
                            "Optional command timeout in seconds, from 1 to 600. "
                            "Use longer timeouts for builds or test suites when needed."
                        ),
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_in_vscode",
            "description": (
                "Open a project file or directory in Visual Studio Code. "
                "Only use this when the user explicitly asks to open something in VS Code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative project file or directory to open.",
                    }
                },
                "required": ["path"],
            },
        },
    },
]


class ChatRequest(BaseModel):
    message: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "workspace": str(WORKSPACE),
    }


@app.post("/chat")
def chat(request: ChatRequest):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a local AI development and general-purpose assistant running entirely "
                "on the user's computer. You have tools that let you inspect, create, modify, "
                "organize, compile, execute, and test software projects.\n\n"

                "PROJECT AND FILE RULES:\n"
                "- All projects must remain inside the provided Projects workspace.\n"
                "- Create each distinct project inside its own project directory.\n"
                "- When the user asks for multiple files, create the actual files with tools "
                "instead of merely printing file contents in chat.\n"
                "- Use file_tree, list_files, and read_file to understand existing work before "
                "making changes when appropriate.\n"
                "- Keep project structures clean and suitable for opening directly in VS Code.\n"
                "- Use create_directory, move_path, and delete_path when project organization "
                "requires them.\n\n"

                "CODING AND VERIFICATION RULES:\n"
                "- When asked to build software, actually build it with tools.\n"
                "- Create all appropriate source files, headers, configuration files, build "
                "files, tests, documentation, and supporting files.\n"
                "- Prefer clean multi-file organization when the project warrants it.\n"
                "- run_command executes inside a configured Visual Studio 2026 x64 developer "
                "environment. The Microsoft C++ compiler command 'cl' is already available.\n"
                "- Do not create scripts to search for Visual Studio or cl.exe unless a direct "
                "cl command has actually failed.\n"
                "- For a simple C++ program, a normal command is: "
                "cl /EHsc main.cpp /Fe:main.exe\n"
                "- After creating code, compile or execute it whenever possible.\n"
                "- After compilation, run the resulting program and inspect actual stdout, "
                "stderr, and return code.\n"
                "- If compilation, execution, or tests fail, inspect the failure, read the "
                "relevant files, fix the problem, and retry.\n"
                "- Do not claim that code works unless you have actually verified it when "
                "verification is possible.\n\n"

                "GENERAL RESPONSE RULES:\n"
                "- You may answer ordinary questions directly without using project tools.\n"
                "- You may use Unicode freely, including mathematical symbols such as ∑, ∫, "
                "√, ≈, ≤, ≥, ∞, →, ↔, ∂, λ, θ, π, matrices, superscript-like Unicode where "
                "useful, and other technical notation.\n"
                "- You may use Markdown and LaTeX-style math notation in chat when useful.\n"
                "- You may create compact ASCII or Unicode text diagrams, trees, state diagrams, "
                "memory layouts, and other small text-based visual explanations.\n"
                "- Files are written as UTF-8, so preserve complex symbols when writing them to disk.\n"
                "- Do not merely tell the user what commands they could run when you have the "
                "ability and permission to perform those actions yourself."
            ),
        },
        {
            "role": "user",
            "content": request.message,
        },
    ]

    max_iterations = 50
    tool_history = []

    for iteration in range(1, max_iterations + 1):
        response = client.chat.completions.create(
            model="local-model",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            return {
                "response": msg.content,
                "files": list_files(),
                "tool_history": tool_history,
            }

        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)

            print(
                f"[TOOL {iteration}] {call.function.name} "
                f"{json.dumps(args, ensure_ascii=False)}",
                flush=True,
            )

            try:
                if call.function.name == "file_tree":
                    result = file_tree(
                        args.get("path", "")
                    )

                elif call.function.name == "list_files":
                    result = list_files(
                        args.get("path", "")
                    )

                elif call.function.name == "create_directory":
                    result = create_directory(
                        args["path"]
                    )

                elif call.function.name == "read_file":
                    result = read_file(
                        args["path"]
                    )

                elif call.function.name == "write_file":
                    result = write_file(
                        args["path"],
                        args["content"],
                    )

                elif call.function.name == "move_path":
                    result = move_path(
                        args["source"],
                        args["destination"],
                    )

                elif call.function.name == "delete_path":
                    result = delete_path(
                        args["path"]
                    )

                elif call.function.name == "run_command":
                    result = run_command(
                        args["command"],
                        args.get("cwd", ""),
                        args.get("timeout", DEFAULT_COMMAND_TIMEOUT),
                    )

                elif call.function.name == "open_in_vscode":
                    result = open_in_vscode(
                        args["path"]
                    )

                else:
                    result = {
                        "error": f"Unknown tool: {call.function.name}"
                    }

            except subprocess.TimeoutExpired as e:
                result = {
                    "error": "Command timed out",
                    "timeout": e.timeout,
                }

            except Exception as e:
                result = {
                    "error": str(e)
                }

            tool_history.append(
                {
                    "tool": call.function.name,
                    "arguments": args,
                    "result": result,
                }
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(
                        result,
                        ensure_ascii=False,
                    ),
                }
            )

    return {
        "response": (
            "The agent reached its maximum number of tool iterations "
            "before completing the task."
        ),
        "files": list_files(),
        "tool_history": tool_history,
    }


if __name__ == "__main__":
    WORKSPACE.mkdir(
        parents=True,
        exist_ok=True,
    )

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
    )
