from pathlib import Path
from openai import OpenAI
from fastapi import FastAPI
from pydantic import BaseModel

import json
import subprocess
import uvicorn


# All AI-created projects stay inside this folder.
WORKSPACE = Path("C:/AI_Workspace/Projects").resolve()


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


def list_files(path=""):
    folder = safe_path(path)

    if not folder.exists():
        return []

    return [
        str(p.relative_to(WORKSPACE))
        for p in folder.rglob("*")
        if p.is_file()
    ]


def read_file(path):
    file_path = safe_path(path)

    return file_path.read_text(
        encoding="utf-8",
        errors="replace"
    )


def write_file(path, content):
    file_path = safe_path(path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path.write_text(
        content,
        encoding="utf-8"
    )

    return {
        "success": True,
        "path": str(file_path.relative_to(WORKSPACE))
    }


def run_command(command, cwd=""):
    working_dir = safe_path(cwd)

    working_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    vsdevcmd = r"C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat"

    full_command = f'call "{vsdevcmd}" -arch=x64 && {command}'

    result = subprocess.run(
        full_command,
        cwd=working_dir,
        shell=True,
        executable=r"C:\Windows\System32\cmd.exe",
        capture_output=True,
        text=True,
        timeout=120
    )

    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr
    }

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files inside the AI project workspace. "
                "Use this to inspect existing projects and files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Relative directory inside the Projects workspace. "
                            "Use an empty string for the workspace root."
                        )
                    }
                }
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a text or source-code file inside the AI project workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Relative path such as CompileTest/main.cpp."
                        )
                    }
                },
                "required": ["path"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create or overwrite a file inside the AI project workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Relative file path such as MyProject/src/main.cpp."
                        )
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete contents to write to the file."
                    }
                },
                "required": ["path", "content"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run a command inside a project directory. "
                "The command automatically runs inside a configured "
                "Visual Studio 2026 x64 developer environment. "
                "The Microsoft C++ compiler 'cl' is directly available. "
                "Use this to compile programs, run executables, run tests, "
                "and inspect actual command output."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "Command to execute. Example: "
                            "cl /EHsc main.cpp /Fe:main.exe"
                        )
                    },
                    "cwd": {
                        "type": "string",
                        "description": (
                            "Relative project directory, such as CompileTest."
                        )
                    }
                },
                "required": ["command"]
            }
        }
    }
]


class ChatRequest(BaseModel):
    message: str


@app.post("/chat")
def chat(request: ChatRequest):

    messages = [
        {
            "role": "system",
            "content": (
                "You are a local AI development assistant running entirely on "
                "the user's computer. You have tools that allow you to inspect, "
                "create, modify, compile, execute, and test software projects.\n\n"

                "FILE RULES:\n"
                "- All projects must be created inside the provided Projects workspace.\n"
                "- Create every project inside its own project directory.\n"
                "- When the user asks for multiple files, create those actual files "
                "using write_file instead of merely printing their contents in chat.\n"
                "- Use list_files and read_file whenever you need to inspect existing work.\n\n"

                "CODING RULES:\n"
                "- When asked to build software, actually build it using your tools.\n"
                "- Create all appropriate source files, headers, configuration files, "
                "build files, documentation, and supporting files.\n"
                "- Prefer clean multi-file project organization when appropriate.\n\n"

                "COMPILER RULES:\n"
                "- run_command automatically launches commands inside a configured "
                "Visual Studio 2026 x64 developer environment.\n"
                "- The Microsoft C++ compiler command 'cl' is already available "
                "inside run_command.\n"
                "- DO NOT create scripts to search for Visual Studio or cl.exe unless "
                "a direct cl command has actually failed.\n"
                "- For a simple C++ program, compile with a command similar to: "
                "cl /EHsc main.cpp /Fe:main.exe\n\n"

                "VERIFICATION RULES:\n"
                "- After creating code, compile or execute it whenever possible.\n"
                "- After compilation, run the resulting program and inspect the "
                "actual stdout, stderr, and return code.\n"
                "- If compilation, execution, or tests fail, inspect the error, "
                "read the relevant files, fix the problem, and try again.\n"
                "- Continue this process until the task works or you encounter a "
                "problem that genuinely cannot be solved with the available tools.\n"
                "- Never claim that code works unless you actually verified it when "
                "verification is possible.\n\n"

                "Do not merely tell the user what commands they could run when you "
                "have the ability to run those commands yourself."
            )
        },

        {
            "role": "user",
            "content": request.message
        }
    ]

    # Stops the agent from accidentally looping forever.
    max_iterations = 30

    for _ in range(max_iterations):

        response = client.chat.completions.create(
            model="local-model",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto"
        )

        msg = response.choices[0].message

        messages.append(msg)

        # No more tool calls means Qwen believes the task is complete.
        if not msg.tool_calls:
            return {
                "response": msg.content,
                "files": list_files()
            }

        for call in msg.tool_calls:

            args = json.loads(call.function.arguments)

            try:

                if call.function.name == "list_files":
                    result = list_files(
                        args.get("path", "")
                    )

                elif call.function.name == "read_file":
                    result = read_file(
                        args["path"]
                    )

                elif call.function.name == "write_file":
                    result = write_file(
                        args["path"],
                        args["content"]
                    )

                elif call.function.name == "run_command":
                    result = run_command(
                        args["command"],
                        args.get("cwd", "")
                    )

                else:
                    result = {
                        "error": "Unknown tool"
                    }

            except Exception as e:
                result = {
                    "error": str(e)
                }

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result)
                }
            )

    return {
        "response": (
            "The agent reached its maximum number of tool iterations "
            "before completing the task."
        ),
        "files": list_files()
    }


if __name__ == "__main__":

    WORKSPACE.mkdir(
        parents=True,
        exist_ok=True
    )

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
