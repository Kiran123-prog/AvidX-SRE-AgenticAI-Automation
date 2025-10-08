import os
from typing import Union, List
from langchain_google_genai import ChatGoogleGenerativeAI

# Initialize Gemini 2.0 Flash
gemini_llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key="AIzaSyDaisfP04PM2kCjKLqepMn-cBCnROaWHd8"  # 🔐 Replace securely
)


def extract_commands_from_sop(sop_text: Union[str, List[str]], tool: str = "ansible") -> str:
    """
    Convert RAG-extracted SOP text into fully executable automation commands.
    Forbids notification/email actions only.
    """
    if isinstance(sop_text, list):
        sop_text = "\n".join(sop_text)

    tool_instructions = {
        "ansible": """
- Output must be a valid YAML Ansible playbook.
- Use operational modules (shell, command, service, copy, vmware_guest, etc.).
- Avoid notification/email actions (mail, notify, slack, etc.).
""",
        "powershell": """
- Output must be a PowerShell (.ps1) script.
- Use operational cmdlets (Get-Service, Stop-Process, Restart-VM, etc.).
- Avoid notifications/email actions.
""",
        "cmd": """
- Output must be a valid Windows CMD (.bat) script.
- Use operational CLI commands (tasklist, net stop, sc query, del, etc.).
- Avoid notifications/email actions.
""",
        "shell": """
- Output must be a valid Linux shell script (.sh) with shebang.
- Use operational commands (systemctl, ps, grep, df, service, virsh, esxcli, etc.).
- Avoid notifications/email actions.
"""
    }

    selected_rules = tool_instructions.get(tool.lower(), tool_instructions["ansible"])

    prompt = f"""
You are a senior automation engineer specializing in {tool.upper()} scripting.

Task:
Convert the following SOP/alert text into a fully executable {tool.upper()} automation script.

Rules:
{selected_rules}
- Every step must be executable directly.
- Return ONLY the final script — no markdown, no explanations.

SOP text:
{sop_text}
"""

    try:
        response = gemini_llm.invoke(prompt)
        return response.content
    except Exception as e:
        print(f"❌ Error while generating commands: {e}")
        return "Error: Failed to generate automation commands."


def save_commands_to_file(script_text: str, tool: str) -> str:
    """
    Save generated script to a proper file for remote execution.
    """
    extension = {
        "ansible": "yml",
        "powershell": "ps1",
        "cmd": "bat",
        "shell": "sh"
    }.get(tool.lower(), "txt")

    # Save in the current working directory
    filename = os.path.join(os.getcwd(), f"generated_script.{extension}")
    with open(filename, "w", encoding="utf-8") as f:
        f.write(script_text)
    print(f"✅ Saved automation script to: {filename}")
    print(f"✅ Script saved at: {os.path.abspath(filename)}")
    return filename
