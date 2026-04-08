import os
import logging
import datetime
import google.cloud.logging
from google.cloud import datastore
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext

# --- 1. Setup Logging ---
try:
    cloud_logging_client = google.cloud.logging.Client()
    cloud_logging_client.setup_logging()
except Exception:
    logging.basicConfig(level=logging.INFO)

load_dotenv()
model_name = os.getenv("MODEL", "gemini-1.5-flash")
project_id = os.getenv("PROJECT_ID")

# --- 2. Database Setup ---
db = datastore.Client(project=project_id)

# ================= 3. TOOLS =================

def add_task(title: str) -> str:
    """Adds a new task to the workspace."""
    try:
        key = db.key("Task")
        task = datastore.Entity(key=key)
        task.update({
            "title": title,
            "completed": False,
            "created_at": datetime.datetime.now()
        })
        db.put(task)
        return f"✅ Task '{title}' added successfully."
    except Exception as e:
        logging.error(f"DB Error in add_task: {e}", exc_info=True)
        return f"Database error while adding task: {str(e)}"


def list_tasks() -> str:
    """Lists all current tasks."""
    try:
        query = db.query(kind="Task")
        tasks = list(query.fetch())

        if not tasks:
            return "Your task list is empty."

        res = ["📋 Current Tasks:"]
        for t in tasks:
            status = "✅" if t.get("completed") else "⏳"
            res.append(f"{status} {t.get('title')} (ID: {t.key.id})")

        return "\n".join(res)
    except Exception as e:
        logging.error(f"DB Error in list_tasks: {e}", exc_info=True)
        return f"Database error while listing tasks: {str(e)}"


def complete_task(task_id: str) -> str:
    """Marks a task as complete. Input must contain the numeric task ID."""
    try:
        numeric_part = "".join(filter(str.isdigit, str(task_id)))
        if not numeric_part:
            return "Please provide a valid numeric task ID."

        numeric_id = int(numeric_part)
        key = db.key("Task", numeric_id)
        task = db.get(key)

        if task:
            task["completed"] = True
            db.put(task)
            return f"✅ Task {numeric_id} marked as complete."

        return f"Task {numeric_id} not found."
    except Exception as e:
        logging.error(f"DB Error in complete_task: {e}", exc_info=True)
        return f"Error processing task ID: {str(e)}"


def add_note(title: str, content: str) -> str:
    """Saves a note for the user."""
    try:
        key = db.key("Note")
        note = datastore.Entity(key=key)
        note.update({
            "title": title,
            "content": content,
            "created_at": datetime.datetime.now()
        })
        db.put(note)
        return f"📝 Note '{title}' saved successfully."
    except Exception as e:
        logging.error(f"DB Error in add_note: {e}", exc_info=True)
        return f"Database error while adding note: {str(e)}"


# ================= 4. AGENTS =================

def add_prompt_to_state(tool_context: ToolContext, prompt: str):
    """Internal tool to store user intent in shared agent state."""
    tool_context.state["PROMPT"] = prompt
    logging.info(f"Stored prompt in state: {prompt}")
    return {"status": "ok"}


def workspace_instruction(ctx):
    user_prompt = ctx.state.get("PROMPT", "Welcome the user.")
    return f"""
You are an AI Workspace Assistant for the user.

You can help with:
- adding tasks
- listing tasks
- completing tasks
- saving notes

Important rules:
- Use the available tools whenever needed.
- Do not say you lack permission unless a tool actually returns a database error.
- If the user asks to add a task, use add_task.
- If the user asks to save a note, use add_note.
- If the user asks to show tasks, use list_tasks.
- If the user asks to mark a task done, use complete_task.
- Be concise, clear, and helpful.

User request:
{user_prompt}
"""


def root_instruction(ctx):
    raw_input = ctx.state.get("user_input", "Hello")
    return f"""
You are the entry agent.

Steps:
1. Save this exact user input using the add_prompt_to_state tool:
   {raw_input}
2. Then hand off control to the 'workflow' agent.
"""


workspace_agent = Agent(
    name="workspace",
    model=model_name,
    instruction=workspace_instruction,
    tools=[add_task, list_tasks, complete_task, add_note]
)

workflow = SequentialAgent(
    name="workflow",
    sub_agents=[workspace_agent]
)

root_agent = Agent(
    name="root",
    model=model_name,
    instruction=root_instruction,
    tools=[add_prompt_to_state],
    sub_agents=[workflow]
)

# ================= 5. API =================

app = FastAPI()


class UserRequest(BaseModel):
    prompt: str


@app.post("/api/v1/workspace/chat")
async def chat(request: UserRequest):
    try:
        final_reply = ""

        async for event in root_agent.run_async({"user_input": request.prompt}):
            if hasattr(event, "text") and event.text:
                final_reply = event.text

        return {
            "status": "success",
            "reply": final_reply if final_reply else "Request processed."
        }

    except Exception as e:
        logging.error(f"Chat Error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)