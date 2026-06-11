import asyncio
import json
import ollama
from typing import List, Dict, Any, Optional, Callable

# ----------------------------------------------------
# 1. Local Python Functions (Execution Core)
# ----------------------------------------------------
def calculate_investment_growth(principal: float, rate: float, years: int) -> str:
    amount = principal * (1 + rate)**years
    return f"After {years} years, an investment of ${principal:.2f} at a {rate*100}% interest rate grows to ${amount:.2f}."

def mock_web_search(query: str) -> str:
    return f"Search Result: Local agentic workflows dominate the landscape in 2026. Relevant to: '{query}'."

# Registry mapping string names from JSON to real Python functions
AVAILABLE_TOOLS: Dict[str, Callable] = {
    'calculate_investment_growth': calculate_investment_growth,
    'mock_web_search': mock_web_search
}

# ----------------------------------------------------
# 2. JSON Tool Loader Helper
# ----------------------------------------------------
def load_tools_from_json(filepath: str = "tools.json") -> List[Dict[str, Any]]:
    """Loads and returns the complete tool schemas from a JSON file."""
    try:
        with open(filepath, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"⚠️ Warning: {filepath} not found. Running without tools.")
        return []
    except json.JSONDecodeError:
        print(f"❌ Error: {filepath} contains invalid JSON formatting.")
        return []


# ----------------------------------------------------
# 3. Enhanced Agent (Loads tools by string name)
# ----------------------------------------------------
class CustomAgent:
    def __init__(self, name: str, role: str, backstory: str, model_name: str = 'gemma4', tool_names: Optional[List[str]] = None):
        self.name = name
        self.role = role
        self.backstory = backstory
        self.model_name = model_name
        
        # Load all schemas globally from the JSON file
        all_schemas = load_tools_from_json("tools.json")
        
        # Filter schemas to only include tools requested for THIS specific agent
        self.tools = []
        if tool_names:
            self.tools = [schema for schema in all_schemas if schema['function']['name'] in tool_names]

    async def execute(self, task_description: str, context: str = "") -> str:
        system_prompt = f"""Your name is {self.name}, and your role is {self.role}.
Background: {self.backstory}
Please execute the given instructions. You have access to specialized tools. If you use a tool, interpret the results cleanly."""

        user_content = f"Task to execute: {task_description}"
        if context:
            user_content += f"\n\n[Relevant Context]:\n{context}"

        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_content}
        ]

        try:
            # Injecting filtered tools into the Ollama call
            response = await ollama.AsyncClient().chat(
                model=self.model_name,
                messages=messages,
                tools=self.tools if self.tools else None
            )

            # Tool Handling Loop
            if response.get('message', {}).get('tool_calls'):
                messages.append(response['message'])

                for tool_call in response['message']['tool_calls']:
                    tool_name = tool_call['function']['name']
                    tool_args = tool_call['function']['arguments']
                    
                    print(f"🛠️  [{self.name}] invoking tool from JSON registry: '{tool_name}'")

                    if tool_name in AVAILABLE_TOOLS:
                        tool_output = AVAILABLE_TOOLS[tool_name](**tool_args)
                        messages.append({
                            'role': 'tool',
                            'name': tool_name,
                            'content': str(tool_output)
                        })
                    else:
                        print(f"❌ Tool '{tool_name}' exists in JSON schema but isn't mapped in AVAILABLE_TOOLS.")

                final_response = await ollama.AsyncClient().chat(model=self.model_name, messages=messages)
                return final_response['message']['content']
            
            return response['message']['content']

        except Exception as e:
            return f"❌ Error occurred ({self.name}): {str(e)}"


# ----------------------------------------------------
# 4. Core Task and Group Setup
# ----------------------------------------------------
class CustomTask:
    def __init__(self, id: str, description: str, agent: CustomAgent, dependencies: Optional[List[str]] = None):
        self.id = id
        self.description = description
        self.agent = agent
        self.dependencies = dependencies or []
        self.output = ""
        self.is_completed = False

class CustomGroup:
    def __init__(self, tasks: List[CustomTask]):
        self.tasks = {task.id: task for task in tasks}

    async def _execute_task(self, task: CustomTask):
        if task.dependencies:
            while not all(self.tasks[dep_id].is_completed for dep_id in task.dependencies):
                await asyncio.sleep(0.2)

        context_pieces = [f"--- [From {dep_id}] ---\n{self.tasks[dep_id].output}" for dep_id in task.dependencies]
        task.output = await task.agent.execute(task.description, "\n\n".join(context_pieces))
        self.tasks[task.id].is_completed = True

    async def kickoff(self):
        print("🚀 Initializing Framework with decoupled JSON configurations...\n" + "="*50)
        await asyncio.gather(*[self._execute_task(t) for t in self.tasks.values()])
        return {tid: t.output for tid, t in self.tasks.items()}


# ----------------------------------------------------
# 5. Execution Execution
# ----------------------------------------------------
async def main():
    # Pass plain text names matching the 'name' field inside tools.json
    financial_analyst = CustomAgent(
        name="FintechBot", 
        role="Financial Planner", 
        backstory="Data-driven financial planner.",
        tool_names=["calculate_investment_growth", "mock_web_search"] 
    )

    tasks = [
        CustomTask(
            id="json_tool_task", 
            description="Search for trends, then calculate a 10-year growth on $50,000 with a 7% (0.07) rate.", 
            agent=financial_analyst
        )
    ]

    group = CustomGroup(tasks=tasks)
    results = await group.kickoff()
    print("\n[Final Output]:\n", results["json_tool_task"])

if __name__ == "__main__":
    asyncio.run(main())