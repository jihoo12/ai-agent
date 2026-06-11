import asyncio
import json
import inspect
import ollama
from pydantic import BaseModel
from typing import List, Dict, Any, Optional, Callable, Type

# ====================================================
# 1. Powerful Dynamic Tool System
# ====================================================
# The Ollama Python SDK can automatically convert native functions 
# into JSON schemas by reading docstrings and type annotations!

def get_company_revenue(ticker: str) -> str:
    """
    Fetch the latest annual revenue for a given stock ticker symbol.
    Args:
        ticker: The stock ticker symbol (e.g., 'AAPL', 'NVDA').
    Returns:
        A string containing financial revenue metrics.
    """
    data = {"AAPL": "$391B", "NVDA": "$96B", "MSFT": "$245B"}
    return f"The 2026 revenue for {ticker.upper()} is {data.get(ticker.upper(), 'not found in records')}."

def compound_calculator(principal: float, rate: float, years: int) -> str:
    """
    Calculate future value of money using standard compound interest formula.
    Args:
        principal: Starting balance/investment.
        rate: Decimal interest rate (e.g., 0.10 for 10%).
        years: Total duration of investment compounding.
    """
    fv = principal * (1 + rate) ** years
    return f"Calculated Future Value: ${fv:,.2f}"

# Global registry maps function names to actual executable instances
TOOL_REGISTRY: Dict[str, Callable] = {
    "get_company_revenue": get_company_revenue,
    "compound_calculator": compound_calculator
}

# ====================================================
# 2. Strict Structured Outputs
# ====================================================
# Force your agents to always output specific machine-readable structures.
class FinancialReportSchema(BaseModel):
    company_name: str
    ticker: str
    revenue: str
    projection_5yr: str
    investment_verdict: str

# ====================================================
# 3. Enhanced Agent Definition
# ====================================================
class CustomAgent:
    def __init__(self, name: str, role: str, backstory: str, model_name: str = 'qwen3', tool_names: Optional[List[str]] = None):
        self.name = name
        self.role = role
        self.backstory = backstory
        self.model_name = model_name
        
        # Link function handles directly into a list for Ollama
        self.tools = [TOOL_REGISTRY[name] for name in (tool_names or []) if name in TOOL_REGISTRY]

    async def execute(self, task_description: str, shared_state: Dict[str, Any], output_schema: Optional[Type[BaseModel]] = None) -> Any:
        system_prompt = f"""Your name is {self.name}, and your role is {self.role}.
Background: {self.backstory}
Analyze the shared state data and execute your task. Use tools if required. 
Always remain fully in character."""

        user_content = f"Task: {task_description}\n\n[Current System State]: {json.dumps(shared_state)}"
        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_content}
        ]

        # Max correction loop iterations if tools fail or output breaks
        retries = 3
        for attempt in range(retries):
            try:
                # Compile options dynamically
                kwargs = {
                    "model": self.model_name,
                    "messages": messages,
                    "tools": self.tools if self.tools else None
                }
                # Force JSON format if a Pydantic schema is passed
                if output_schema:
                    kwargs["format"] = output_schema.model_json_schema()

                response = await ollama.AsyncClient().chat(**kwargs)
                msg = response.get('message', {})

                # Check if Agent decided to trigger Tools
                if msg.get('tool_calls'):
                    messages.append(msg) # Track context path
                    
                    # Parallel tool execution execution
                    tool_tasks = []
                    for tool_call in msg['tool_calls']:
                        t_name = tool_call['function']['name']
                        t_args = tool_call['function']['arguments']
                        print(f"🛠️  [{self.name}] Calling Tool: '{t_name}' with {t_args}")
                        
                        if t_name in TOOL_REGISTRY:
                            # Wrap execution into non-blocking tasks
                            def run_tool(name, args):
                                return {"role": "tool", "name": name, "content": str(TOOL_REGISTRY[name](**args))}
                            tool_tasks.append(asyncio.to_thread(run_tool, t_name, t_args))

                    # Fire all tools simultaneously
                    tool_results = await asyncio.gather(*tool_tasks)
                    messages.extend(tool_results)

                    # Send tool data back to model for summary
                    retry_kwargs = {"model": self.model_name, "messages": messages}
                    if output_schema:
                        retry_kwargs["format"] = output_schema.model_json_schema()
                        
                    final_response = await ollama.AsyncClient().chat(**retry_kwargs)
                    raw_content = final_response['message']['content']
                else:
                    raw_content = msg.get('content', '')

                # Handle output mapping/validation
                if output_schema:
                    return output_schema.model_validate_json(raw_content)
                return raw_content

            except Exception as e:
                print(f"⚠️ [{self.name}] Attempt {attempt+1} failed. Error: {str(e)}. Self-correcting...")
                messages.append({'role': 'user', 'content': f"Your previous response threw an error: {str(e)}. Please correct your format and try again."})
                await asyncio.sleep(1)
                
        return f"❌ Agent [{self.name}] failed completely after {retries} retry attempts."


# ====================================================
# 4. State-Driven Orchestration
# ====================================================
class CustomTask:
    def __init__(self, id: str, description: str, agent: CustomAgent, dependencies: Optional[List[str]] = None, output_schema: Optional[Type[BaseModel]] = None):
        self.id = id
        self.description = description
        self.agent = agent
        self.dependencies = dependencies or []
        self.output_schema = output_schema
        self.is_completed = False

class AutonomousGroup:
    def __init__(self, tasks: List[CustomTask]):
        self.tasks = {task.id: task for task in tasks}
        self.shared_state: Dict[str, Any] = {} # Single source of truth whiteboard

    async def _run_task(self, task: CustomTask):
        if task.dependencies:
            while not all(self.tasks[dep_id].is_completed for dep_id in task.dependencies):
                await asyncio.sleep(0.1)

        print(f"📌 [TASK START] {task.id} allocated to {task.agent.name}...")
        
        # Execute agent with visibility into the shared state object
        result = await task.agent.execute(task.description, self.shared_state, task.output_schema)
        
        # Write results directly into state keys named after the Task ID
        if isinstance(result, BaseModel):
            self.shared_state[task.id] = result.model_dump()
        else:
            self.shared_state[task.id] = result

        task.is_completed = True
        print(f"✅ [TASK COMPLETED] {task.id}")

    async def kickoff(self):
        print("🚀 Initializing Autonomous Stateful Orchestration...\n" + "="*60)
        await asyncio.gather(*[self._run_task(t) for t in self.tasks.values()])
        return self.shared_state


# ====================================================
# 5. Runtime Demonstration
# ====================================================
async def main():
    # Setup agents with dynamic reference strings to tools
    analyst = CustomAgent("QuantBot", "Data Analyst", "Extracts clean corporate numbers.", tool_names=["get_company_revenue"])
    planner = CustomAgent("GrowthBot", "Investment Planner", "Projects portfolios forward.", tool_names=["compound_calculator"])

    tasks = [
        CustomTask(
            id="gather_metrics",
            description="Lookup revenue numbers for NVDA.",
            agent=analyst
        ),
        CustomTask(
            id="financial_forecast",
            description="Take NVDA's current revenue number found in 'gather_metrics'. Assume it is the principal balance. Calculate a 5-year compounding projection at a 15% (0.15) annual growth rate. Return structured JSON matching the schema.",
            agent=planner,
            dependencies=["gather_metrics"],
            output_schema=FinancialReportSchema  # Strict validation pattern
        )
    ]

    orchestrator = AutonomousGroup(tasks=tasks)
    final_state = await orchestrator.kickoff()
    
    print("\n" + "="*60 + "\n🎯 Global System State Result:\n", json.dumps(final_state, indent=2))

if __name__ == "__main__":
    asyncio.run(main())