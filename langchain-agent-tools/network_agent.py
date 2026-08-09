"""
network_agent.py - A LangChain ReAct agent that answers natural language
questions about Cisco IOS XE network devices.

The agent follows the Reason-Act-Observe (ReAct) pattern:
  1. Reason  - the Large Language Model (LLM) reads the user query and decides
               which tool, if any, to call.
  2. Act     - the agent executes the chosen tool with the LLM-supplied
               arguments.
  3. Observe - the tool result is fed back to the LLM as a ToolMessage.
  4. Repeat  - steps 1-3 continue until the LLM produces a final answer with
               no further tool calls.

Usage:
    python network_agent.py

Prerequisites:
    pip install -r requirements.txt
    cp .env.example .env   # then fill in your credentials
"""

import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from network_tools import get_device_hostname, get_interface_status

# ---------------------------------------------------------------------------
# Environment and model setup
# ---------------------------------------------------------------------------

load_dotenv()

# temperature=0 ensures deterministic, reproducible responses.
# seed=42 provides an additional reproducibility hint for OpenAI models.
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4"),
    temperature=0,
    seed=42,
)

# Register the tools so the LLM can see their names, descriptions, and
# parameter schemas.
tools = [get_device_hostname, get_interface_status]
llm_with_tools = llm.bind_tools(tools)

# Build a lookup map so the agent loop can dispatch tool calls by name.
tool_map = {t.name: t for t in tools}


# ---------------------------------------------------------------------------
# ReAct agent loop
# ---------------------------------------------------------------------------

def run_agent(user_query: str, max_iterations: int = 10) -> str:
    """Run the ReAct agent loop for a single user query.

    Args:
        user_query:      The natural language question from the operator.
        max_iterations:  Safety limit on the number of Reason-Act-Observe
                         cycles before the loop exits.

    Returns:
        The final text answer produced by the LLM.
    """
    messages = [HumanMessage(content=user_query)]
    iteration = 0

    while iteration < max_iterations:
        iteration += 1
        print(f"\n[Iteration {iteration}] Invoking LLM...")

        # --- Reason: ask the LLM what to do next ---
        response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(response)

        # If the LLM produced no tool calls it is done reasoning.
        if not response.tool_calls:
            print("[Agent] Final answer reached.")
            return response.content

        # --- Act: execute each requested tool ---
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            print(f"[Agent] Calling tool '{tool_name}' with args: {tool_args}")

            if tool_name not in tool_map:
                tool_result = f"Error: unknown tool '{tool_name}'"
            else:
                try:
                    tool_result = tool_map[tool_name].invoke(tool_args)
                except Exception as exc:
                    tool_result = f"Error executing {tool_name}: {exc}"

            print(f"[Agent] Tool result: {tool_result}")

            # --- Observe: feed the result back as a ToolMessage ---
            messages.append(
                ToolMessage(content=tool_result, tool_call_id=tool_call_id)
            )

    return "Agent reached the maximum iteration limit without a final answer."


# ---------------------------------------------------------------------------
# Main - run example queries
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    queries = [
        "What is the hostname of the device at devnetsandboxiosxec8k.cisco.com?",
        "Is the GigabitEthernet1 interface up?",
        "Check the hostname of devnetsandboxiosxec8k.cisco.com and also tell me "
        "the status of GigabitEthernet2.",
    ]

    for query in queries:
        print("\n" + "=" * 60)
        print(f"Query: {query}")
        print("=" * 60)
        answer = run_agent(query)
        print(f"\nFinal Answer: {answer}")
