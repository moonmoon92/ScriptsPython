"""
inspect_tools.py - Inspect the tool_calls structure returned by the LLM.

Run this script to see how the LLM decides which tool to call
and what arguments to pass based on a natural language query.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from network_tools import get_device_hostname, get_interface_status

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4"),
    temperature=0,
    seed=42,
)

llm_with_tools = llm.bind_tools([get_device_hostname, get_interface_status])

query = "What is the hostname of the device at devnetsandboxiosxec8k.cisco.com?"
response = llm_with_tools.invoke([HumanMessage(content=query)])

print(f"Query: {query}")
print(f"content: {repr(response.content)}")
print(f"tool_calls: {response.tool_calls}")
