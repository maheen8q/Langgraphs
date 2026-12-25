from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv  
from langchain_core.messages import BaseMessage
from langchain_core.messages import ToolMessage # Passes data back to LLM after it calls a tool such as the content and the tool_call_id
from langchain_core.messages import SystemMessage 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from pathlib import Path
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool
def add(a: int, b:int):
    """addition"""
    return a+b

@tool
def subtract(a: int, b:int):
    """subtraction"""
    return a-b

@tool
def multiply(a: int, b:int):
    """multiplication"""
    return a*b

tools = [add, subtract, multiply]
model = ChatGoogleGenerativeAI(model="gemini-3.8-flash").bind_tools(tools)

def model_call(state:AgentState)->AgentState:
    system_prompt=SystemMessage(content=
        "You are my AI assistant, please answer this query."
    )
    response = model.invoke([system_prompt]+state["messages"])
    return {"messages":[response]}

def should_continue(state: AgentState): 
    messages=state["messages"]
    last_message=messages[-1]
    if not last_message.tool_calls: 
        return "end"
    else:
        return "continue"

graph = StateGraph(AgentState)
graph.add_node("our_agent", model_call)


tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

graph.set_entry_point("our_agent")

graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue": "tools",
        "end": END,
    },
)

graph.add_edge("tools", "our_agent")

app = graph.compile()

def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {"messages": [("user", "Add 67 and 67 and then multiply the result by 6 and then 7. Also tell me a joke.")]}
print_stream(app.stream(inputs, stream_mode="values"))