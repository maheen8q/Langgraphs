
from typing import TypedDict, List
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)


class AgentState(TypedDict):
    messages: List[BaseMessage]


llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash"
)


def process(state: AgentState):
    response = llm.invoke(state["messages"])

    print(f"Response: {response.text}")

    return {"messages": state["messages"] + [response]}


graph = StateGraph(AgentState)

graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile()

user_input = input("Enter your message: ")

agent.invoke({
    "messages": [HumanMessage(content=user_input)]
})
