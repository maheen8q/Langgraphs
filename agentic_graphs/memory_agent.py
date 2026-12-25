from typing import TypedDict, List, Union
from pathlib import Path
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)

class AgentState(TypedDict):
    messages: List[Union[BaseMessage, AIMessage]]
llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash"
)
def process(state: AgentState)->AgentState:
    response = llm.invoke(state["messages"])
    state["messages"].append(AIMessage(content=response.text))
    print(f"AI Response: {response.text}")
    print("current state: ", state["messages"])
    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)
agent = graph.compile()

conversation_history = []
user_input = input("Enter your message: ")
try:
    while user_input.strip().lower() != "exit":
        conversation_history.append(HumanMessage(content=user_input))
        result = agent.invoke({"messages": conversation_history})
        conversation_history = result["messages"]
        user_input = input("Enter your message: ")
except (KeyboardInterrupt, EOFError):
    print("\nExiting...")

with open("logging.txt", "w") as file:
    file.write("Conversation History:\n")
    for message in conversation_history:
        if isinstance(message, HumanMessage):
            file.write(f"Human: {message.content}\n")
        elif isinstance(message, AIMessage):
            file.write(f"AI: {message.content}\n")

print("Conversation history saved to logging.txt")