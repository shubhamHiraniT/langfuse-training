from typing import Annotated
from typing_extensions import TypedDict
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langfuse import get_client, propagate_attributes
from langfuse.langchain import CallbackHandler
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

class State(TypedDict):
    messages: Annotated[list, add_messages]

# llm = ChatOpenAI(model="gpt-4o-mini")
llm = ChatOllama(model="qwen3:4b")

def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()

langfuse = get_client()
print(langfuse.auth_check())


# graph.invoke(
#     {"messages": [("user", "What is Langfuse?")]},
#     config={"callbacks": [CallbackHandler()]},
# )


with propagate_attributes(trace_name= "trace_prompt", 
                          session_id= "session_123",
                          user_id= "user_456",
                          tags=["langgraph", "cookbook", "simple-chatbot"],
                          metadata={"example": "simple-chatbot", "framework": "langgraph"}):
    for s in graph.stream(
        {"messages": [HumanMessage(content="What is Langfuse?")]},
        config={
            "callbacks": [CallbackHandler()],
            "run_name": "Shubham Hirani",
        },
    ):
        print(s)

langfuse.flush()  