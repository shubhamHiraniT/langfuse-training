from langfuse import get_client, propagate_attributes
from dotenv import load_dotenv

load_dotenv()

langfuse = get_client()

langfuse.create_prompt(
    name="gujarati_answer_system-prompt",
    prompt="You are an assistant that answers every user message in Gujarati.",
    labels=["production"]
)

langfuse_system_prompt = langfuse.get_prompt("gujarati_answer_system-prompt")
langchain_system_prompt = langfuse_system_prompt.get_langchain_prompt()

print(langchain_system_prompt)


from typing import Annotated
from langchain_ollama import ChatOllama
from typing_extensions import TypedDict
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage

class State(TypedDict):
    messages: Annotated[list, add_messages]

graph_builder = StateGraph(State)

llm = ChatOllama(model="qwen3:4b")

system_prompt = {
    "role": "system",
    "content": langchain_system_prompt
}

def chatbot(state: State):
    messages_with_system_prompt = [system_prompt] + state["messages"]
    response = llm.invoke(messages_with_system_prompt)
    return {"messages": [response]}

graph_builder.add_node("chatbot", chatbot)
graph_builder.set_entry_point("chatbot")
graph_builder.set_finish_point("chatbot")
graph = graph_builder.compile()


from langfuse.langchain import CallbackHandler

with propagate_attributes(trace_name= "managed_prompt", 
                          session_id= "session_managed_prompt",
                          user_id= "user_456",
                          tags=["langgraph", "cookbook", "managed_prompts-chatbot"],
                          metadata={"example": "simple-chatbot", "framework": "langgraph"}):
    for s in graph.stream(
        {"messages": [HumanMessage(content="What is Langfuse?")]},
        config={
            "callbacks": [CallbackHandler()],
            "run_name": "managed prompt chatbot example",
        },
    ):
        print(s)

langfuse.flush()