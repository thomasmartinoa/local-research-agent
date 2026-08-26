from langchain_ollama import ChatOllama
from langchain_core.tools import tool

MODEL = "qwen3:8b"


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It is 28°C and sunny in {city}."


llm = ChatOllama(model=MODEL, temperature=0)
llm_with_tools = llm.bind_tools([get_weather])

response = llm_with_tools.invoke("What's the weather in Chennai?")

print("Content:", response.content)
print("Tool calls:", response.tool_calls)
