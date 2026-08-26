from ddgs import DDGS
from langchain.agents import create_agent
from langchain_core.tools import tool

MODEL = "ollama:qwen3:8b"


@tool
def web_search(query: str) -> str:
    """Search the web for current information on a topic.

    Use this whenever you need facts, news or data you don't already know.
    Returns the top results with titles, URLs and snippets.
    """
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=5))
    if not results:
        return "No results found."
    return "\n\n".join(
        f"TITLE: {r['title']}\nURL: {r['href']}\nSNIPPET: {r['body']}"
        for r in results
    )


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.

    Use for any arithmetic — percentages, growth rates, averages.
    Input must be a valid Python expression, e.g. "44.1e9 / 91".
    """
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"Error: {e}"


SYSTEM_PROMPT = """You are a careful research assistant.

Process:
1. Work out what you need to find.
2. Use web_search to gather information. Search again with different wording
   if the first results are thin.
3. Use calculator for any arithmetic — never do maths in your head.
4. Write a clear, structured answer.

Rules:
- Every fact must come from search results, never from memory.
- Always cite the URLs you used.
- If the results don't answer the question, say so.
"""

agent = create_agent(
    model=MODEL,
    tools=[web_search, calculator],
    system_prompt=SYSTEM_PROMPT,
)


def ask(question: str, show_steps: bool = True) -> str:
    """Run the agent, optionally printing each step."""
    final = ""
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="updates",
    ):
        for node, update in chunk.items():
            msg = update["messages"][-1]
            if getattr(msg, "tool_calls", None):
                for call in msg.tool_calls:
                    if show_steps:
                        print(f"   {call['name']}({call['args']})")
            elif msg.content:
                final = msg.content
    return final


``
if __name__ == "__main__":
    print(f"Research agent ready (model: {MODEL})")
    print("Ask a question, or type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue

        print()
        answer = ask(question)
        print(f"\nAgent: {answer}\n")
