from ddgs import DDGS
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

MODEL = "qwen3:8b"
MAX_STEPS = 5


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


TOOLS = {"web_search": web_search}

llm = ChatOllama(model=MODEL, temperature=0)
llm_with_tools = llm.bind_tools(list(TOOLS.values()))



def run_agent(question: str):
    messages = [
        SystemMessage(content=(
            "You are a research assistant. Use web_search to find facts before "
            "answering. You may search more than once with different queries. "
            "Never answer from memory — every fact must come from search results. "
            "Cite the URLs you used."
        )),
        HumanMessage(content=question),
    ]

    for step in range(1, MAX_STEPS + 1):
        print(f"\n--- step {step}: asking the model ---")
        response = llm_with_tools.invoke(messages)
        messages.append(response)


        if not response.tool_calls:
            return response.content


        for call in response.tool_calls:
            name = call["name"]
            args = call["args"]
            print(f"     model wants: {name}({args})")

            tool_fn = TOOLS.get(name)
            if tool_fn is None:
                result = f"Error: no tool named {name}"
            else:
                result = tool_fn.invoke(args)

            print(f"     got {len(str(result))} chars back")


            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Hit the step limit without finishing."


if __name__ == "__main__":
    answer = run_agent("What are the main trends in AI agents in 2026?")
    print("\n" + "=" * 60)
    print("FINAL ANSWER:\n")
    print(answer)
