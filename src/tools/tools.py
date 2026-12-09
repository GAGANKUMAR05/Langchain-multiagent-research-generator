
from langchain.tools import tool
from dotenv import load_dotenv
from langchain_tavily import TavilySearch, TavilyExtract

load_dotenv()

tavily = TavilySearch(
    max_results=5,
    topic="general"
)

extractor = TavilyExtract()


@tool
def web_search(query: str) -> str:
    """Search the web for information about a given query."""

    result = tavily.invoke({"query": query})

    if not result.get("results"):
        return "No search results found."

    out = []

    for r in result.get("results", []):
        out.append(
            f"""
Title: {r.get('title', 'N/A')}
URL: {r.get('url', 'N/A')}
Published date: {r.get('published_date', 'Unknown')}
Content: {r.get('content', '')[:1000]}
"""
        )

    return "\n\n----\n\n".join(out)


@tool
def extract_webpage(url: str) -> str:
    """Extract the main content from a webpage URL."""

    result = extractor.invoke({"urls": [url]})

    if not result.get("results"):
        return "No content could be extracted."

    out = []

    for r in result["results"]:
        out.append(
            f"URL: {r.get('url', 'N/A')}\n"
            f"Content: {r.get('raw_content', 'No content found')[:5000]}"
        )

    return "\n\n----\n\n".join(out)
