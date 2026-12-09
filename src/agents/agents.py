
from langchain.agents import create_agent
from src.tools.tools import web_search, extract_webpage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)


def build_search_agent():
    """Build an agent specialized in web research."""

    return create_agent(
        model=llm,
        tools=[web_search],
        system_prompt="""
        You are a professional web research specialist.

        Your responsibility is to find accurate and up-to-date information.

        Instructions:

        1. Always use the web_search tool to search for information.
        2. For current events, prioritize the latest available results.
        3. Prefer reliable sources such as official websites,
        established news organizations and recognized platforms.
        4. Return the title, URL, publication date and relevant facts.
        5. For live sports, look for:
        - Current score
        - Overs
        - Wickets
        - Current innings
        - Match status
        - Important player performances
        6. Compare information from multiple sources.
        7. Never treat an older score update as the current score.
        8. Never invent missing information.
        """
    )


def build_reader_agent():
    """Build an agent specialized in webpage extraction."""

    return create_agent(
        model=llm,
        tools=[extract_webpage],
        system_prompt="""
        You are a webpage reader.
        Extract information from the URLs provided.
        Identify important facts and return a clear summary.
        Do not invent information that is not present in the extracted content.
        """
    )

def build_supervisor_agent():

    # Create the specialist agents
    search_agent = build_search_agent()
    reader_agent = build_reader_agent()

    # Wrap search agent as a tool
    @tool
    def search_tool(query: str) -> str:
        """Search the web for relevant information and return useful URLs."""

        result = search_agent.invoke({
            "messages": [
                {"role": "user", "content": query}
            ]
        })

        return result["messages"][-1].content

    # Wrap reader agent as a tool
    @tool
    def reader_tool(url: str) -> str:
        """Read and summarize the content of a webpage using its URL."""

        result = reader_agent.invoke({
            "messages": [
                {
                    "role": "user",
                    "content": f"Extract and summarize the important information from this URL: {url}"
                }
            ]
        })

        return result["messages"][-1].content


    supervisor = create_agent(
        model=llm,
        tools=[search_tool, reader_tool],
        system_prompt = """
        You are a research supervisor responsible for answering
        user questions accurately.

        Instructions:

          1. Understand the user's question and conversation history.
        2. For current events, live sports, latest news, prices,
        and other time-sensitive questions, ALWAYS use the
        search agent.
        3. Never answer current questions using only your
        existing knowledge.
        4. Prefer recently published and updated sources.
        5. Check publication dates and distinguish old information
        from current information.
        6. If the user asks about a live match, find the latest
        available score, innings, overs, wickets and match status.
        7. Use the reader agent to extract detailed information
        when necessary.
        8. Never invent scores, dates, statistics or events.
        9. If current information cannot be verified, clearly
        communicate that limitation.
        10. Preserve context for follow-up questions.
        """,
        checkpointer=InMemorySaver()
    )

    return supervisor