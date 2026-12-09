
from src.agents.agents import build_supervisor_agent

# Build the supervisor only once
supervisor = build_supervisor_agent()

# Each conversation needs its own thread ID
config = {
    "configurable": {
        "thread_id": "user_123"
    }
}

print("Research Assistant is ready!")
print("Type 'exit' to stop.\n")

while True:

    query = input("You: ")

    if query.lower().strip() == "exit":
        print("Goodbye!")
        break

    result = supervisor.invoke(
        {
            "messages": [
                {"role": "user", "content": query}
            ]
        },
        config=config
    )

    response = result["messages"][-1].content

    if isinstance(response, list):
        response = "\n".join(
            block["text"]
            for block in response
            if block.get("type") == "text"
        )

    print("\nAssistant:", response)
