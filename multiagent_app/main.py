from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor  # noqa: F401

from multiagent_app.tools import add, divide, multiply, subtract, web_search

llm = ChatOpenAI(model="gpt-4o-mini")


if __name__ == "__main__":
    # Create agents with their respective tools
    search_agent = create_react_agent(
        llm,
        tools=[web_search],
        prompt="You are a helpful search assistant.",
        name="search_agent",
    )
    math_agent = create_react_agent(
        llm,
        tools=[add, subtract, multiply, divide],
        prompt="You are a helpful math assistant.",
        name="math_agent",
    )

    # Create the supervisor to manage the agents (agents do not communicate with each other)
    supervisor = create_supervisor(
        agents=[search_agent, math_agent],
        model=ChatOpenAI(model="gpt-4o-mini"),
        prompt="You have to help the user with their query by deciding which agent to use.",
    ).compile(checkpointer=InMemorySaver())

    result = supervisor.invoke(
        {"messages": input("User input: ")},
        config={"configurable": {"thread_id": "dummy id"}},
    )
    print(result["messages"][-1].content)
