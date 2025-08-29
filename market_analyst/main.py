from langgraph_swarm import create_swarm

from market_analyst.agents import analyst_agent, redactor_agent, research_agent

if __name__ == "__main__":
    swarm = create_swarm(
        agents=[research_agent, analyst_agent, redactor_agent],
        default_active_agent="research_agent",
    ).compile()

    result = swarm.invoke({"messages": input("Give me a topic:")})

    print(result["messages"][-1].content)
