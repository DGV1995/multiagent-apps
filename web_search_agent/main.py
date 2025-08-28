from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from web_search_agent.models import AgentState
from web_search_agent.nodes import search_agent

load_dotenv()


def build_graph():
    workflow = StateGraph(AgentState)

    # Nodes
    workflow.add_node("search_agent", search_agent)

    # Edges
    workflow.add_edge(START, "search_agent")
    workflow.add_edge("search_agent", END)

    return workflow.compile()


if __name__ == "__main__":
    # Build the graph
    graph = build_graph()

    # Run the graph
    result = graph.invoke(
        {
            "query": "Who won the Champions League final in 2015 and who scored the goals?"
        }
    )
    print(result["answer"])
