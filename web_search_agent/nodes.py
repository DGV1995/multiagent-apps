from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from web_search_agent.models import AgentState
from web_search_agent.tools import serper_search

llm = ChatOpenAI(model="gpt-4.1-nano", temperature=0.7)


def search_agent(state: AgentState) -> AgentState:
    """
    Executes a ReAct-style agent that processes a user query.

    This function takes the current state (which includes the user's question),
    creates an agent using the OpenAI language model and the `serper_search` tool,
    then runs the agent to get a response. The final answer is returned as updated state.

    Args:
        state (AgentState): A dictionary with the user's query.

    Returns:
        dict: Updated state with the generated answer.
    """

    agent = create_react_agent(llm, tools=[serper_search])
    result = agent.invoke({"messages": state["query"]})
    return {"answer": result["messages"][-1].content}
