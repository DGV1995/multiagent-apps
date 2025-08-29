from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from multiagent_app.models import AgentState
from multiagent_app.tools import add, divide, multiply, subtract, web_search

llm = ChatOpenAI(model="gpt-4.1-nano", temperature=0.7)


def _execute_react_call(state: AgentState, tools: list) -> str:
    """
    Generic method for creating and invoking a ReAct agent.

    Args:
        state (AgentState): The shared agents state.
        tools (list): The list of tools the agent can use.

    Returns:
        str: The agent result
    """

    agent = create_react_agent(llm, tools=tools)
    result = agent.invoke({"messages": state["query"]})
    return {"answer": result["messages"][-1].content}


def router_agent(state: AgentState) -> AgentState:
    """
    Captures a user query from the command line and updates the state.

    This function acts as an input node in the LangGraph workflow. It prompts the user
    to enter a query via the console, then stores that input in the shared state under
    the 'user_query' key, which will be used to route to the appropriate agents.

    Args:
        state (AgentState): The current state dictionary (can be empty or partially filled).

    Returns:
        dict: Updated state containing the user's query.
    """

    print("---- Input Node ----")

    # Ask the user for a query via the console
    state["query"] = input("Input user query: ")
    return state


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

    print("---- Search Agent Node ----")
    return _execute_react_call(state=state, tools=[web_search])


def math_agent(state: AgentState) -> AgentState:
    """
    A math-solving agent that uses the LLM to process and solve math problems.

    Args:
        state (AgentState): Contains the user's query.

    Returns:
        dict: Updated state with the computed answer from the LLM.
    """

    print("---- Math Agent Node ----")
    return _execute_react_call(state=state, tools=[add, subtract, multiply, divide])
