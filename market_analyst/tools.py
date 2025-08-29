from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph_swarm import create_handoff_tool

llm = ChatOpenAI(model="gpt-4o-mini")

to_analyst = create_handoff_tool(
    agent_name="analyst_agent", description="Transfer to the analyst agent"
)

to_researcher = create_handoff_tool(
    agent_name="research_agent", description="Transfer to the research agent"
)

to_redactor = create_handoff_tool(
    agent_name="redactor_agent", description="Transfer to the redactor agent"
)


@tool
def research(topic: str) -> str:
    """
    This tool performs market research on a given topic.

    Args:
        topic (str): The topic to research.

    Returns:
        str: A summary of the market research findings.
    """

    # Placeholder implementation
    print("---- MARKET RESEARCH TOOL ----")
    print(f"Researching topic: {topic}")

    response = llm.invoke(
        f"""
        You are a market research assistant. Provide a brief summary with 2-3 key points on the following topic: {topic}
        When finished, give the control to the analyst agent for further analysis.
        """
    )
    return response.content


@tool
def analyze(data: str) -> str:
    """
    This tool analyzes market data and provides insights.

    Args:
        data (str): The market data to analyze.

    Returns:
        str: Insights derived from the analysis.
    """

    # Placeholder implementation
    print("---- MARKET ANALYSIS TOOL ----")
    print(f"Analyzing data: {data}")

    response = llm.invoke(
        f"""
        You are a market analyst. Based on the following data, provide insights and recommendations: {data}
        If something is left, give the control to the researcher agent for additional research.
        When finished, give the control to the redactor agent for generating the final report.
        """
    )
    return response.content


@tool
def redact(insights: str) -> str:
    """
    This tool formulates redacts a report based on insights.

    Args:
        insights (str): The insights to base the report on.

    Returns:
        str: A one-page report.
    """

    # Placeholder implementation
    print("---- REDACTION TOOL ----")
    print(f"Creating report based on insights: {insights}")

    response = llm.invoke(
        f"""
        You are a redactor. Based on the following insights, create a one-page report and include some stock recomendations: {insights}.
        This is the final step, so do not give the control to any other agent.
        """
    )
    return response.content
