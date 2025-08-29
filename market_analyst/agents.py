from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from market_analyst.tools import (
    analyze,
    redact,
    research,
    to_analyst,
    to_redactor,
    to_researcher,
)

llm = ChatOpenAI(model="gpt-4o-mini")

research_agent = create_react_agent(
    llm,
    tools=[research, to_analyst],
    prompt="You are a market research assistant.",
    name="research_agent",
)

analyst_agent = create_react_agent(
    llm,
    tools=[analyze, to_researcher, to_redactor],
    prompt="You are a market analyst assistant.",
    name="analyst_agent",
)

redactor_agent = create_react_agent(
    llm,
    tools=[redact],
    prompt="You are a market report redactor assistant.",
    name="redactor_agent",
)
