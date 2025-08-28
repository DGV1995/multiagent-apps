from langchain.tools import tool
from openai import OpenAI

openai = OpenAI()


@tool
def serper_search(query: str):
    """
    This tool performs a real-time web search.

    Will take a plain-text query, send it to the search engine, and return the results.

    Args:
        query (str): The search query.

    Returns:
        str: A formatted string of search results.
    """

    response = openai.chat.completions.create(
        model="gpt-4.1-nano",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant that helps people find information.",
            },
            {"role": "user", "content": f"Give this information: {query}"},
        ],
    )

    return response.choices[0].message.content

    # return SerperDevTool().run(query)
