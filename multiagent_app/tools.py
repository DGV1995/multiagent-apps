from langchain.tools import tool
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")


@tool
def web_search(query: str):
    """
    This tool performs a real-time web search.

    Will take a plain-text query, send it to the search engine, and return the results.

    Args:
        query (str): The search query.

    Returns:
        str: A formatted string of search results.
    """

    print("---- WEB SEARCH TOOL ----")
    response = llm.invoke(f"Give this information: {query}")
    return response.content


@tool
def add(x: int | float, y: int | float) -> int | float:
    """
    Takes two numbers and add them.

    This tool will add two numbers and return the result of the add operation.

    Args:
        x (int | float): first parameter
        y (int | float): second parameter

    Returns:
        (int | float): The result of the operation
    """

    print("---- ADD TOOL ----")
    return x + y


@tool
def subtract(x: int | float, y: int | float) -> int | float:
    """
    Takes two numbers and do a subtract operation.

    This tool will execute a subtract operation between two numbers and return the result of the substract operation.

    Args:
        x (int | float): first parameter
        y (int | float): second parameter

    Returns:
        (int | float): The result of the operation
    """

    print("---- SUBTRACT TOOL ----")
    return x - y


@tool
def multiply(x: int | float, y: int | float) -> int | float:
    """
    Takes two numbers and multiply them.

    This tool will multiply two numbers and return the result of the multiply operation.

    Args:
        x (int | float): first parameter
        y (int | float): second parameter

    Returns:
        (int | float): The result of the operation
    """

    print("---- MULTIPLY TOOL ----")
    return x * y


@tool
def divide(x: int | float, y: int | float) -> int | float:
    """
    Takes two numbers and divide them.

    This tool will divide two numbers and return the result of the divide operation.

    Args:
        x (int | float): first parameter
        y (int | float): second parameter

    Returns:
        (int | float): The result of the operation
    """

    print("---- DIVIDE TOOL ----")
    return x / y
