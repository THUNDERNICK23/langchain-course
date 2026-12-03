from typing import List

from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from tavily import TavilyClient
from langchain_tavily import TavilySearch

class Source(BaseModel):
    """Schema for the source used by agent"""

    url:str = Field(description="The url of the source")

class AgentResponse(BaseModel):
    """Schema for agent response"""

    answer:str = Field(description="The agents answer to query=")
    sources:List[Source] = Field(default_factory=list, description="The list of sources used by the agent to answer the query")

load_dotenv()

# tavily = TavilyClient()

# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches over internet.
#     Args:
#         query: The query to search for.
#     Returns:
#         The search results.
#     """
#     print(f"Searching for: {query}")
#     return tavily.search(query)


llm = ChatOllama(model="gpt-oss:20b")
# llm2 = ChatGoogleGenerativeAI(model="gemini-3.8-flash")
tools = [TavilySearch()]
agent = create_agent(llm, tools, response_format=AgentResponse)

def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages": HumanMessage(content="search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details?")})
    print(result)


if __name__ == "__main__":
    main()