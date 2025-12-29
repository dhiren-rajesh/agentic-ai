from phi.agent import Agent
from phi.model.groq import Groq
from phi.tools.yfinance import YFinanceTools
from phi.tools.duckduckgo import DuckDuckGo

import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")


# Web Search Agent
websearch_agent=Agent(
    name="WebSearchAgent",
    role="Search Web for financial information using DuckDuckGo",
    model=Groq(id="llama3-groq-70b-8192-tool-use-preview"),
    tools=[DuckDuckGo()],
    instructions="Provide me with the source of your information.",
    show_tools_calls=True,
    markdown=True
)

# Financial Agent
financial_agent=Agent(
    name="FinancialAgent",
    role="Provide financial data using YFinanceTools",
    model=Groq(id="llama3-groq-70b-8192-tool-use-preview"),
    tools=[YFinanceTools(stock_price=True, analyst_recommendations=True, stock_fundamentals=True, company_news=True)],
    instructions="Use tables to present data,",
    show_tools_calls=True,
    markdown=True
)

# Multi AI Agent
multi_ai_agent=Agent(
    team=[websearch_agent, financial_agent],
    name="MultiAIAgent",
    instructions=["Collaborate to provide accurate financial information.","Provide sources for all data used.","Use tables to present financial data."],
    show_tool_calls=True,
    markdown=True
)

multi_ai_agent.print_response("Summarize NVDA stock performance and recent news.", stream=True)