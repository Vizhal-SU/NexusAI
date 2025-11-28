import logging
import sys

# 1. Define a custom filter to catch the noise
class SuppressMcpNoise(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        # Filter out the specific Pydantic validation errors from the root logger
        if "Failed to validate notification" in msg:
            return False
        if "CancelledNotification.method" in msg:
            return False
        return True

# 2. Attach the filter to the Root Logger
logging.getLogger().addFilter(SuppressMcpNoise())
logging.getLogger("langchain_google_genai._function_utils").setLevel(logging.CRITICAL)


import asyncio
import os
from typing import TypedDict, List, Annotated
from dotenv import load_dotenv
import operator
import markdown
import webbrowser
import tempfile
import json

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool, Tool
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from lunary import LunaryCallbackHandler
from langchain_core.runnables import RunnableConfig
from tenacity import retry, stop_after_attempt, wait_fixed, retry_if_exception_type
import google.api_core.exceptions



# --- 1. Setup Environment and LLM ---
load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found in .env file")
if not os.getenv("LUNARY_APP_ID"):
    raise ValueError("LUNARY_APP_ID not found in .env file")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", max_retries=0)
handler = LunaryCallbackHandler(app_id=os.getenv("LUNARY_APP_ID"))
config = RunnableConfig({"callbacks": [handler]})

def print_retry_error(retry_state):
    print(f"Rate limit hit! Sleeping for 60s. Attempt {retry_state.attempt_number} failed with: {retry_state.outcome.exception()}")
    
rate_limit_retry = retry(
    stop=stop_after_attempt(10),
    wait=wait_fixed(60),
    retry=retry_if_exception_type(
        (google.api_core.exceptions.ResourceExhausted, Exception)
    ),
    before_sleep=print_retry_error
)




# --- 2. Main Asynchronous Workflow ---
async def main():
    """Connects to all tool servers and runs the agent workflow."""
    
    print("Initializing Multi-Server MCP Client...")
    mcp_client = MultiServerMCPClient({
        "nexusai_main": {
            "transport": "streamable_http",
            "url": "http://127.0.0.1:8000/mcp", # URL to your main fastmcp server
        },
        "bright_data": {
            "url": f"https://mcp.brightdata.com/sse?token={os.getenv('OPENROUTER_API_KEY')}",
            "transport": "sse",
        }
    })

    print("Fetching tools from remote server...")

    tools = await mcp_client.get_tools()
    for t in tools:
        t.handle_tool_error = True  # Continue on tool errors
    print("Available tools:", [tool.name for tool in tools])
    
    all_tools = tools
    print(f"Total tools available to agent: {len(all_tools)}")
    
    executor_node = ToolNode(all_tools)
    llm_with_tools = llm.bind_tools(all_tools)
    
    # --- 4. Define Agent State ---
    class AgentState(TypedDict):
        messages: Annotated[list[BaseMessage], operator.add]
        persona: str

    
    # --- Node Definitions ---
    @rate_limit_retry
    def router_node(state: AgentState):
        """Inspects the query and updates the persona in the state."""
        query = state['messages'][0].content.lower()
        derivatives_keywords = ["option", "call", "put", "vega", "straddle", "futures", "expiry"]
        if any(keyword in query for keyword in derivatives_keywords):
            print("--- ROUTER: Setting persona to Derivatives Trader ---")
            return {"persona": "derivatives"}
        else:
            print("--- ROUTER: Setting persona to Stock Analyst ---")
            return {"persona": "stock"}

    @rate_limit_retry
    def stock_planner_node(state: AgentState):
        """The Stock Analyst persona who creates a research plan."""
        print("--- PLANNER (Stock Analyst) ---")
        prompt = f"""You are a world-class equity research analyst. Your goal is to create a comprehensive research plan to answer the user's query.

                    **First, identify all the independent pieces of information you need to collect.** For example, fundamentals, news, and technical indicators are all separate and can be gathered simultaneously.

                    **Second, you can and should generate a list of *multiple* parallel tool calls to gather this information in a single step.** Only create a plan for sequential tasks (like scraping a URL you don't have yet) in a later step.

                    **Conversation History (What we've done so far):**
                    {state['messages'][1:]}

                    **Original User Query:**
                    {state['messages'][0].content}

                    Based on this, you must respond by generating a list of all the tool calls that can be run in parallel right now. 
                    **IMPORTANT FOR READING/SUMMARIZATION:**
                    - Do NOT use 'scrape_as_markdown' followed by a summary tool. This uses too many tokens.
                    - **ALWAYS use 'research_url_with_rag'** directly. Pass the URL and your specific question (e.g. "Summarize the risk factors") to it.
                    - Only use 'scrape_as_markdown' if you need to extract a specific tiny data point (like a single number).
                    - The task can be done in mutiple steps. So functions like summarize document need to be done in later steps after getting the url, scraping it and then passing it in the required format.
                    - If any tool fails, ignore and move ahead with the rest of the tools.
                """
        response = llm_with_tools.invoke(prompt, config=config)
        # print("Plan: ", response)
        return {"messages": [response]}

    @rate_limit_retry
    def derivatives_planner_node(state: AgentState):
        """The Derivatives Trader persona who creates a research plan."""
        print("--- PLANNER (Derivatives Trader) ---")

        prompt = f"""You are a sharp options trader. Your goal is to create a comprehensive research plan to answer the user's query.

                **First, identify all the independent pieces of information you need to collect.** For example, fundamentals, news, and technical indicators are all separate and can be gathered simultaneously.

                **Second, you can and should generate a list of *multiple* parallel tool calls to gather this information in a single step.** Only create a plan for sequential tasks (like scraping a URL you don't have yet) in a later step.

                **Conversation History (What we've done so far):**
                {state['messages'][1:]}

                **Original User Query:**
                {state['messages'][0].content}

                Based on this, you must respond by generating a list of all the tool calls that can be run in parallel right now.
                **IMPORTANT FOR READING/SUMMARIZATION:**
                    - Do NOT use 'scrape_as_markdown' followed by a summary tool. This uses too many tokens.
                    - **ALWAYS use 'research_url_with_rag'** directly. Pass the URL and your specific question (e.g. "Summarize the risk factors") to it.
                    - Only use 'scrape_as_markdown' if you need to extract a specific tiny data point (like a single number).
                    - The task can be done in mutiple steps. So functions like summarize document need to be done in later steps after getting the url, scraping it and then passing it in the required format.
                    - If any tool fails, ignore and move ahead with the rest of the tools.
        """
        
        response = llm_with_tools.invoke(prompt, config=config)
        # print(response)
        return {"messages": [response]}

    @rate_limit_retry
    def should_synthesize_or_replan(state: AgentState):
        """Checks if the collected data is sufficient or if re-planning is needed."""
        print("--- DECIDING: Should we synthesize or re-plan? ---")
        prompt = f"""You are a supervisor reviewing the research so far. Given the original query and the data collected, is there enough information to write a comprehensive final report?

            Original Query: {state['messages'][0].content}
            
            Collected Data and Reasoning History:
            {state['messages'][1:]}
            
            Think step-by-step:
            1.  What was the original goal? (e.g., "summarize risk factors")
            2.  What data has been collected? (e.g., "I just have a URL" or "I just have raw text" or "I have the final summary")
            3.  Is this data sufficient to answer the original goal?
            
            Based on this, answer with a single word: "Re-plan" or "Synthesize".
            If any tool fails, ignore and move ahead with the rest of the tools.
            """
        
        response = llm.invoke(prompt)
        
        if "synthesize" in response.content.lower():
            print("--- DECISION: Data collected. Synthesizing. ---")
            return "synthesizer"
        else:
            print("--- DECISION: Insufficient data. Re-planning. ---")
            return f"{state['persona']}_planner"

    @rate_limit_retry
    def synthesizer_node(state: AgentState):
        """Writes the final report."""
        print("--- SYNTHESIZER ---")
        prompt =  f"""You are an expert financial analyst. Synthesize the following collected data into a comprehensive, well-structured report.
            In addition to the data; explain how the different signals confirm or contradict each other. Conclude with a final summary of the overall outlook.
            
            Collected Data is in the conversation history below.
            
            Conversation History:
            {state['messages']}

            List the tools and their results that you used at the beginning of the report for clarity.
            Generate your final, detailed report based on the collected data. 
            Format it to be colorful, clear and professional with emojis from the standard Unicode set wherever needed to enhance clarity.
            The report should be in English only. Do not add any text in other languages.
            """
        response = llm.invoke(prompt, config=config)
        return {"messages": [response]}

    # --- 5. Assemble the Graph ---
    workflow = StateGraph(AgentState)
    workflow.add_node("router", router_node)
    workflow.add_node("stock_planner", stock_planner_node)
    workflow.add_node("derivatives_planner", derivatives_planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("synthesizer", synthesizer_node)
    workflow.set_entry_point("router")
    
    def route_after_router(state: AgentState):
        return state['persona'] + "_planner"
        
    workflow.add_conditional_edges("router", route_after_router)
    workflow.add_conditional_edges("executor", should_synthesize_or_replan, {
        "synthesizer": "synthesizer",
        "stock_planner": "stock_planner",
        "derivatives_planner": "derivatives_planner"
    })
    
    workflow.add_edge("stock_planner", "executor")
    workflow.add_edge("derivatives_planner", "executor")
    workflow.add_edge("synthesizer", END)
    
    app = workflow.compile()
    


    # --- 6. Run the Agent ---
    # query = "I am bullish on NVDA and want to find a suitable options strategy for the next monthly expiry."
    query = "Give me a full quantitative and qualitative analysis of Tesla- both stocks and options. Provide me with a detailed report. Search for latest news, SEC filings, fundamentals, technical indicators and option chain data to support your analysis."
    # query = "Find recent articles discussing the potential impact of quantum computing on cybersecurity stocks."
    # query = "Get SEC filing for MSFT and explain it in detail along with its technical indicator and option chains"
    inputs = {"messages": [HumanMessage(content=query)]}
    
    print("\n--- Invoking Agent ---")
    final_state = await app.ainvoke(inputs, config=config)
        
    # --- 7. Generate and Open Report ---
    markdown_content = final_state['messages'][-1].content
    html_content = markdown.markdown(markdown_content)
    report_filename = "report.html"
    with open(report_filename, "w", encoding="utf-8") as f:
        f.write(f"""
            <html>
            <head><title>NexusAI Report</title><style>body {{ font-family: sans-serif; line-height: 1.6; padding: 2em; max-width: 800px; margin: auto; }} h1, h2, h3 {{ color: #333; }} code {{ background-color: #f4f4f4; padding: 2px 4px; border-radius: 4px; }}</style></head>
            <body>{html_content}</body>
            </html>
        """)
    webbrowser.open(f"file://{os.path.realpath(report_filename)}")
    print(f"\n--- FINAL REPORT saved to {report_filename} and opening in your browser... ---")
    await asyncio.sleep(2)


if __name__ == "__main__":
    asyncio.run(main())