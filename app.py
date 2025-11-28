from fastmcp import FastMCP
from dotenv import load_dotenv

load_dotenv()
mcp = FastMCP("NexusAI Financial Tools")

# Import the tool modules here to register the tools with the mcp object
from tools import data_tools, ml_tools, derivatives_tools, rag_tool
