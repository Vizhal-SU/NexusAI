from pydantic import BaseModel, Field
from app import mcp
from tools.forecasting_tool import forecast_volatility_ensemble
from tools.indicators_tool import technical_indicators

# --- Pydantic Input Models ---
class TickerInput(BaseModel):
    ticker: str = Field(..., description="The stock ticker symbol (e.g., 'AAPL', 'MSFT').")

@mcp.tool()
def forecast_volatility(tool_input: TickerInput) -> dict:
    """Forecasts volatility using a pre-trained XGBoost/Transformer model."""
    return forecast_volatility_ensemble(tool_input.ticker)
    
@mcp.tool()
def calculate_technical_indicators(tool_input: TickerInput) -> dict:
    """Calculates key technical indicators like RSI and Moving Averages."""
    return technical_indicators(tool_input.ticker)
