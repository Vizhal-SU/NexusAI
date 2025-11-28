import yfinance as yf
import pandas_ta as ta
from pydantic import BaseModel, Field

class TickerInput(BaseModel):
    ticker: str = Field(..., description="The stock ticker symbol.")

def technical_indicators(ticker: str) -> dict:
    """
    Calculates key technical indicators (RSI, MACD, Bollinger Bands, and SMAs).
    """
    try:
        data = yf.Ticker(ticker).history(period="1y")
        if data.empty:
            return {"error": "Could not fetch historical data."}

        # Use pandas_ta to calculate all indicators at once
        data.ta.rsi(append=True)
        data.ta.macd(append=True)
        data.ta.bbands(append=True)
        data.ta.sma(length=50, append=True)
        data.ta.sma(length=200, append=True)

        latest_indicators = {
            "ticker": ticker,
            "rsi_14": round(data["RSI_14"].iloc[-1], 2),
            "macd": round(data["MACD_12_26_9"].iloc[-1], 2),
            "bollinger_upper": round(data["BBU_20_2.0"].iloc[-1], 2),
            "bollinger_lower": round(data["BBL_20_2.0"].iloc[-1], 2),
            "sma_50": round(data["SMA_50"].iloc[-1], 2),
            "sma_200": round(data["SMA_200"].iloc[-1], 2),
        }
        
        return latest_indicators
        
    except Exception as e:
        return {"error": f"Failed to calculate indicators for {ticker}. Details: {e}"}
    

if __name__ == "__main__":
    tool_input = {'tool_input': {'ticker': 'MSFT'}}
    result = technical_indicators(tool_input.tool_input)
    print(result)