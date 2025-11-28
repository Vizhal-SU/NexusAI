import os
import requests
from datetime import date, timedelta
from pydantic import BaseModel, Field
from app import mcp

# --- API Configuration ---
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
FINNHUB_BASE_URL = "https://finnhub.io/api/v1"

if not FINNHUB_API_KEY:
    raise ValueError("FINNHUB_API_KEY environment variable not set.")

# --- Pydantic Input Models ---
class TickerInput(BaseModel):
    ticker: str = Field(..., description="The stock ticker symbol (e.g., 'AAPL', 'MSFT').")

class SecFilingInput(BaseModel):
    ticker: str = Field(..., description="The stock ticker symbol.")
    filing_type: str = Field("10-K", description="The type of SEC filing (e.g., '10-K', '10-Q').")

# --- Helper Function ---
def finnhub_request(endpoint: str, params: dict) -> dict | list:
    """Helper function to make requests to the Finnhub API."""
    params['token'] = FINNHUB_API_KEY
    try:
        response = requests.get(f"{FINNHUB_BASE_URL}{endpoint}", params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"API request failed: {e}"}

# --- Tool Definitions ---

@mcp.tool()
def get_company_fundamentals(tool_input: TickerInput) -> dict:
    """Gets key financial metrics and company profile from Finnhub."""
    profile = finnhub_request("/stock/profile2", {'symbol': tool_input.ticker})
    metrics = finnhub_request("/stock/metric", {'symbol': tool_input.ticker, 'metric': 'all'})
    
    if "error" in profile or "error" in metrics:
        return {"error": f"Could not retrieve full data for {tool_input.ticker}."}

    return {
        "ticker": profile.get("ticker"), "companyName": profile.get("name"),
        "sector": profile.get("finnhubIndustry"), "marketCap": profile.get("marketCapitalization"),
        "peRatioTTM": metrics.get("metric", {}).get("peTTM"),
    }

@mcp.tool()
def get_company_news(tool_input: TickerInput) -> dict:
    """Finds recent news articles for a company from Finnhub."""
    today = date.today()
    ninety_days_ago = today - timedelta(days=90)
    news_items = finnhub_request("/company-news", {
        'symbol': tool_input.ticker, 
        'from': ninety_days_ago.strftime("%Y-%m-%d"), 
        'to': today.strftime("%Y-%m-%d")
    })
    
    if "error" in news_items or not isinstance(news_items, list):
        return {"error": f"Could not retrieve news for {tool_input.ticker}."}
        
    headlines = [item['headline'] for item in news_items[:5]]
    return {"ticker": tool_input.ticker, "headlines": headlines}

@mcp.tool()
def get_market_news() -> dict:
    """Fetches general market news from Finnhub."""
    news_items = finnhub_request("/news", {'category': 'general'})
    
    if "error" in news_items or not isinstance(news_items, list):
        return {"error": "Could not retrieve general market news."}
        
    headlines = [item['headline'] for item in news_items[:5]] # Get top 5
    return {"headlines": headlines}

@mcp.tool()
def get_sec_filing_url(tool_input: SecFilingInput) -> dict:
    """Gets the URL for a company's latest SEC filing from Finnhub."""
    filings = finnhub_request("/stock/filings", {'symbol': tool_input.ticker})
    
    if "error" in filings or not isinstance(filings, list):
        return {"error": f"Could not retrieve filings for {tool_input.ticker}."}

    for filing in filings:
        if filing.get('form') == tool_input.filing_type:
            return {
                "ticker": tool_input.ticker, "filing_type": tool_input.filing_type,
                "reportUrl": filing.get('reportUrl'), "filingDate": filing.get('filedDate'),
            }
    
    return {"error": f"No '{tool_input.filing_type}' filing found for {tool_input.ticker}."}

@mcp.tool()
def get_insider_trading_summary(tool_input: TickerInput) -> dict:
    """Summarizes recent insider trading activity from Finnhub."""
    today = date.today()
    ninety_days_ago = today - timedelta(days=90)
    transactions = finnhub_request("/stock/insider-transactions", {
        'symbol': tool_input.ticker, 
        'from': ninety_days_ago.strftime("%Y-%m-%d"), 
        'to': today.strftime("%Y-%m-%d")
    })
    
    if "error" in transactions or not transactions.get('data'):
        return {"summary": f"No insider trading data for {tool_input.ticker} in the last 90 days."}

    purchases = sum(1 for txn in transactions['data'] if txn.get('change', 0) > 0)
    sales = sum(1 for txn in transactions['data'] if txn.get('change', 0) < 0)
    net_shares = sum(txn.get('change', 0) for txn in transactions['data'])
    sentiment = "Positive" if net_shares > 0 else "Negative" if net_shares < 0 else "Neutral"

    return {
        "ticker": tool_input.ticker, "period": "Last 90 days",
        "purchase_transactions": purchases, "sale_transactions": sales,
        "insider_sentiment": sentiment,
    }