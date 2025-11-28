import yfinance as yf
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import datetime
from py_vollib.black_scholes.implied_volatility import implied_volatility
from py_vollib.black_scholes.greeks.analytical import delta, gamma, theta, vega
import numpy as np
import re

from app import mcp

class TickerInput(BaseModel):
    ticker: str = Field(..., description="The stock ticker symbol, e.g., MSFT")

class ExpiryInput(BaseModel):
    ticker: str = Field(..., description="The stock ticker symbol")
    expiry_date: str = Field(..., description="An expiration date, e.g., 2025-12-19")

class ContractInput(BaseModel):
    contract_symbol: str = Field(..., description="The full option contract symbol, e.g., O:MSFT251219C00400000")

class StrategyInput(BaseModel):
    ticker: str = Field(..., description="The stock ticker symbol")
    outlook: str = Field(..., description="User's outlook: 'bullish', 'bearish', 'neutral', 'high_volatility', 'low_volatility'")

class ChainInput(BaseModel):
    ticker: str = Field(..., description="The stock ticker symbol")
    expiry_date: str = Field(..., description="An expiration date, e.g., 2025-12-19")
    num_strikes: int = Field(5, description="The number of strikes around the money to return. Default is 5.")


# --- Helper Values ---
# We must assume a risk-free rate. This is common practice.
RISK_FREE_RATE = 0.045

@mcp.tool()
def get_expiration_dates(request: TickerInput) -> dict:
    """
    Fetches the list of available option expiration dates for a ticker.
    """
    try:
        ticker = yf.Ticker(request.ticker)
        expirations = list(ticker.options)
        return {
            "ticker": request.ticker,
            "expiration_dates": expirations
        }
    except Exception as e:
        return {"error": f"Failed to fetch expirations: {str(e)}"}

@mcp.tool()
def get_option_chain(request: ChainInput) -> dict:
    """
    Fetches a filtered option chain (calls and puts) for a specific expiry,
    centered around the current stock price.
    """
    try:
        ticker = yf.Ticker(request.ticker)
        
        # 1. Get the current stock price to find the "at-the-money" (ATM) strike
        stock_price = ticker.history(period="1d")['Close'].iloc[0]
        
        # 2. Get the full chain
        chain = ticker.option_chain(request.expiry_date)
        
        # 3. Find the ATM strike (the one closest to the stock price)
        def find_nearest(array, value):
            array = np.asarray(array)
            idx = (np.abs(array - value)).argmin()
            return array[idx]

        all_strikes = sorted(list(set(chain.calls['strike']).union(set(chain.puts['strike']))))
        atm_strike = find_nearest(all_strikes, stock_price)
        
        # 4. Filter the chain to get just the n strikes above/below the ATM strike
        half_n = request.num_strikes // 2
        atm_index = all_strikes.index(atm_strike)
        
        start_index = max(0, atm_index - half_n)
        end_index = min(len(all_strikes), atm_index + half_n + 1)
        
        relevant_strikes = all_strikes[start_index:end_index]
        
        # Helper to filter the DataFrames
        cols = ['contractSymbol', 'strike', 'lastPrice', 'volume', 'impliedVolatility']
        
        filtered_calls = chain.calls[chain.calls['strike'].isin(relevant_strikes)][cols]
        filtered_puts = chain.puts[chain.puts['strike'].isin(relevant_strikes)][cols]
        
        return {
            "ticker": request.ticker,
            "expiry_date": request.expiry_date,
            "underlying_price": stock_price,
            "calls": filtered_calls.to_dict('records'),
            "puts": filtered_puts.to_dict('records')
        }
    except Exception as e:
        return {"error": f"Failed to fetch filtered option chain: {str(e)}"}

@mcp.tool()
def calculate_option_greeks(request: ContractInput) -> dict:
    """Calculates the Greeks and IV using Black-Scholes."""
    try:
        # --- 1. Get Data & Parse Ticker ---
        option = yf.Ticker(request.contract_symbol)
        opt_info = option.info
        
        clean_symbol = request.contract_symbol.replace("O:", "")
        match = re.match(r"([A-Z]+)", clean_symbol)
        stock_ticker = match.group(1) if match else None
        
        if not stock_ticker: 
            return {"error": "Could not parse ticker"}

        stock = yf.Ticker(stock_ticker)
        history = stock.history(period="1d")
        if history.empty: 
            return {"error": "No stock history"}
        stock_price = history['Close'].iloc[0]

        # --- 2. Prepare Inputs ---
        S = stock_price
        K = opt_info.get('strikePrice')
        
        # Price Logic
        P = opt_info.get('lastPrice') or opt_info.get('regularMarketPrice')
        if P is None:
            bid = opt_info.get('bid', 0)
            ask = opt_info.get('ask', 0)
            if bid > 0 and ask > 0: 
                P = (bid + ask) / 2
            else: 
                P = opt_info.get('previousClose')
        
        if P is None or K is None: 
            return {"error": "Missing Price or Strike"}

        # Time to Expiry (t)
        if 'expireDate' not in opt_info:
            return {"error": "Expiration date not found."}
        expiry_dt = datetime.datetime.fromtimestamp(opt_info['expireDate'])
        t = (expiry_dt - datetime.datetime.now()).total_seconds() / (365.25 * 24 * 60 * 60)
        
        if t <= 0: 
            return {"error": "Option has expired."}
        
        r = RISK_FREE_RATE
        
        # Determine Flag (Call/Put)
        raw_type = opt_info.get('optionType', 'CALL').upper()
        if 'PUT' in raw_type: flag = 'p'
        elif 'CALL' in raw_type: flag = 'c'
        else: flag = 'p' if 'P' in request.contract_symbol else 'c'

        # --- 3. Calculations ---
        try:
            # Calculate IV
            sigma = implied_volatility(P, S, K, t, r, flag)
            
            # Calculate Greeks individually
            d = delta(flag, S, K, t, r, sigma)
            g = gamma(flag, S, K, t, r, sigma)
            v = vega(flag, S, K, t, r, sigma)
            th = theta(flag, S, K, t, r, sigma)
            
            # Formatting:
            # Vega: typically shown as change per 1% vol change (divide by 100)
            # Theta: typically shown as daily decay (divide by 365)
            greeks_result = {
                "delta": round(d, 4),
                "gamma": round(g, 4),
                "vega": round(v * 0.01, 4), 
                "theta": round(th / 365, 4)
            }

        except Exception as math_err:
             # This usually happens if the option is deep ITM/OTM and IV can't be solved
             return {
                 "error": f"Math calculation failed (IV likely undefined): {str(math_err)}", 
                 "market_price": P,
                 "note": "Could not calculate Greeks for this specific price/strike combination."
             }

        return {
            "symbol": request.contract_symbol,
            "underlying_ticker": stock_ticker,
            "underlying_price": S,
            "strike_price": K,
            "market_price": P,
            "implied_volatility": round(sigma, 4),
            "greeks": greeks_result
        }
    except Exception as e:
        return {"error": f"Failed to calculate Greeks: {str(e)}"}
    

@mcp.tool()
def find_options_strategies(request: StrategyInput) -> dict:
    """
    Suggests a simple, common options strategy based on an outlook.
    """
    try:
        ticker = yf.Ticker(request.ticker)
        
        # Get data for the nearest expiry
        expiry = ticker.options[0]
        chain = ticker.option_chain(expiry)
        
        # Get current stock price and find At-The-Money (ATM) strike
        history = ticker.history(period="1d")
        if history.empty:
            return {"error": f"Could not fetch history for {request.ticker}"}
        S = history['Close'].iloc[0]

        atm_strike = min(chain.calls['strike'], key=lambda x:abs(x-S))
        
        if request.outlook == "bullish":
            strategy = "Bull Call Spread"
            desc = "A defined-risk bullish strategy. Buy an at-the-money call and sell a further out-of-the-money call."
        elif request.outlook == "bearish":
            strategy = "Bear Put Spread"
            desc = "A defined-risk bearish strategy. Buy an at-the-money put and sell a further out-of-the-money put."
        elif request.outlook == "high_volatility":
            strategy = "Long Straddle"
            desc = f"A strategy to profit from a large price move in either direction. Buy one at-the-money call and one at-the-money put (e.g., at the {atm_strike} strike)."
        else: # low_volatility or neutral
            strategy = "Iron Condor"
            desc = "A defined-risk, neutral strategy that profits if the stock price stays within a range. Involves selling a put spread and a call spread."

        return {
            "outlook": request.outlook,
            "strategy_name": strategy,
            "description": desc,
            "example_expiry": expiry,
            "at_the_money_strike": atm_strike
        }
    except Exception as e:
        return {"error": f"Failed to find strategy: {str(e)}."}
    

if __name__ == "__main__":
    import json
    
    print("STARTING LIVE DERIVATIVES TOOL TEST...")
    
    print("\n--- 1. Testing get_expiration_dates ---")
    ticker_input = TickerInput(ticker="MSFT")
    exp_result = get_expiration_dates(ticker_input)
    
    if "error" in exp_result:
        print(f"Error: {exp_result['error']}")
        exit()
    
    dates = exp_result.get("expiration_dates", [])
    print(f"Found {len(dates)} expiration dates.")
    print(f"First 3: {dates[:3]}")
    
    if not dates:
        print("No expirations found. Cannot proceed.")
        exit()

    print("\n--- 2. Testing get_option_chain ---")
    first_expiry = dates[0]
    print(f"Fetching chain for {first_expiry}...")
    
    chain_input = ChainInput(ticker="MSFT", expiry_date=first_expiry, num_strikes=3)
    chain_result = get_option_chain(chain_input)
    
    if "error" in chain_result:
        print(f"Error: {chain_result['error']}")
        exit()
        
    calls = chain_result.get("calls", [])
    print(f"Found {len(calls)} calls and {len(chain_result.get('puts', []))} puts centered around money.")
    
    if not calls:
        print("No call options found. Cannot proceed.")
        exit()

    print("\n--- 3. Testing calculate_option_greeks ---")
    test_contract = calls[0]['contractSymbol']
    print(f"Calculating Greeks for: {test_contract}")
    
    contract_input = ContractInput(contract_symbol=test_contract)
    greeks_result = calculate_option_greeks(contract_input)
    
    print("Greeks Result:")
    print(json.dumps(greeks_result, indent=2))

    print("\n--- 4. Testing find_options_strategies ---")
    strategy_input = StrategyInput(ticker="MSFT", outlook="bullish")
    strategy_result = find_options_strategies(strategy_input)
    
    print("Strategy Result:")
    print(json.dumps(strategy_result, indent=2))
    
    print("\nALL TESTS COMPLETED")