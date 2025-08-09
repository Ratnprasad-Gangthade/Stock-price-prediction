import numpy as np

def calculate_volatility(prices):
    """Calculate daily returns volatility (Annualized)"""
    returns = prices.pct_change().dropna()
    volatility = np.std(returns) * np.sqrt(252)  # Annualized volatility
    return float(volatility)

def calculate_sharpe_ratio(prices, risk_free_rate=0.01):
    """Calculate Sharpe Ratio of returns"""
    returns = prices.pct_change().dropna()
    excess_returns = returns - risk_free_rate / 252
    sharpe_ratio = np.mean(excess_returns) / np.std(excess_returns)
    sharpe_ratio = sharpe_ratio * np.sqrt(252)  # Annualize Sharpe
    return float(sharpe_ratio)

def calculate_risk(data):
    """Calculate risk level, volatility, and Sharpe ratio"""
    returns = data['Close'].pct_change().dropna()

    volatility = returns.std()
    volatility = float(volatility)  # 🔥 Always force it to float

    if volatility > 0.03:
        risk_level = "High"
    elif volatility > 0.02:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    sharpe_ratio = returns.mean() / volatility if volatility != 0 else 0
    sharpe_ratio = float(sharpe_ratio)

    return risk_level, volatility, sharpe_ratio
