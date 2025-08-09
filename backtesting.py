import numpy as np
import pandas as pd

def simple_backtest(data):
    data = data.copy()
    data['Returns'] = data['Close'].pct_change()
    data['Strategy'] = np.where(data['Returns'] > 0, 1, -1)
    data['Strategy_Returns'] = data['Returns'] * data['Strategy']

    # Cumulative returns
    data['Cumulative Market Returns'] = (1 + data['Returns']).cumprod()
    data['Cumulative Strategy Returns'] = (1 + data['Strategy_Returns']).cumprod()
    
    return data
