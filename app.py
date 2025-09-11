import streamlit as st
import plotly.graph_objs as go
from stock_predictor import download_data, train_models, predict
from news_sentiment import get_news_sentiment
from risk_detection import calculate_risk
from backtesting import simple_backtest 

st.set_page_config(page_title="Stock Market Prediction App", layout="wide")

st.title("📈 Stock Market Trading & Prediction Platform")

# User Input
ticker = st.text_input(
    "Enter Indian Stock Ticker (example: TCS.NS, INFY.NS, RELIANCE.NS)",
    value="TCS.NS",
    placeholder="Enter stock ticker (e.g., TCS.NS)"
)

# If ticker is entered and not empty, trigger prediction
if ticker:
    with st.spinner("Fetching data and training models..."):
        # Download stock data
        df = download_data(ticker)

        if not df.empty:
            # Train ML models
            best_model, results = train_models(df)

            # Predict future price
            future_price = predict(best_model, df)

            # Sentiment Analysis
            sentiment = get_news_sentiment(ticker)

            # Risk Detection
            risk_level, volatility, sharpe = calculate_risk(df)

            # Backtesting
            backtest = simple_backtest(df)

            # Display Predictions
            st.subheader(f"Prediction for {ticker}")
            st.metric("Predicted Close Price (Next Day)", f"₹{future_price:.2f}")

            # Model Performance
            st.subheader("Model Performance (MSE)")
            st.json({k: v[1] for k, v in results.items()})

            # News Sentiment
            st.subheader("News Sentiment")
            st.write(f"Sentiment Score: {sentiment:.2f}")
            st.progress((sentiment + 1) / 2)  # Normalize between 0 and 1

            # Risk Analysis
            st.subheader("Risk Analysis")
            st.write(f"**Risk Level**: {risk_level}")
            st.write(f"**Volatility**: {volatility:.4f}")
            st.write(f"**Sharpe Ratio**: {sharpe:.4f}")

            # Backtesting Plot
            st.subheader("Backtesting Strategy Performance")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=backtest.index, y=backtest['Cumulative Market Returns'], mode='lines', name='Market Returns'))
            fig.add_trace(go.Scatter(x=backtest.index, y=backtest['Cumulative Strategy Returns'], mode='lines', name='Strategy Returns'))
            fig.update_layout(title="Backtesting Results", xaxis_title="Date", yaxis_title="Returns (₹)", legend_title="Legend")
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.error("No data found for the entered ticker. Please check the symbol and try again.")
