import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

api_key = "666bd9722ac340c096e7ea0988e43a27"

def get_news_sentiment(ticker):
    url = f"https://newsapi.org/v2/everything?q={ticker}&sortBy=publishedAt&apiKey={api_key}"
    response = requests.get(url)
    news = response.json()

    analyzer = SentimentIntensityAnalyzer()
    sentiment_score = 0
    articles = news.get('articles', [])
    
    if not articles:
        return 0  # No news available

    for article in articles[:5]:  # Analyze top 5 articles
        title = article.get('title', '')
        sentiment_score += analyzer.polarity_scores(title)['compound']

    return sentiment_score / len(articles[:5])
