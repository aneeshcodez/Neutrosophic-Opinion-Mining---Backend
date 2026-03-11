"""
Neutrosophic Set-Based Sentiment Analysis Module

This module implements the neutrosophic logic for sentiment analysis.
A neutrosophic set is characterized by three components:
  - Truth (T): degree of positive sentiment
  - Indeterminacy (I): degree of uncertainty/neutrality
  - Falsity (F): degree of negative sentiment

Where T + I + F = 1.0 (normalized)
"""

import re
import string
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

analyzer = SentimentIntensityAnalyzer()


def preprocess_text(text: str) -> str:
    """Clean and normalize the input review text."""
    text = text.lower().strip()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^\w\s\!\?\.\,\'\-]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def get_vader_scores(text: str) -> dict:
    """Get VADER sentiment scores for the text."""
    scores = analyzer.polarity_scores(text)
    return {
        "positive": scores["pos"],
        "negative": scores["neg"],
        "neutral": scores["neu"],
        "compound": scores["compound"]
    }


def get_textblob_scores(text: str) -> dict:
    """Get TextBlob sentiment scores for the text."""
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity       # -1 to 1
    subjectivity = blob.sentiment.subjectivity  # 0 to 1
    return {
        "polarity": polarity,
        "subjectivity": subjectivity
    }


def compute_neutrosophic_values(vader_scores: dict, textblob_scores: dict) -> dict:
    """
    Convert traditional sentiment scores into Neutrosophic values (T, I, F).

    Logic:
    - Truth (T): Based on VADER positive score, boosted if TextBlob polarity > 0
    - Falsity (F): Based on VADER negative score, boosted if TextBlob polarity < 0
    - Indeterminacy (I): Based on VADER neutral score, adjusted by subjectivity
    """
    vader_pos = vader_scores["positive"]
    vader_neg = vader_scores["negative"]
    vader_neu = vader_scores["neutral"]
    compound = vader_scores["compound"]

    tb_polarity = textblob_scores["polarity"]
    tb_subjectivity = textblob_scores["subjectivity"]

    tb_pos = max(0, tb_polarity)
    tb_neg = max(0, -tb_polarity)

    alpha = 0.65
    beta = 0.35

    raw_truth = alpha * vader_pos + beta * tb_pos
    raw_falsity = alpha * vader_neg + beta * tb_neg

    uncertainty_factor = (1 - tb_subjectivity) * 0.3
    raw_indeterminacy = vader_neu * (1 - uncertainty_factor) + uncertainty_factor

    if compound >= 0.05:
        raw_truth += 0.05
        raw_indeterminacy = max(0, raw_indeterminacy - 0.03)
    elif compound <= -0.05:
        raw_falsity += 0.05
        raw_indeterminacy = max(0, raw_indeterminacy - 0.03)

    total = raw_truth + raw_indeterminacy + raw_falsity
    if total == 0:
        total = 1.0

    T = round(raw_truth / total, 4)
    I = round(raw_indeterminacy / total, 4)
    F = round(raw_falsity / total, 4)

    diff = round(1.0 - (T + I + F), 4)
    I = round(I + diff, 4)

    return {"truth": T, "indeterminacy": I, "falsity": F}


def classify_sentiment(truth: float, indeterminacy: float, falsity: float, compound: float) -> str:
    """
    Classify the overall sentiment based on neutrosophic values and compound score.
    """
    if compound >= 0.05 and truth > falsity and truth > indeterminacy:
        return "Positive"
    elif compound <= -0.05 and falsity > truth and falsity > indeterminacy:
        return "Negative"
    elif indeterminacy >= truth and indeterminacy >= falsity:
        return "Neutral"
    elif truth > falsity:
        return "Positive"
    elif falsity > truth:
        return "Negative"
    else:
        return "Neutral"


def analyze_review_neutrosophic(review_text: str) -> dict:
    """
    Main function: Full neutrosophic sentiment analysis pipeline.

    Steps:
    1. Preprocess the text
    2. Get VADER sentiment scores
    3. Get TextBlob sentiment scores
    4. Compute Neutrosophic T, I, F values
    5. Classify sentiment
    6. Return structured result
    """
    cleaned_text = preprocess_text(review_text)

    vader_scores = get_vader_scores(cleaned_text)
    textblob_scores = get_textblob_scores(cleaned_text)

    neutrosophic = compute_neutrosophic_values(vader_scores, textblob_scores)

    sentiment = classify_sentiment(
        neutrosophic["truth"],
        neutrosophic["indeterminacy"],
        neutrosophic["falsity"],
        vader_scores["compound"]
    )

    return {
        "review": review_text,
        "sentiment": sentiment,
        "truth": neutrosophic["truth"],
        "indeterminacy": neutrosophic["indeterminacy"],
        "falsity": neutrosophic["falsity"]
    }
