from datetime import datetime, time

import pandas as pd

from neurograph.nlp.news_pipeline import NewsItem, assign_trading_day, daily_sentiment
from neurograph.nlp.sentiment import lexicon_score

DAYS = pd.DatetimeIndex(pd.bdate_range("2024-01-02", periods=10))


def test_lexicon_polarity_and_negation():
    assert lexicon_score("record profit and strong growth") > 0
    assert lexicon_score("fraud lawsuit and losses") < 0
    assert lexicon_score("not strong growth") < 0  # negator flips the sign
    assert lexicon_score("") == 0.0
    assert -1 <= lexicon_score("beat beat beat") <= 1


def test_article_before_close_is_used_same_day():
    d = assign_trading_day(datetime(2024, 1, 3, 10, 0), DAYS, time(16, 0))
    assert d == pd.Timestamp("2024-01-03")


def test_article_after_close_moves_to_next_trading_day():
    d = assign_trading_day(datetime(2024, 1, 3, 18, 0), DAYS, time(16, 0))
    assert d == pd.Timestamp("2024-01-04")


def test_weekend_news_is_used_on_next_trading_day():
    d = assign_trading_day(datetime(2024, 1, 6, 9, 0), DAYS, time(16, 0))  # Saturday
    assert d == pd.Timestamp("2024-01-08")


def test_duplicates_counted_once_and_future_retrievals_rejected():
    items = [
        NewsItem("1", datetime(2024, 1, 2, 9), datetime(2024, 1, 2, 9, 5), "Strong growth"),
        NewsItem("2", datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 2, 9, 31), "strong  GROWTH"),
        NewsItem("3", datetime(2024, 1, 3, 9), datetime(2024, 1, 2, 8), "loss"),  # retrieved before published
    ]
    series, stats = daily_sentiment(items, DAYS)
    assert stats["duplicates"] == 1
    assert stats["rejected_retrieved_before_published"] == 1
    assert stats["used"] == 1
    assert series.loc[pd.Timestamp("2024-01-02")] > 0


def test_daily_series_has_no_value_on_days_without_news():
    series, _ = daily_sentiment([], DAYS)
    assert series.isna().all() and len(series) == len(DAYS)
