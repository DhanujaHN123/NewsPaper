"""Temporary AI implementations. Replace with Member 4's package at integration."""
import hashlib
import re

TOPICS = ["technology", "sports", "business", "science", "india", "world",
          "entertainment", "health", "education", "environment", "politics", "space", "startups"]


def classify(text: str) -> str:
    words = set(re.findall(r"[a-z]+", text.lower()))
    vocab = {
        "Technology": {"ai", "technology", "software", "tech", "computer", "startup"},
        "Sports": {"sport", "cricket", "football", "match", "player"},
        "Business": {"business", "market", "company", "economy", "stock"},
        "Science": {"science", "research", "space", "study", "scientist"},
        "India": {"india", "indian", "karnataka", "bengaluru", "delhi"},
        "World": {"world", "global", "international", "united", "country"},
        "Entertainment": {"movie", "film", "music", "actor", "entertainment"},
        "Health": {"health", "medical", "hospital", "doctor", "disease"},
        "Education": {"education", "school", "university", "student", "exam"},
        "Environment": {"climate", "environment", "weather", "energy", "wildlife"},
    }
    scores = {topic: len(words & terms) for topic, terms in vocab.items()}
    best = max(scores, key=scores.get)
    return best.lower() if scores[best] else TOPICS[int(hashlib.md5(text.encode()).hexdigest(), 16) % len(TOPICS)]


def summarize(text: str) -> tuple[str, str]:
    clean = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", clean)
    short = " ".join(sentences[:2])[:500] or "Summary unavailable. Open the source article for details."
    return short, clean[:1800]


def clickbait_score(title: str, body: str) -> float:
    score = 0.0
    if title.isupper() and len(title) > 12: score += 0.3
    if title.count("!") > 1 or title.count("?") > 1: score += 0.2
    if re.search(r"you won't believe|shocking|mind.?blowing|secret", title, re.I): score += 0.35
    if body and len(set(title.lower().split()) & set(body.lower().split())) < 2: score += 0.2
    return min(score, 1.0)


def make_reason(topic: str) -> str:
    return f"Because you follow {topic}."


def rank(article, preference_topics: list[str], muted: list[str]) -> float:
    if article.topic in muted:
        return -1
    return 1.0 if article.topic in preference_topics else 0.25
