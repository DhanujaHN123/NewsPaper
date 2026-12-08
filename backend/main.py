"""Brief news app API. Run from this directory with: uvicorn main:app --reload"""
from __future__ import annotations

import html
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import feedparser
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import (JSON, DateTime, Float, ForeignKey, Integer, String, Text,
                        create_engine, select, desc, func)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker
from passlib.context import CryptContext
from jose import jwt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from ai import (TOPICS, ask as ai_ask, bubble_score, build_user_vector, classify,
                    clickbait_score, cluster as ai_cluster, embed, make_reason as ai_make_reason,
                    merge_cluster_summaries, parse_prefs, rank as ai_rank,
                    summarize as ai_summarize, summarize_what_changed, track_timeline,
                    update_user_vector)
    AI_AVAILABLE = True
except ImportError as exc:
    from ai_stub import TOPICS, classify, summarize, clickbait_score, make_reason, rank
    AI_AVAILABLE = False
    print(f"AI package unavailable; using temporary backend stubs: {exc}")

DB_URL = os.getenv("DATABASE_URL", "sqlite:///./brief.db")
engine = create_engine(DB_URL, connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {})
Session = sessionmaker(engine, expire_on_commit=False)
pwd = CryptContext(schemes=["bcrypt"], deprecated="auto")
SECRET = os.getenv("JWT_SECRET", "local-prototype-change-this-secret")
ALGORITHM = "HS256"


class Base(DeclarativeBase): pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))


class Preference(Base):
    __tablename__ = "preferences"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    topics: Mapped[list] = mapped_column(JSON, default=list)
    languages: Mapped[list] = mapped_column(JSON, default=lambda: ["en"])
    sources: Mapped[list] = mapped_column(JSON, default=list)
    muted_topics: Mapped[list] = mapped_column(JSON, default=list)
    daily_limit_min: Mapped[int] = mapped_column(Integer, default=20)


class Article(Base):
    __tablename__ = "articles"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(Text, unique=True, index=True)
    source: Mapped[str] = mapped_column(String(300), index=True)
    published_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    topic: Mapped[str] = mapped_column(String(100), index=True)
    language: Mapped[str] = mapped_column(String(20), default="en")
    summary_short: Mapped[str] = mapped_column(Text, default="")
    summary_long: Mapped[str] = mapped_column(Text, default="")
    cluster_id: Mapped[str] = mapped_column(String(100), index=True)
    clickbait_score: Mapped[float] = mapped_column(Float, default=0)
    reading_time_min: Mapped[int] = mapped_column(Integer, default=1)
    why_reason: Mapped[str] = mapped_column(Text, default="")
    body: Mapped[str] = mapped_column(Text, default="")
    image_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class Event(Base):
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id"), index=True)
    type: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))


class Saved(Base):
    __tablename__ = "saved"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id"), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))


class Track(Base):
    __tablename__ = "tracks"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    keyword: Mapped[str] = mapped_column(String(200))
    last_seen: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))


class ArticleCluster(Base):
    __tablename__ = "clusters"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    summary: Mapped[str] = mapped_column(Text, default="")


class ArticleEmbedding(Base):
    __tablename__ = "article_embeddings"
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id", ondelete="CASCADE"), primary_key=True)
    vector: Mapped[list] = mapped_column(JSON)


class UserVector(Base):
    __tablename__ = "user_vectors"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    vector: Mapped[list] = mapped_column(JSON)


Base.metadata.create_all(engine)
app = FastAPI(title="Brief News API", version="0.1.0", description="Prototype API; interactive schema at /docs")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)


class PreferencesIn(BaseModel):
    topics: list[Any] = []
    languages: list[str] = ["en"]
    sources: list[str] = []
    muted_topics: list[str] = []
    daily_limit_min: int = Field(default=20, ge=1, le=1440)


class EventIn(BaseModel):
    user_id: int
    article_id: int
    type: str


class TrackIn(BaseModel):
    user_id: Optional[int] = None
    keyword: str = Field(min_length=1, max_length=200)


class AskIn(BaseModel):
    cluster_id: str
    question: str


def article_json(a: Article, topic_prefs: list[str] | None = None) -> dict:
    return {"id": a.id, "title": a.title, "url": a.url, "source": a.source,
            "sources": [{"name": a.source, "url": a.url, "title": a.title}], "source_count": 1,
            "published_at": a.published_at.isoformat(), "topic": a.topic, "language": a.language,
            "summary_short": a.summary_short, "summary_long": a.summary_long,
            "cluster_id": a.cluster_id, "clickbait_score": a.clickbait_score,
            "reading_time_min": a.reading_time_min,
            "why_reason": a.why_reason,
            "image_url": a.image_url}


def get_or_create_prefs(db, user_id):
    p = db.get(Preference, user_id)
    if not p:
        p = Preference(user_id=user_id); db.add(p); db.flush()
    return p


def topic_names(topics):
    """Accept both plain topic strings and the frontend's weighted topic objects."""
    return [str(t.get("name", "")).lower() if isinstance(t, dict) else str(t).lower() for t in (topics or [])]


def _embedding_for(db, article: Article) -> list[float]:
    row = db.get(ArticleEmbedding, article.id)
    if row and row.vector:
        return row.vector
    if not AI_AVAILABLE:
        return []
    vector = embed([f"{article.title}. {article.body or article.summary_long or article.summary_short}"], language=article.language)[0]
    db.add(ArticleEmbedding(article_id=article.id, vector=vector))
    return vector


@app.get("/health")
def health(): return {"status": "ok"}


@app.post("/auth/signup")
def signup(data: Credentials):
    with Session() as db:
        if db.scalar(select(User).where(User.email == data.email.lower())):
            raise HTTPException(409, "An account with this email already exists")
        user = User(email=data.email.lower(), password_hash=pwd.hash(data.password)); db.add(user); db.flush()
        db.add(Preference(user_id=user.id)); db.commit()
        token = jwt.encode({"sub": str(user.id)}, SECRET, algorithm=ALGORITHM)
        return {"user_id": user.id, "access_token": token, "token_type": "bearer"}


@app.post("/auth/login")
def login(data: Credentials):
    with Session() as db:
        user = db.scalar(select(User).where(User.email == data.email.lower()))
        if not user or not pwd.verify(data.password, user.password_hash): raise HTTPException(401, "Invalid email or password")
        return {"user_id": user.id, "access_token": jwt.encode({"sub": str(user.id)}, SECRET, algorithm=ALGORITHM), "token_type": "bearer"}


@app.get("/topics")
def topics(): return TOPICS


@app.get("/users/{user_id}/preferences")
def read_preferences(user_id: int):
    with Session() as db:
        if not db.get(User, user_id): raise HTTPException(404, "User not found")
        p = get_or_create_prefs(db, user_id); db.commit()
        return {"user_id": user_id, "topics": p.topics, "languages": p.languages, "sources": p.sources,
                "muted_topics": p.muted_topics, "daily_limit_min": p.daily_limit_min}


@app.post("/users/{user_id}/preferences")
def save_preferences(user_id: int, data: PreferencesIn):
    with Session() as db:
        if not db.get(User, user_id): raise HTTPException(404, "User not found")
        p = get_or_create_prefs(db, user_id)
        for k, v in data.model_dump().items(): setattr(p, k, v)
        if AI_AVAILABLE:
            selected_topics = [t for t in topic_names(p.topics) if t in TOPICS]
            language = (p.languages or ["en"])[0]
            row = db.get(UserVector, user_id)
            vector = build_user_vector(selected_topics, language=language)
            if row: row.vector = vector
            else: db.add(UserVector(user_id=user_id, vector=vector))
        db.commit(); return {"ok": True, "user_id": user_id, **data.model_dump()}


@app.post("/preferences/parse")
def parse_preferences(payload: dict):
    text = str(payload.get("text", "")).lower()
    if AI_AVAILABLE:
        return parse_prefs(text)
    boost = [t for t in TOPICS if t.lower() in text and re.search(r"more|like|interested|follow", text)]
    reduce = [t for t in TOPICS if t.lower() in text and re.search(r"less|fewer|reduce", text)]
    mute = [t for t in TOPICS if t.lower() in text and re.search(r"mute|hide|avoid", text)]
    return {"boost": boost, "reduce": reduce, "mute": mute, "note": "Prototype keyword parser; AI integration pending."}


@app.get("/feed")
def feed(user_id: int, topic: Optional[str] = None, source: Optional[str] = None,
         language: Optional[str] = None, max_minutes: Optional[int] = None,
         date: Optional[str] = None, limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    with Session() as db:
        if not db.get(User, user_id): raise HTTPException(404, "User not found")
        p = get_or_create_prefs(db, user_id)
        q = select(Article)
        if topic: q = q.where(Article.topic.ilike(f"%{topic}%"))
        if source: q = q.where(Article.source.ilike(f"%{source}%"))
        if language: q = q.where(Article.language == language)
        elif p.languages: q = q.where(Article.language.in_(p.languages))
        if max_minutes is not None: q = q.where(Article.reading_time_min <= max_minutes)
        if date:
            try: day = datetime.fromisoformat(date).date()
            except ValueError: raise HTTPException(400, "date must be YYYY-MM-DD")
            q = q.where(Article.published_at >= datetime.combine(day, datetime.min.time()), Article.published_at < datetime.combine(day + timedelta(days=1), datetime.min.time()))
        rows = list(db.scalars(q.order_by(desc(Article.published_at)).limit(500)))
        preferred = topic_names(p.topics)
        if AI_AVAILABLE:
            vector_row = db.get(UserVector, user_id)
            if vector_row:
                user_vector = vector_row.vector
            else:
                user_vector = build_user_vector([t for t in preferred if t in TOPICS], language=(p.languages or ["en"])[0])
                db.add(UserVector(user_id=user_id, vector=user_vector))
            recent_events = list(db.scalars(select(Event).where(Event.user_id == user_id, Event.type.in_(["click", "like", "save"]))
                                            .order_by(desc(Event.created_at)).limit(30)))
            recent_topics = [db.get(Article, e.article_id).topic for e in recent_events if db.get(Article, e.article_id)]
            rank_prefs = {"topics": preferred, "muted_topics": p.muted_topics or [],
                          "sources": p.sources or [], "recent_topics": recent_topics}
            candidates = []
            for a in rows:
                data = article_json(a)
                data["body"] = a.body
                data["embedding"] = _embedding_for(db, a)
                candidates.append(data)
            ranked = ai_rank(user_vector, candidates, rank_prefs)
            by_id = {a.id: a for a in rows}
            ordered_rows = [by_id[int(item["id"])] for item in ranked if int(item["id"]) in by_id]
            reasons = {int(item["id"]): item.get("why_reason", "") for item in ranked}
        else:
            ordered_rows = [a for a in rows if rank(a, preferred, p.muted_topics or []) >= 0]
            ordered_rows.sort(key=lambda a: (rank(a, preferred, p.muted_topics or []), a.published_at), reverse=True)
            reasons = {}
        # Render one feed card per story cluster while preserving its source list.
        groups = {}
        for article in ordered_rows: groups.setdefault(article.cluster_id, []).append(article)
        cards = []
        for cluster_rows in groups.values():
            card = article_json(cluster_rows[0], preferred)
            if cluster_rows[0].id in reasons: card["why_reason"] = reasons[cluster_rows[0].id]
            card["source_count"] = len(cluster_rows)
            card["sources"] = [{"name": a.source, "url": a.url, "title": a.title} for a in cluster_rows]
            cards.append(card)
        return {"articles": cards[offset:offset+limit], "total": len(cards)}


def clean_html(value: str) -> str:
    value = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", value or "")
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", value))).strip()


FEEDS = [
    ("BBC News", "https://feeds.bbci.co.uk/news/rss.xml", "en"),
    ("BBC Technology", "https://feeds.bbci.co.uk/news/technology/rss.xml", "en"),
    ("BBC Science", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml", "en"),
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml", "en"),
    ("The Guardian World", "https://www.theguardian.com/world/rss", "en"),
    ("The Guardian Science", "https://www.theguardian.com/science/rss", "en"),
    ("NPR", "https://feeds.npr.org/1001/rss.xml", "en"),
    ("NPR Science", "https://feeds.npr.org/1007/rss.xml", "en"),
    ("NASA", "https://www.nasa.gov/news-release/feed/", "en"),
    ("ESPN", "https://www.espn.com/espn/rss/news", "en"),
    ("Economic Times", "https://economictimes.indiatimes.com/rssfeedstophomepage.cms", "en"),
    ("The Hindu", "https://www.thehindu.com/news/national/feeder/default.rss", "en"),
    ("Indian Express", "https://indianexpress.com/section/india/feed/", "en"),
    ("Down To Earth", "https://www.downtoearth.org.in/rss", "en"),
    ("Gizmodo", "https://gizmodo.com/rss", "en"),
    ("The News Minute", "https://www.thenewsminute.com/rss.xml", "en"),
    ("Vijaya Karnataka", "https://vijaykarnataka.com/rssfeedsdefault.cms", "kn"),
    ("Prajavani", "https://www.prajavani.net/rss", "kn"),
    ("Dainik Jagran", "https://www.jagran.com/rss/news.xml", "hi"),
    ("Amar Ujala", "https://www.amarujala.com/rss/breaking-news.xml", "hi"),
]


def parse_date(entry):
    for key in ("published", "updated", "created"):
        val = entry.get(key)
        if val:
            try:
                dt = parsedate_to_datetime(val) if not re.match(r"\d{4}-", val) else datetime.fromisoformat(val.replace("Z", "+00:00"))
                return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
            except (ValueError, TypeError): pass
    return datetime.now(timezone.utc)


def refresh_feeds():
    added = 0; errors = []
    with Session() as db:
        for source, feed_url, language in FEEDS:
            try:
                parsed = feedparser.parse(feed_url)
                if parsed.bozo and not parsed.entries:
                    errors.append({"source": source, "error": str(parsed.bozo_exception)}); continue
                for entry in parsed.entries[:50]:
                    url = entry.get("link")
                    title = clean_html(entry.get("title", ""))
                    if not url or not title or db.scalar(select(Article.id).where(Article.url == url)): continue
                    body = clean_html(entry.get("summary", "") or entry.get("description", ""))
                    if AI_AVAILABLE:
                        topic = classify(title + " " + body, language=language)
                        summary = ai_summarize(body or title, article_id=url)
                        short, long = summary["short"], summary["long"]
                        vector = embed([f"{title}. {body}"], language=language)[0]
                    else:
                        topic = classify(title + " " + body)
                        short, long = summarize(body or title)
                        vector = None
                    cluster = "pending-" + re.sub(r"\W+", "-", url).strip("-")[-70:]
                    a = Article(title=title, url=url, source=source, published_at=parse_date(entry), topic=topic,
                                language=language, summary_short=short, summary_long=long, cluster_id=cluster,
                                clickbait_score=clickbait_score(title, body), reading_time_min=max(1, round(len((body or title).split()) / 220)),
                                why_reason=f"Because you follow {topic}.", body=body,
                                image_url=entry.get("media_thumbnail", [{}])[0].get("url") if entry.get("media_thumbnail") else None)
                    db.add(a); db.flush()
                    if vector:
                        db.add(ArticleEmbedding(article_id=a.id, vector=vector))
                    if not db.get(ArticleCluster, cluster): db.add(ArticleCluster(id=cluster, title=title, summary=short))
                    added += 1
            except Exception as e:
                errors.append({"source": source, "error": str(e)[:250]})
        if AI_AVAILABLE:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=48)
            recent = list(db.scalars(select(Article).where(Article.published_at >= cutoff).order_by(Article.published_at)))
            payloads = []
            for a in recent:
                data = article_json(a); data["body"] = a.body; data["embedding"] = _embedding_for(db, a)
                payloads.append(data)
            if payloads:
                cluster_ids = ai_cluster(payloads)
                grouped = {}
                for article, cluster_id in zip(recent, cluster_ids):
                    article.cluster_id = cluster_id
                    grouped.setdefault(cluster_id, []).append(article)
                for cluster_id, members in grouped.items():
                    member_data = []
                    for article in members:
                        item = article_json(article); item["body"] = article.body
                        member_data.append(item)
                    merged = merge_cluster_summaries(member_data)
                    for article in members:
                        article.summary_short = merged["short"]
                        article.summary_long = merged["long"]
                    cluster_row = db.get(ArticleCluster, cluster_id)
                    if cluster_row:
                        cluster_row.title = members[0].title; cluster_row.summary = merged["short"]
                    else:
                        db.add(ArticleCluster(id=cluster_id, title=members[0].title, summary=merged["short"]))
        db.commit()
    return {"added": added, "errors": errors}


@app.post("/admin/refresh")
def admin_refresh(background_tasks: BackgroundTasks, wait: bool = False):
    if wait: return refresh_feeds()
    background_tasks.add_task(refresh_feeds)
    return {"status": "refresh_started", "feeds": len(FEEDS)}


@app.get("/story/{cluster_id}")
def story(cluster_id: str):
    with Session() as db:
        rows = list(db.scalars(select(Article).where(Article.cluster_id == cluster_id).order_by(desc(Article.published_at))))
        if not rows: raise HTTPException(404, "Story not found")
        return {"cluster_id": cluster_id, "title": rows[0].title,
                "summary_short": rows[0].summary_short, "summary_long": rows[0].summary_long,
                "summary": rows[0].summary_long, "source_count": len(rows),
                "sources": [{"name": a.source, "url": a.url, "title": a.title} for a in rows],
                "articles": [article_json(a) for a in rows]}


@app.post("/events")
def add_event(data: EventIn):
    if data.type not in {"click", "like", "skip", "save"}: raise HTTPException(400, "type must be click, like, skip, or save")
    with Session() as db:
        if not db.get(User, data.user_id) or not db.get(Article, data.article_id): raise HTTPException(404, "User or article not found")
        db.add(Event(user_id=data.user_id, article_id=data.article_id, type=data.type))
        if data.type == "save" and not db.get(Saved, (data.user_id, data.article_id)):
            db.add(Saved(user_id=data.user_id, article_id=data.article_id))
        if AI_AVAILABLE:
            prefs = get_or_create_prefs(db, data.user_id)
            vector_row = db.get(UserVector, data.user_id)
            if not vector_row:
                initial = build_user_vector([t for t in topic_names(prefs.topics) if t in TOPICS],
                                            language=(prefs.languages or ["en"])[0])
                vector_row = UserVector(user_id=data.user_id, vector=initial)
                db.add(vector_row); db.flush()
            vector_row.vector = update_user_vector(vector_row.vector, _embedding_for(db, article), data.type)
        db.commit()
        return {"ok": True, "message": "Event recorded and personalized ranking updated." if AI_AVAILABLE else "Event recorded."}


@app.get("/tracks")
def list_tracks(user_id: Optional[int] = None):
    with Session() as db:
        q = select(Track)
        if user_id is not None: q = q.where(Track.user_id == user_id)
        return [{"id": t.id, "keyword": t.keyword, "last_seen": t.last_seen.isoformat()} for t in db.scalars(q)]


@app.post("/tracks")
def create_track(data: TrackIn):
    with Session() as db:
        uid = data.user_id
        if uid is None:
            first_user = db.scalar(select(User).order_by(User.id))
            if not first_user: raise HTTPException(400, "Sign up before creating a tracked topic")
            uid = first_user.id
        if not db.get(User, uid): raise HTTPException(404, "User not found")
        t = Track(user_id=uid, keyword=data.keyword.strip()); db.add(t); db.commit(); db.refresh(t)
        return {"id": t.id, "keyword": t.keyword, "last_seen": t.last_seen.isoformat()}


@app.get("/tracks/{track_id}/timeline")
def timeline(track_id: int):
    with Session() as db:
        t = db.get(Track, track_id)
        if not t: raise HTTPException(404, "Track not found")
        needle = f"%{t.keyword}%"
        articles = list(db.scalars(select(Article).where((Article.title.ilike(needle)) | (Article.body.ilike(needle))).order_by(desc(Article.published_at)).limit(100)))
        days = {}
        for a in articles: days.setdefault(a.published_at.date().isoformat(), []).append(article_json(a))
        changed = [article_json(a) for a in articles if a.published_at.replace(tzinfo=timezone.utc) > t.last_seen.replace(tzinfo=timezone.utc)]
        if AI_AVAILABLE:
            payloads = [article_json(a) | {"body": a.body} for a in articles]
            last_seen = t.last_seen.isoformat()
            ai_entries = track_timeline(payloads, last_seen=last_seen)
            change_summary = summarize_what_changed(payloads, last_seen=last_seen)
            entries = [{"date": e["date"], "headline": e["summary"], "summary": e["summary"],
                        "cluster_id": None, "article_count": e.get("article_count", 0)} for e in ai_entries]
        else:
            entries = [{"date": d, "headline": items[0]["title"], "summary": items[0]["summary_short"],
                        "cluster_id": items[0]["cluster_id"], "articles": items} for d, items in days.items()]
            change_summary = f"{len(changed)} new article(s) since your last visit."
        t.last_seen = datetime.now(timezone.utc); db.commit()
        return {"track_id": t.id, "keyword": t.keyword, "what_changed": changed[:10],
                "changes_since_last_visit": change_summary,
                "timeline": entries, "entries": entries}


@app.get("/digest")
def digest(user_id: int, minutes: int = Query(5, ge=1, le=180)):
    result = feed(user_id=user_id, limit=100)
    selected, clusters, total = [], set(), 0
    for a in result["articles"]:
        if a["cluster_id"] in clusters: continue
        if total + a["reading_time_min"] > minutes: continue
        selected.append(a); clusters.add(a["cluster_id"]); total += a["reading_time_min"]
    return {"minutes": minutes, "used_minutes": total, "total_minutes": total, "articles": selected}


@app.post("/ask")
def ask(data: AskIn):
    with Session() as db:
        rows = list(db.scalars(select(Article).where(Article.cluster_id == data.cluster_id)))
        if not rows: raise HTTPException(404, "Story not found")
        answer = ai_ask(data.question, [article_json(a) | {"body": a.body} for a in rows]) if AI_AVAILABLE else "AI Q&A is unavailable; please review the linked source articles."
        return {"answer": answer,
                "sources": [{"name": a.source, "title": a.title, "url": a.url} for a in rows]}


@app.get("/stats/{user_id}")
def stats(user_id: int):
    with Session() as db:
        if not db.get(User, user_id): raise HTTPException(404, "User not found")
        since = datetime.now(timezone.utc) - timedelta(days=7)
        reads = db.execute(select(Article.topic, func.count(Event.id)).join(Event, Event.article_id == Article.id)
                           .where(Event.user_id == user_id, Event.type == "click", Event.created_at >= since)
                           .group_by(Article.topic)).all()
        total = sum(n for _, n in reads)
        if AI_AVAILABLE:
            recent = list(db.execute(select(Article.topic).join(Event, Event.article_id == Article.id)
                                     .where(Event.user_id == user_id, Event.type.in_(["click", "like", "save"]))
                                     .order_by(desc(Event.created_at)).limit(30)))
            bubble = bubble_score([row[0] for row in recent])
            entropy = bubble["score"]
            bubble_label_value = bubble["label"]
        else:
            proportions = [n / total for _, n in reads] if total else []
            import math
            entropy = (-sum(x * math.log(x) for x in proportions) / math.log(len(proportions))) if len(proportions) > 1 else 0.0
            bubble_label_value = "Narrow" if entropy < .4 else "Balanced" if entropy < .75 else "Broad"
        today = datetime.now(timezone.utc).date()
        today_events = list(db.scalars(select(Event).where(Event.user_id == user_id, Event.type == "click", Event.created_at >= datetime.combine(today, datetime.min.time(), tzinfo=timezone.utc))))
        mins = sum((db.get(Article, e.article_id).reading_time_min if db.get(Article, e.article_id) else 0) for e in today_events)
        p = get_or_create_prefs(db, user_id)
        topic_counts = {topic: count for topic, count in reads}
        return {"topics_read_7d": topic_counts, "topic_counts": topic_counts,
                "articles_read_this_week": total, "filter_bubble_score": round(entropy, 3), "bubble_score": round(entropy, 3),
                "filter_bubble_label": bubble_label_value,
                "bubble_label": "Narrow" if entropy < .4 else "Balanced" if entropy < .72 else "Broad",
                "articles_read_today": len(today_events), "reading_minutes_today": mins,
                "daily_limit_min": p.daily_limit_min, "daily_limit_reached": mins >= p.daily_limit_min}


@app.on_event("startup")
def start_scheduler():
    if os.getenv("ENABLE_SCHEDULER", "0") != "1": return
    from apscheduler.schedulers.background import BackgroundScheduler
    scheduler = BackgroundScheduler(daemon=True)
    scheduler.add_job(refresh_feeds, "interval", minutes=30, id="rss-refresh", max_instances=1)
    scheduler.start()
