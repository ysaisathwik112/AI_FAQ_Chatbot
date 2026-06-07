"""
Similarity Matching Engine
Provides TF-IDF, Count Vectorizer, and (optional) Sentence Transformer methods.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.preprocessing import preprocess_text, preprocess_batch

logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """Holds the result of a single FAQ match."""
    question: str
    answer: str
    category: str
    similarity_score: float
    confidence_pct: float
    method: str
    matched_index: int


@dataclass
class EngineStats:
    """Runtime statistics for the matching engine."""
    total_faqs: int = 0
    total_queries: int = 0
    query_log: List[dict] = field(default_factory=list)
    scores_log: List[float] = field(default_factory=list)


# ─── Shared stats singleton ───────────────────────────────────────────────────
_stats = EngineStats()


def get_stats() -> EngineStats:
    return _stats


def reset_stats():
    global _stats
    _stats = EngineStats()


# ─── TF-IDF Engine ────────────────────────────────────────────────────────────

class TFIDFEngine:
    """FAQ matching via TF-IDF + cosine similarity."""

    def __init__(self, ngram_range=(1, 2), max_features=5000):
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            analyzer="word",
            sublinear_tf=True,
        )
        self.question_vectors = None
        self.processed_questions: List[str] = []
        self.is_fitted = False

    def fit(self, questions: List[str]):
        """Preprocess and vectorize FAQ questions."""
        self.processed_questions = preprocess_batch(questions)
        self.question_vectors = self.vectorizer.fit_transform(self.processed_questions)
        self.is_fitted = True
        logger.info(f"TF-IDF engine fitted on {len(questions)} FAQs.")

    def predict(self, query: str) -> Tuple[int, float]:
        """Return (best_index, similarity_score) for a user query."""
        if not self.is_fitted:
            raise RuntimeError("Engine not fitted. Call fit() first.")
        processed = preprocess_text(query)
        vec = self.vectorizer.transform([processed])
        scores = cosine_similarity(vec, self.question_vectors).flatten()
        best_idx = int(np.argmax(scores))
        return best_idx, float(scores[best_idx])


# ─── Count Vectorizer / N-gram Engine ────────────────────────────────────────

class CountVectorizerEngine:
    """FAQ matching via Count Vectorizer with n-grams."""

    def __init__(self, ngram_range=(1, 3), max_features=5000):
        self.vectorizer = CountVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            analyzer="word",
        )
        self.question_vectors = None
        self.processed_questions: List[str] = []
        self.is_fitted = False

    def fit(self, questions: List[str]):
        self.processed_questions = preprocess_batch(questions)
        self.question_vectors = self.vectorizer.fit_transform(self.processed_questions)
        self.is_fitted = True
        logger.info(f"CountVectorizer engine fitted on {len(questions)} FAQs.")

    def predict(self, query: str) -> Tuple[int, float]:
        if not self.is_fitted:
            raise RuntimeError("Engine not fitted. Call fit() first.")
        processed = preprocess_text(query)
        vec = self.vectorizer.transform([processed])
        scores = cosine_similarity(vec, self.question_vectors).flatten()
        best_idx = int(np.argmax(scores))
        return best_idx, float(scores[best_idx])


# ─── Sentence Transformer Engine (optional) ───────────────────────────────────

class SentenceTransformerEngine:
    """Semantic FAQ matching via sentence-transformers (if installed)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.embeddings = None
        self.is_fitted = False
        self._available = self._check_available()

    @staticmethod
    def _check_available() -> bool:
        try:
            import sentence_transformers  # noqa: F401
            return True
        except ImportError:
            return False

    @property
    def available(self) -> bool:
        return self._available

    def fit(self, questions: List[str]):
        if not self._available:
            raise ImportError("sentence-transformers is not installed.")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_name)
        self.embeddings = self.model.encode(questions, convert_to_numpy=True)
        self.is_fitted = True
        logger.info(f"SentenceTransformer engine fitted on {len(questions)} FAQs.")

    def predict(self, query: str) -> Tuple[int, float]:
        if not self.is_fitted:
            raise RuntimeError("Engine not fitted. Call fit() first.")
        query_emb = self.model.encode([query], convert_to_numpy=True)
        scores = cosine_similarity(query_emb, self.embeddings).flatten()
        best_idx = int(np.argmax(scores))
        return best_idx, float(scores[best_idx])


# ─── Unified Matcher ──────────────────────────────────────────────────────────

METHOD_TFIDF = "TF-IDF (Basic)"
METHOD_COUNT = "Count Vectorizer N-gram (Intermediate)"
METHOD_SEMANTIC = "Semantic Search (Advanced)"

AVAILABLE_METHODS = [METHOD_TFIDF, METHOD_COUNT, METHOD_SEMANTIC]


class FAQMatcher:
    """
    Unified FAQ matching interface.
    Loads a DataFrame and routes queries through the chosen engine.
    """

    CONFIDENCE_THRESHOLD = 0.35

    def __init__(self, df: pd.DataFrame, method: str = METHOD_TFIDF):
        self.df = self._validate_df(df)
        self.method = method
        self.questions: List[str] = self.df["question"].tolist()
        self.answers: List[str] = self.df["answer"].tolist()
        self.categories: List[str] = (
            self.df["category"].tolist()
            if "category" in self.df.columns
            else ["General"] * len(self.df)
        )

        self._tfidf = TFIDFEngine()
        self._count = CountVectorizerEngine()
        self._semantic = SentenceTransformerEngine()

        self._tfidf.fit(self.questions)
        self._count.fit(self.questions)

        _stats.total_faqs = len(self.questions)

    # ── internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _validate_df(df: pd.DataFrame) -> pd.DataFrame:
        required = {"question", "answer"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Dataset missing required columns: {missing}")
        df = df.dropna(subset=["question", "answer"])
        df = df.drop_duplicates(subset=["question"])
        df = df.reset_index(drop=True)
        return df

    def _engine_for(self, method: str):
        if method == METHOD_TFIDF:
            return self._tfidf
        if method == METHOD_COUNT:
            return self._count
        if method == METHOD_SEMANTIC:
            if not self._semantic.available:
                logger.warning("sentence-transformers not available; falling back to TF-IDF.")
                return self._tfidf
            if not self._semantic.is_fitted:
                self._semantic.fit(self.questions)
            return self._semantic
        return self._tfidf

    # ── public API ────────────────────────────────────────────────────────────

    def match(self, query: str, method: Optional[str] = None) -> MatchResult:
        """
        Find the best FAQ match for *query*.

        Args:
            query: Raw user question string.
            method: Override the default engine method.

        Returns:
            MatchResult with answer, score and metadata.
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        used_method = method or self.method
        engine = self._engine_for(used_method)
        best_idx, score = engine.predict(query)
        confidence_pct = round(score * 100, 1)

        result = MatchResult(
            question=self.questions[best_idx],
            answer=self.answers[best_idx],
            category=self.categories[best_idx],
            similarity_score=score,
            confidence_pct=confidence_pct,
            method=used_method,
            matched_index=best_idx,
        )

        # Log query
        _stats.total_queries += 1
        _stats.scores_log.append(score)
        _stats.query_log.append(
            {
                "query": query,
                "matched_question": result.question,
                "score": confidence_pct,
                "method": used_method,
                "category": result.category,
            }
        )

        return result

    def is_confident(self, result: MatchResult) -> bool:
        return result.similarity_score >= self.CONFIDENCE_THRESHOLD

    def get_top_k(self, query: str, k: int = 3, method: Optional[str] = None) -> List[MatchResult]:
        """Return the top-k FAQ matches for a query."""
        used_method = method or self.method
        engine = self._engine_for(used_method)

        if not query.strip():
            return []

        processed = preprocess_text(query)

        if isinstance(engine, (TFIDFEngine, CountVectorizerEngine)):
            vec = engine.vectorizer.transform([processed])
            scores = cosine_similarity(vec, engine.question_vectors).flatten()
        else:
            # Sentence transformer
            qe = engine.model.encode([query], convert_to_numpy=True)
            scores = cosine_similarity(qe, engine.embeddings).flatten()

        top_indices = np.argsort(scores)[::-1][:k]
        return [
            MatchResult(
                question=self.questions[i],
                answer=self.answers[i],
                category=self.categories[i],
                similarity_score=float(scores[i]),
                confidence_pct=round(float(scores[i]) * 100, 1),
                method=used_method,
                matched_index=int(i),
            )
            for i in top_indices
        ]

    @property
    def semantic_available(self) -> bool:
        return self._semantic.available
