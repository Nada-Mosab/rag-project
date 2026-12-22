import math
import re

from rag_app.schemas import RetrievedChunk

KEYWORD_WEIGHT = 0.3


def split_words(text: str) -> set[str]:
    """Split text into simple words without "ال" or the final "ة", so "الحزينة" becomes "حزين"."""
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text.lower())
    text = re.sub("[أإآ]", "ا", text).replace("ى", "ي")
    words = set()
    for word in re.findall(r"\w+", text):
        if len(word) > 3:
            word = re.sub("^(وال|بال|فال|لل|ال)", "", word)
        word = word.removesuffix("ة")
        if len(word) >= 3:
            words.add(word)
    return words


def find_cards(word: str, cards: list[set[str]]) -> list[int]:
    """Return the numbers of the cards that contain a word starting with this one."""
    return [i for i, card in enumerate(cards) if any(w.startswith(word) for w in card)]


def keyword_scores(question: str, texts: list[str]) -> list[float]:
    """Score each card from 0 to 1 by the question's words it contains. Rare words count more."""
    cards = [split_words(text) for text in texts]
    scores = [0.0] * len(cards)
    for word in split_words(question):
        matches = find_cards(word, cards)
        if not matches and len(word) >= 4 and word[0] in "لبو":
            matches = find_cards(word[1:], cards)  # "لجبران" -> "جبران"
        for i in matches:
            scores[i] += math.log(1 + len(cards) / len(matches))
    best = max(scores, default=0)
    return [score / best for score in scores] if best else scores


def is_named(text: str, question_words: set[str]) -> bool:
    """Check whether the question names this card's book, also when written as "ودرويشة ورق"."""
    title = split_words(text.splitlines()[0].split(":", 1)[-1])
    without_prefix = {word[1:] for word in question_words if word[0] in "لبو"}
    return bool(title) and title <= question_words | without_prefix


def sort_with_keywords(question: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Add the matching words to each score and sort. Books named in the question come first."""
    texts = [r.chunk.text for r in results]
    question_words = split_words(question)
    for result, keywords in zip(results, keyword_scores(question, texts)):
        named = is_named(result.chunk.text, question_words)
        result.keyword_score = 1.0 if named else KEYWORD_WEIGHT * keywords
        result.score += result.keyword_score
    return sorted(results, key=lambda r: r.score, reverse=True)
