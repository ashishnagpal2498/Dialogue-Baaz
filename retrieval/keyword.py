"""The simplest search system: rank dialogues by how many words they share with the question."""

# Very common words that say nothing about a situation. The baseline ignores them.
STOPWORDS = ["a", "an", "and", "the", "to", "of", "in", "on", "at", "for", "with", "is", "it", "its",
             "i", "me", "my", "you", "your", "we", "our", "they", "their", "he", "she", "that", "this",
             "be", "are", "was", "were", "when", "so", "but", "or", "as", "by", "from", "have", "has"]
PUNCTUATION = [".", ",", "!", "?", ";", ":", "'", '"', "(", ")", "-"]


def words_of(text: str) -> set[str]:
    """The set of meaningful lowercase words in a text."""
    for mark in PUNCTUATION:
        text = text.replace(mark, " ")
    words = set(text.lower().split())      # a set: each word counts once, however often it appears
    return words - set(STOPWORDS)          # remove the stopwords


class KeywordSearch:
    """The simplest baseline: rank dialogues by how many words they share with the question.

    It knows nothing about meaning. Any smarter system has to beat this to be worth its cost.
    A search system is just a function: search(query, top_k) -> list of dialogue ids, best first.
    """

    def __init__(self, ids: list[str], texts: list[str]):
        self.ids = ids
        self.word_sets = [words_of(text) for text in texts]

    def __call__(self, query: str, top_k: int) -> list[str]:
        query_words = words_of(query)
        scores = []
        for position, words in enumerate(self.word_sets):
            shared = len(query_words & words)          # & = the words in BOTH sets
            scores.append((-shared, position))         # minus, so the smallest tuple is the best match
        scores.sort()                                  # best first; ties keep corpus order, so results repeat
        return [self.ids[position] for _, position in scores[:top_k]]