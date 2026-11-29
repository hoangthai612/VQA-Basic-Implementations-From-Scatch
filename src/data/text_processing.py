"""Text tokenization, vocabulary construction, and TF-IDF encoding for VQA."""

from collections import Counter
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer


# ---------------------------------------------------------------------------
# MLP Baseline: TF-IDF encoding
# ---------------------------------------------------------------------------


def build_tfidf_vectorizer(
    train_data: Sequence[Dict[str, str]],
    max_features: int = 1000,
) -> Optional[TfidfVectorizer]:
    
    """Create a TfidfVectorizer and fit it on all training questions.

    Args:
        train_data: List of training samples containing ``'question'`` strings.
        max_features: Maximum vocabulary size for TF-IDF features.

    Returns:
        Fitted ``TfidfVectorizer`` instance.
    """
    tfidf_vectorizer = TfidfVectorizer(max_features=max_features)
    tfidf_vectorizer.fit([sample["question"] for sample in train_data])
    return tfidf_vectorizer


# ---------------------------------------------------------------------------
# CNN+LSTM Baseline: spaCy tokenization + torchtext vocabulary
# ---------------------------------------------------------------------------


def load_spacy_tokenizer(model_name: str = "en_core_web_sm"):
    """Load the English spaCy model used to tokenize questions."""
    import spacy

    return spacy.load(model_name)


def get_tokens(
    data_iter: Iterable[Dict[str, str]],
    eng,
) -> Iterator[List[str]]:
    """Yield lists of token strings for each question in ``data_iter``."""
    for sample in data_iter:
        question = sample["question"]
        yield [token.text for token in eng.tokenizer(question)]


def build_vocab(
    train_data: Iterable[Dict[str, str]],
    eng,
    min_freq: int = 2,
    specials: Optional[List[str]] = None,
):
    """Build a torchtext ``Vocab`` from training questions.

    Keeps tokens that appear at least ``min_freq`` times; special tokens come
    first, and any out-of-vocabulary token maps to ``'<unk>'``.
    """
    from torchtext.vocab import Vocab

    if specials is None:
        specials = ["<pad>", "<sos>", "<eos>", "<unk>"]

    counter = Counter()
    for tokens in get_tokens(train_data, eng):
        counter.update(tokens)

    vocab = Vocab(
        counter,
        min_freq=min_freq,
        specials=specials,
    )
    return vocab


def tokenize(
    question: str,
    vocab,
    eng,
    max_seq_len: int = 20,
) -> Optional[List[int]]:
    
    """Convert a question string into a fixed-length list of token indices.

    Args:
        question: Raw question text.
        vocab: torchtext ``Vocab`` object built on training questions.
        eng: Loaded spaCy language model (use ``eng.tokenizer(question)``).
        max_seq_len: Target sequence length (pad with ``'<pad>'`` or truncate).

    Returns:
        List of ``max_seq_len`` integer token indices.
    """
    tokens = [token.text for token in eng.tokenizer(question)]
    sequence = [vocab[token] for token in tokens]
    
    if len(sequence) < max_seq_len:
        sequence += [vocab['<pad>']]*(max_seq_len - len(sequence))
        
    else:
        sequence = sequence[:max_seq_len]
    
    return sequence