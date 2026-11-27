class DemoError(Exception):
    """Expected user-facing failure."""


class ValidationError(DemoError):
    """Input or generated content violated the demo contract."""


class LLMError(DemoError):
    """The configured LLM could not return a valid response."""


class EmbeddingError(DemoError):
    """The embedding service or local vector index failed."""


class TransactionError(DemoError):
    """A workspace transaction failed or could not be restored."""

