"""Local LLM Wiki demo."""

from .compiler import Compiler
from .embedding import OpenAICompatibleEmbedding
from .llm import OpenAICompatibleLLM
from .workspace import Workspace

__all__ = ["Compiler", "OpenAICompatibleEmbedding", "OpenAICompatibleLLM", "Workspace"]
__version__ = "0.3.0"

