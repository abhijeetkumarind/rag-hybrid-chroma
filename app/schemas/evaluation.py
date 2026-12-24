from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


LLMProvider = Literal["groq", "gemini"]
EmbeddingProvider = Literal["sentence-transformer", "gemini"]
MetricName = Literal[
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]

DEFAULT_METRICS: list[MetricName] = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]


class EvaluationSampleRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User query to evaluate")
    answer: Optional[str] = Field(
        default=None,
        description="Generated answer. If omitted, the RAG chain will generate it.",
    )
    contexts: Optional[list[str]] = Field(
        default=None,
        description="Retrieved context chunks. If omitted, the hybrid retriever + reranker will fetch them.",
    )
    ground_truth: Optional[str] = Field(
        default=None,
        description="Reference answer required for context_recall (and context_precision).",
    )


class EvaluationRequest(BaseModel):
    samples: list[EvaluationSampleRequest] = Field(..., min_length=1)
    metrics: Optional[list[MetricName]] = Field(
        default=None,
        description="Metrics to compute. Defaults to metrics supported by the provided fields.",
    )
    llm_provider: LLMProvider = Field(
        default="groq",
        description="LLM provider used as the RAGAS judge (and for answer generation if omitted).",
    )
    embedding_provider: EmbeddingProvider = Field(
        default="sentence-transformer",
        description="Embedding provider used for RAGAS semantic metrics.",
    )


class SingleQueryEvaluationRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User query to run through the RAG pipeline and evaluate")
    ground_truth: Optional[str] = Field(
        default=None,
        description="Optional reference answer to unlock context_recall and context_precision.",
    )
    metrics: Optional[list[MetricName]] = Field(default=None)
    llm_provider: LLMProvider = Field(default="groq")
    embedding_provider: EmbeddingProvider = Field(default="sentence-transformer")


class EvaluationSampleResult(BaseModel):
    question: str
    answer: str
    contexts: list[str]
    ground_truth: Optional[str] = None
    scores: dict[str, Optional[float]]


class EvaluationResponse(BaseModel):
    llm_provider: LLMProvider
    embedding_provider: EmbeddingProvider
    metrics: list[str]
    summary: dict[str, Optional[float]]
    samples: list[EvaluationSampleResult]
    metadata: dict[str, Any] = Field(default_factory=dict)
