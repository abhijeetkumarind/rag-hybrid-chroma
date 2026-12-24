import logging
import math
import os
from functools import lru_cache
from typing import Optional

from google import genai
from langchain_core.output_parsers import StrOutputParser
from openai import AsyncOpenAI
from ragas.embeddings import GoogleEmbeddings, HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextPrecisionWithoutReference,
    ContextRecall,
    Faithfulness,
)

from app.core.constants import EMBEDDING_MODEL
from app.llm.factory import LLM
from app.prompts.chat import prompt as chat_prompt
from app.prompts.retrieval import retrieve_documents
from app.schemas.evaluation import (
    DEFAULT_METRICS,
    EmbeddingProvider,
    EvaluationRequest,
    EvaluationResponse,
    EvaluationSampleRequest,
    EvaluationSampleResult,
    LLMProvider,
    MetricName,
    SingleQueryEvaluationRequest,
)

logger = logging.getLogger(__name__)

GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _safe_float(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, 4)


def get_ragas_llm(provider: LLMProvider):
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY must be set to use Groq as the RAGAS judge.")
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        client = AsyncOpenAI(api_key=api_key, base_url=GROQ_OPENAI_BASE_URL)
        return llm_factory(model=model, provider="groq", client=client)

    if provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY or GEMINI_API_KEY must be set to use Gemini as the RAGAS judge."
            )
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        client = AsyncOpenAI(api_key=api_key, base_url=GEMINI_OPENAI_BASE_URL)
        return llm_factory(model=model, provider="openai", client=client)

    raise ValueError(f"Unsupported LLM provider: {provider}")


@lru_cache(maxsize=2)
def get_ragas_embeddings(provider: EmbeddingProvider):
    if provider == "sentence-transformer":
        return HuggingFaceEmbeddings(
            model=EMBEDDING_MODEL,
            normalize_embeddings=True,
        )

    if provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY or GEMINI_API_KEY must be set to use Gemini embeddings."
            )
        model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        client = genai.Client(api_key=api_key)
        return GoogleEmbeddings(client=client, model=model)

    raise ValueError(f"Unsupported embedding provider: {provider}")


async def _generate_answer(question: str, contexts: list[str], llm_provider: LLMProvider) -> str:
    llm = LLM.create(llm_provider)
    chain = chat_prompt | llm | StrOutputParser()
    context_text = "\n\n".join(contexts)
    result = await chain.ainvoke({"context": context_text, "query": question})
    return str(result)


async def _resolve_sample(
    sample: EvaluationSampleRequest,
    llm_provider: LLMProvider,
) -> tuple[str, list[str]]:
    contexts = sample.contexts
    if contexts is None:
        docs = retrieve_documents(sample.question)
        contexts = [doc.page_content for doc in docs]

    answer = sample.answer
    if answer is None:
        answer = await _generate_answer(sample.question, contexts, llm_provider)

    return answer, contexts


def _select_metrics(
    requested: Optional[list[MetricName]],
    has_ground_truth: bool,
) -> tuple[list[MetricName], dict[str, str]]:
    candidates = list(requested) if requested else list(DEFAULT_METRICS)
    selected: list[MetricName] = []
    skipped: dict[str, str] = {}

    for metric_name in candidates:
        if metric_name == "context_recall" and not has_ground_truth:
            skipped[metric_name] = "Skipped because no sample provided ground_truth."
            continue
        if metric_name not in selected:
            selected.append(metric_name)

    return selected, skipped


async def _score_sample(
    *,
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: Optional[str],
    metric_names: list[MetricName],
    judge_llm,
    embeddings,
    errors: list[dict[str, str]],
) -> dict[str, Optional[float]]:
    scores: dict[str, Optional[float]] = {}

    for name in metric_names:
        try:
            if name == "faithfulness":
                metric = Faithfulness(llm=judge_llm)
                result = await metric.ascore(
                    user_input=question,
                    response=answer,
                    retrieved_contexts=contexts,
                )
            elif name == "answer_relevancy":
                metric = AnswerRelevancy(llm=judge_llm, embeddings=embeddings)
                result = await metric.ascore(
                    user_input=question,
                    response=answer,
                )
            elif name == "context_precision":
                if ground_truth:
                    metric = ContextPrecisionWithReference(llm=judge_llm)
                    result = await metric.ascore(
                        user_input=question,
                        reference=ground_truth,
                        retrieved_contexts=contexts,
                    )
                else:
                    metric = ContextPrecisionWithoutReference(llm=judge_llm)
                    result = await metric.ascore(
                        user_input=question,
                        response=answer,
                        retrieved_contexts=contexts,
                    )
            elif name == "context_recall":
                if not ground_truth:
                    scores[name] = None
                    continue
                metric = ContextRecall(llm=judge_llm)
                result = await metric.ascore(
                    user_input=question,
                    retrieved_contexts=contexts,
                    reference=ground_truth,
                )
            else:
                scores[name] = None
                continue

            scores[name] = _safe_float(getattr(result, "value", result))
        except Exception as exc:
            logger.exception("RAGAS metric '%s' failed for query '%s'", name, question)
            errors.append({"metric": name, "question": question, "error": str(exc)})
            scores[name] = None

    return scores


async def evaluate_samples(request: EvaluationRequest) -> EvaluationResponse:
    has_ground_truth = any(bool(s.ground_truth) for s in request.samples)
    metric_names, skipped_metrics = _select_metrics(request.metrics, has_ground_truth)

    if not metric_names:
        raise ValueError(
            "No runnable RAGAS metrics selected. Provide ground_truth or select metrics that do not require it."
        )

    judge_llm = get_ragas_llm(request.llm_provider)
    embeddings = (
        get_ragas_embeddings(request.embedding_provider)
        if "answer_relevancy" in metric_names
        else None
    )

    sample_results: list[EvaluationSampleResult] = []
    errors: list[dict[str, str]] = []

    for sample in request.samples:
        answer, contexts = await _resolve_sample(sample, request.llm_provider)
        scores = await _score_sample(
            question=sample.question,
            answer=answer,
            contexts=contexts,
            ground_truth=sample.ground_truth,
            metric_names=metric_names,
            judge_llm=judge_llm,
            embeddings=embeddings,
            errors=errors,
        )
        sample_results.append(
            EvaluationSampleResult(
                question=sample.question,
                answer=answer,
                contexts=contexts,
                ground_truth=sample.ground_truth,
                scores=scores,
            )
        )

    summary: dict[str, Optional[float]] = {}
    for name in metric_names:
        vals = [r.scores[name] for r in sample_results if r.scores.get(name) is not None]
        summary[name] = _safe_float(sum(vals) / len(vals)) if vals else None

    metadata: dict = {"sample_count": len(sample_results)}
    if skipped_metrics:
        metadata["skipped_metrics"] = skipped_metrics
    if errors:
        metadata["errors"] = errors

    return EvaluationResponse(
        llm_provider=request.llm_provider,
        embedding_provider=request.embedding_provider,
        metrics=list(metric_names),
        summary=summary,
        samples=sample_results,
        metadata=metadata,
    )


async def evaluate_query(request: SingleQueryEvaluationRequest) -> EvaluationResponse:
    batch_request = EvaluationRequest(
        samples=[
            EvaluationSampleRequest(
                question=request.question,
                ground_truth=request.ground_truth,
            )
        ],
        metrics=request.metrics,
        llm_provider=request.llm_provider,
        embedding_provider=request.embedding_provider,
    )
    return await evaluate_samples(batch_request)
