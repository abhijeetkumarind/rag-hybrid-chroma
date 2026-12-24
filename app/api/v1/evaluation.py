from fastapi import APIRouter, HTTPException

from app.schemas.evaluation import (
    DEFAULT_METRICS,
    EvaluationRequest,
    EvaluationResponse,
    SingleQueryEvaluationRequest,
)
from app.workflows.evaluation_workflow import evaluate_query, evaluate_samples

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


@router.get("/metrics")
def list_metrics():
    """List supported RAGAS metrics and provider options."""
    return {
        "metrics": list(DEFAULT_METRICS),
        "requires_ground_truth": ["context_recall"],
        "uses_ground_truth_when_present": ["context_precision"],
        "llm_providers": ["groq", "gemini"],
        "embedding_providers": ["sentence-transformer", "gemini"],
    }


@router.post("/run", response_model=EvaluationResponse)
async def run_evaluation(request: EvaluationRequest):
    """Evaluate one or more RAG samples using RAGAS."""
    try:
        return await evaluate_samples(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/query", response_model=EvaluationResponse)
async def evaluate_single_query(request: SingleQueryEvaluationRequest):
    """Run a query through the hybrid RAG pipeline and evaluate it with RAGAS."""
    try:
        return await evaluate_query(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
