"""Run a standalone RAGAS evaluation against pre-supplied or live hybrid RAG samples."""

import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from app.schemas.evaluation import EvaluationRequest, EvaluationSampleRequest
from app.workflows.evaluation_workflow import evaluate_samples


async def main() -> None:
    request = EvaluationRequest(
        samples=[
            EvaluationSampleRequest(
                question="What does the uploaded sample document say?",
                answer="The uploaded sample document says hello world.",
                contexts=["hello world"],
                ground_truth="hello world",
            )
        ],
        llm_provider="groq",
        embedding_provider="sentence-transformer",
    )
    result = await evaluate_samples(request)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
