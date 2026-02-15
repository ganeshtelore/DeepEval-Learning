from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics  import FaithfulnessMetric
from deepeval.models import GeminiModel
from dotenv import load_dotenv

load_dotenv()

actual_output = "Machine learning is a subset of artificial intelligence that enables systems to learn patterns from data without being explicitly programmed."

retrieval_context = ["Machine learning is a subset of artificial intelligence. It allows systems to learn from data and improve performance without explicit programming."]

metric = FaithfulnessMetric(
    threshold=0.7,
    model=GeminiModel("gemini-2.5-flash-lite"),
    include_reason=True
)

test_case = LLMTestCase(
    input="What is machine learning?",
    actual_output=actual_output,
    retrieval_context=retrieval_context
)

evaluate(test_cases=[test_case], metrics=[metric])