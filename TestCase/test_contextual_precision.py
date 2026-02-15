from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualPrecisionMetric
from deepeval.models import GeminiModel
from dotenv import load_dotenv

load_dotenv()

actual_output = "Machine learning is a subset of artificial intelligence that enables systems to learn patterns from data without being explicitly programmed."
expected_output = "Machine learning is a subset of artificial intelligence where systems learn from data and improve without being explicitly programmed."
retrieval_context = ["Machine learning is a subset of artificial intelligence. It allows systems to learn from data and improve performance without explicit programming."]

metric = ContextualPrecisionMetric(
    threshold=0.7,
    model=GeminiModel("gemini-2.5-flash-lite"),
    include_reason=True
)

test_case = LLMTestCase(
    input="What is machine learning?",
    actual_output=actual_output,
    expected_output=expected_output,
    retrieval_context=retrieval_context
)

assert_test(test_case, [metric])
