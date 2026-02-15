from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.models import GeminiModel
from deepeval import assert_test
from dotenv import load_dotenv


load_dotenv()


def test_machine_learning_answer():
    test_case = LLMTestCase(
        input="What is machine learning?",
        actual_output="Machine learning is a field of AI that allows systems to learn from data.",
        # expected_output="Machine learning is a subset of artificial intelligence where systems learn patterns from data."
    )

    metric = AnswerRelevancyMetric(
        threshold=0.7,
        model=GeminiModel(model="gemini-2.5-flash-lite")
    )

    assert_test(test_case, [metric])
