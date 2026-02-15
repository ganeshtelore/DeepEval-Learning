# DeepEval Learning

This project demonstrates how to use DeepEval for evaluating LLM outputs.

## Prerequisites

- Python 3.10 or higher
- A Google Gemini API Key (or other LLM provider key)

## Setup

1.  **Configure Environment**:
    - Rename `.env.example` to `.env`.
    - Open `.env` and paste your Google API Key:
      ```
      GOOGLE_API_KEY=your_actual_api_key_here
      ```

2.  **Install Dependencies**:
    You can use `pip`:
    ```bash
    pip install deepeval google-genai python-dotenv
    ```
    
    Or if you have `uv` installed:
    ```bash
    uv sync
    ```

## Running Tests

To run the demo test case:

```bash
deepeval test run TestCase/test_demo.py
```

If using `uv`:
```bash
uv run deepeval test run TestCase/test_demo.py
```
