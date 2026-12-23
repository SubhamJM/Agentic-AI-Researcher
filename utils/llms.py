import os

from dotenv import load_dotenv
from graph.schemas import QueryOutput, ReportOutput, CompletionOutput

load_dotenv()  # Load environment variables from .env file

def get_structured_llm(role: str, schema, gemini_model: str, temperature: float = 0):
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        model = ChatOllama(
            model=os.getenv(f"{role}_MODEL") or os.getenv("OLLAMA_MODEL", "qwen3.5:4b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            num_ctx=int(os.getenv("OLLAMA_CONTEXT_SIZE", "32768")),
            temperature=temperature,
            reasoning=False
        )
        return model.with_structured_output(schema, method="json_schema")

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = ChatGoogleGenerativeAI(
            model=os.getenv(f"{role}_MODEL") or gemini_model,
            temperature=temperature
        )
        return model.with_structured_output(schema)

    raise ValueError("LLM_PROVIDER must be 'ollama' or 'gemini'.")


llm1_with_structured_output = get_structured_llm("PLANNER", QueryOutput, "gemini-2.5-flash", 0.8)
llm2_with_structured_output = get_structured_llm("WRITER", ReportOutput, "gemini-3.1-flash-lite")
llm3_with_structured_output = get_structured_llm("JUDGE", CompletionOutput, "gemini-3.1-flash-lite")
