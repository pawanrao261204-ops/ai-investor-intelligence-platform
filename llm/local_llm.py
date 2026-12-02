import json
import re

from ollama import Client
from pydantic import BaseModel


def get_ollama_client() -> Client:
    """
    Create local Ollama client.

    Returns:
        Ollama client.
    """
    return Client(host="http://localhost:11434")


def get_structured_completion(
    prompt: str,
    response_model: type[BaseModel],
    model: str | None = None
) -> BaseModel:
    """
    Generate structured output using a local Ollama model.

    Args:
        prompt: Input prompt.
        response_model: Pydantic response model.
        model: Ollama model name (default: phi3).

    Returns:
        Parsed response model.
    """
    model = model or "phi3"

    client = get_ollama_client()

    schema_hint = json.dumps(response_model.model_json_schema(), indent=2)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert financial analyst. "
                "Respond with valid JSON only, matching this schema:\n"
                f"{schema_hint}"
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    response = client.chat(
        model=model,
        messages=messages,
        format="json"
    )

    text = response["message"]["content"]
    print("[debug] Raw model output:\n", text)

    match = re.search(r"\{.*\}", text, re.S)
    json_text = match.group(0) if match else text

    try:
        if isinstance(json_text, str) and json_text.strip() in ("null", "None", ""):
            if hasattr(response_model, "model_construct"):
                return response_model.model_construct()
            try:
                return response_model.model_validate({})
            except Exception:
                raise RuntimeError(
                    "Model returned null and cannot construct an empty instance."
                )

        if hasattr(response_model, "model_validate_json"):
            parsed = response_model.model_validate_json(json_text)
        else:
            parsed = response_model.parse_raw(json_text)

        return parsed
    except Exception as e:
        raise RuntimeError(f"Failed to parse JSON response: {e}\nRaw output:\n{text}") from e