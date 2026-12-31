"""Model providers. Tests replace these with fakes."""
import json
from typing import Protocol, TypeVar

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config import Settings
from app.meter import usage
from app.schemas import ToolCall

T = TypeVar("T", bound=BaseModel)

# name -> (description, argument model)
ToolSpecs = dict[str, tuple[str, type[BaseModel]]]

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMError(RuntimeError):
    """The model service failed or returned something unusable."""


class ChatModel(Protocol):
    def structured(self, system: str, prompt: str, schema: type[T]) -> T: ...
    def choose_tool(self, system: str, prompt: str, tools: ToolSpecs) -> ToolCall: ...


class LLM(ChatModel, Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _count(response) -> None:
    used = getattr(response, "usage_metadata", None)
    if used and used.prompt_token_count:
        usage.set((used.prompt_token_count, used.candidates_token_count or 0))


class GeminiLLM:
    def __init__(self, settings: Settings, client: genai.Client | None = None):
        key = settings.gemini_api_key.get_secret_value()
        if client is None and not key:
            raise LLMError("GEMINI_API_KEY is missing. Add it to your .env file.")
        self.settings = settings
        self.client = client or genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                timeout=60_000,
                retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0),
            ),
        )

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        try:
            result = self.client.models.embed_content(
                model=self.settings.embed_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.settings.embed_dim,
                ),
            )
            return [item.values for item in result.embeddings]
        except Exception as error:
            raise LLMError(f"Embedding request failed: {error}") from error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        try:
            response = self.client.models.generate_content(
                model=self.settings.chat_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            _count(response)
            return schema.model_validate_json(response.text or "")
        except Exception as error:
            raise LLMError(f"Gemini request failed: {error}") from error

    def choose_tool(self, system: str, prompt: str, tools: ToolSpecs) -> ToolCall:
        declarations = [
            types.FunctionDeclaration(
                name=name,
                description=description,
                parameters_json_schema=args.model_json_schema(),
            )
            for name, (description, args) in tools.items()
        ]
        try:
            response = self.client.models.generate_content(
                model=self.settings.chat_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    tools=[types.Tool(function_declarations=declarations)],
                    tool_config=types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(mode="ANY")
                    ),
                ),
            )
            _count(response)
            call = response.function_calls[0]
            return ToolCall(name=call.name, args=dict(call.args or {}))
        except Exception as error:
            raise LLMError(f"Gemini tool call failed: {error}") from error


class GroqLLM:
    """Backup chat model using Groq's OpenAI-compatible API."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.model = settings.groq_model
        self.http = http or httpx.Client(
            timeout=60,
            headers={"Authorization": f"Bearer {settings.groq_api_key.get_secret_value()}"},
        )

    def _chat(self, system: str, prompt: str, **extra) -> dict:
        response = self.http.post(
            GROQ_URL,
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                **extra,
            },
        )
        response.raise_for_status()
        data = response.json()
        if used := data.get("usage"):
            usage.set((used["prompt_tokens"], used["completion_tokens"]))
        return data["choices"][0]["message"]

    def structured(self, system: str, prompt: str, schema: type[T]) -> T:
        system = f"{system}\nReply with JSON matching this schema: {json.dumps(schema.model_json_schema())}"
        try:
            message = self._chat(system, prompt, response_format={"type": "json_object"})
            return schema.model_validate_json(message["content"])
        except Exception as error:
            raise LLMError(f"Groq request failed: {error}") from error

    def choose_tool(self, system: str, prompt: str, tools: ToolSpecs) -> ToolCall:
        specs = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": args.model_json_schema(),
                },
            }
            for name, (description, args) in tools.items()
        ]
        try:
            message = self._chat(system, prompt, tools=specs, tool_choice="required")
            function = message["tool_calls"][0]["function"]
            return ToolCall(name=function["name"], args=json.loads(function["arguments"]))
        except Exception as error:
            raise LLMError(f"Groq tool call failed: {error}") from error
