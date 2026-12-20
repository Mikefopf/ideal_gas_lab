from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, OpenAI


load_dotenv(Path(__file__).with_name(".env"))

_FIELDS = ("p", "V", "n", "T")
_SYSTEM_PROMPT = """
Ты преобразуешь описание состояния идеального газа в JSON.
Извлекай только явно указанные пользователем значения давления p, объёма V,
количества вещества n и температуры T. Не вычисляй и не выдумывай отсутствующие
величины: неизвестное значение записывай как null. Известное значение записывай
строкой из числа и единицы измерения на английском языке, совместимой с Pint,
например: "2 atm", "5 liter", "1 mol", "25 degC". Не добавляй пояснений.
"""
_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        field: {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "description": f"Значение {field} с единицей измерения или null",
        }
        for field in _FIELDS
    },
    "required": list(_FIELDS),
    "additionalProperties": False,
}


def parse_gas_parameters(description: str) -> dict[str, str | None]:
    description = description.strip()
    if not description:
        raise ValueError("Опишите параметры газа")

    base_url = os.getenv("LM_STUDIO_BASE_URL")
    model = os.getenv("LM_STUDIO_MODEL")
    missing = [
        name
        for name, value in (
            ("LM_STUDIO_BASE_URL", base_url),
            ("LM_STUDIO_MODEL", model),
        )
        if not value
    ]
    if missing:
        raise ValueError(
            f"Задайте {', '.join(missing)} в файле ideal_gas_lab/.env"
        )

    client = OpenAI(
        base_url=base_url,
        api_key=os.getenv("LM_STUDIO_API_KEY", "lm-studio"),
        timeout=300,
        max_retries=0,
    )
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": description},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "gas_parameters",
                    "strict": True,
                    "schema": _RESPONSE_SCHEMA,
                },
            },
            temperature=0,
        )
    except APIConnectionError as exc:
        raise ValueError(
            "Не удалось подключиться к LM Studio. Проверьте сервер и LM_STUDIO_BASE_URL"
        ) from exc
    except APIError as exc:
        raise ValueError(f"LM Studio не смог обработать описание: {exc}") from exc

    content = response.choices[0].message.content
    try:
        parameters = json.loads(content) if content else None
    except json.JSONDecodeError as exc:
        raise ValueError("LLM вернула некорректный JSON") from exc

    if not isinstance(parameters, dict) or set(parameters) != set(_FIELDS):
        raise ValueError("LLM вернула неожиданную структуру параметров газа")
    if any(
        value is not None and not isinstance(value, str)
        for value in parameters.values()
    ):
        raise ValueError("LLM вернула параметры газа в неверном формате")
    return parameters
