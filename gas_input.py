from __future__ import annotations

import json
import math
import os
from numbers import Real
from pathlib import Path
from typing import NamedTuple

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, OpenAI


load_dotenv(Path(__file__).with_name(".env"))

_FIELDS = ("p", "V", "n", "T")


class GasProperties(NamedTuple):
    molar_mass: str
    gamma: float | None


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


def _request_json(
    description: str,
    system_prompt: str,
    schema_name: str,
    response_schema: dict,
) -> dict:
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
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": description},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": response_schema,
                },
            },
            temperature=0,
        )
    except APIConnectionError as exc:
        raise ValueError(
            "Не удалось подключиться к LM Studio. Проверьте сервер и LM_STUDIO_BASE_URL"
        ) from exc
    except APIError as exc:
        raise ValueError(f"LM Studio не смог обработать запрос: {exc}") from exc

    content = response.choices[0].message.content
    try:
        result = json.loads(content) if content else None
    except json.JSONDecodeError as exc:
        raise ValueError("LLM вернула некорректный JSON") from exc
    if not isinstance(result, dict):
        raise ValueError("LLM вернула неожиданную структуру ответа")
    return result


def parse_gas_parameters(description: str) -> dict[str, str | None]:
    description = description.strip()
    if not description:
        raise ValueError("Опишите параметры газа")

    parameters = _request_json(
        description, _SYSTEM_PROMPT, "gas_parameters", _RESPONSE_SCHEMA
    )
    if set(parameters) != set(_FIELDS):
        raise ValueError("LLM вернула неожиданную структуру параметров газа")
    if any(
        value is not None and not isinstance(value, str)
        for value in parameters.values()
    ):
        raise ValueError("LLM вернула параметры газа в неверном формате")
    return parameters


def parse_process_parameter(description: str, parameter: str) -> str:
    description = description.strip()
    if not description:
        raise ValueError("Опишите конечное значение параметра процесса")

    parameters = {
        "V": ("конечного объёма V", '"10 liter"'),
        "T": ("конечной температуры T", '"400 K"'),
    }
    if parameter not in parameters:
        raise ValueError("Неизвестный параметр процесса")
    name, example = parameters[parameter]
    system_prompt = f"""
Ты преобразуешь ограничение для изопроцесса идеального газа в JSON.
Извлеки явно указанное пользователем значение {name}. Запиши его в поле value
строкой из числа и единицы измерения на английском языке, совместимой с Pint,
например: {example}. Не вычисляй и не выдумывай значение. Если значение не
указано, запиши null. Не добавляй пояснений.
"""
    response_schema = {
        "type": "object",
        "properties": {
            "value": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": f"Значение {name} с единицей измерения или null",
            }
        },
        "required": ["value"],
        "additionalProperties": False,
    }
    result = _request_json(
        description, system_prompt, "process_parameter", response_schema
    )
    if set(result) != {"value"}:
        raise ValueError("LLM вернула неожиданную структуру параметра процесса")
    value = result["value"]
    if value is None:
        raise ValueError(f"Укажите значение {name} с единицей измерения")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("LLM вернула параметр процесса в неверном формате")
    return value.strip()


def parse_gas_properties(description: str) -> GasProperties:
    description = description.strip()
    if not description:
        raise ValueError("Введите молярную массу, название газа или gamma")

    system_prompt = """
Ты преобразуешь описание газа в JSON с молярной массой и показателем адиабаты gamma.
Если пользователь явно указал молярную массу M, извлеки её без изменения значения.
Если пользователь указал название или химическую формулу известного газа, определи
его молярную массу по стандартным атомным массам и стандартное gamma для модели
идеального газа с постоянной теплоёмкостью. Для одноатомного газа gamma равна 5/3,
для двухатомного газа при умеренной температуре приблизительно 7/5.
Запиши молярную массу в поле molar_mass строкой из числа и единицы измерения на
английском языке, совместимой с Pint, например: "28 g/mol" или "0.032 kg/mol".
Запиши gamma в поле gamma числом без единицы измерения, например: 1.67.
Явно указанные пользователем молярная масса и gamma имеют приоритет над значениями,
определёнными по названию газа. Если указана только численная молярная масса, а газ
не идентифицирован и gamma не указано, запиши gamma как null. Не выдумывай свойства
неизвестного газа: если молярную массу определить нельзя, запиши molar_mass как null.
Не добавляй пояснений.
"""
    response_schema = {
        "type": "object",
        "properties": {
            "molar_mass": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "Молярная масса M с единицей измерения или null",
            },
            "gamma": {
                "anyOf": [{"type": "number"}, {"type": "null"}],
                "description": "Безразмерный показатель адиабаты или null",
            },
        },
        "required": ["molar_mass", "gamma"],
        "additionalProperties": False,
    }
    result = _request_json(
        description, system_prompt, "gas_properties", response_schema
    )
    if set(result) != {"molar_mass", "gamma"}:
        raise ValueError("LLM вернула неожиданную структуру свойств газа")
    molar_mass = result["molar_mass"]
    if molar_mass is None:
        raise ValueError("Укажите молярную массу с единицей измерения")
    if not isinstance(molar_mass, str) or not molar_mass.strip():
        raise ValueError("LLM вернула молярную массу в неверном формате")
    gamma = result["gamma"]
    if gamma is not None:
        if not isinstance(gamma, Real):
            raise ValueError("LLM вернула gamma не в числовом формате")
        gamma = float(gamma)
        if not math.isfinite(gamma) or gamma <= 1:
            raise ValueError("LLM вернула недопустимое значение gamma")
    return GasProperties(molar_mass.strip(), gamma)
