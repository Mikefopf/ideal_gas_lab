from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, OpenAI


load_dotenv(Path(__file__).with_name(".env"))

_FIELDS = ("p", "V", "n", "T")
_PROPERTY_FIELDS = ("gas_name", "molar_mass", "gamma")


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict


@dataclass(frozen=True)
class AgentPlan:
    kind: str
    message: str | None
    calls: tuple[ToolCall, ...]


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


_AGENT_SYSTEM_PROMPT = """
Ты планируешь действия диалогового агента идеального газа. Проанализируй весь
запрос пользователя и верни только JSON по заданной схеме. Выбирай лишь действия
update_state, plot_process и plot_maxwell, необходимые для явно выраженных намерений.

update_state извлекает только явно указанные в текущем ответе пользователя p, V, n, T
и свойства газа: gas_name, molar_mass, gamma. Значения величин записывай строками с
английскими единицами, совместимыми с Pint, например "2 atm", "5 liter", "1 mol",
"25 degC", "4 g/mol". Не вычисляй и не копируй отсутствующие величины из контекста:
неуказанное записывай null. Поле recalculate заполняй только когда пользователь
отвечает, какую величину пересчитать: p, V, n или T.

По явно указанному названию известного газа определи молярную массу по стандартным
атомным массам и стандартное gamma: 5/3 для одноатомного и приблизительно 7/5 для
двухатомного при умеренной температуре. Явные значения пользователя важнее стандартных.
Не выдумывай свойства неизвестного газа.

plot_process принимает process_type: isothermal для изотермического, isobaric для
изобарного, isochoric для изохорного, adiabatic для адиабатического процесса.
В final_value извлекай конечный объём для isothermal и adiabatic либо конечную
температуру для isobaric и isochoric. Если тип или значение отсутствует, оставь null:
исполнитель задаст вопрос и сохранит план.

plot_maxwell не принимает свойства газа и использует газ и молярную массу, уже сохранённые
update_state. Если пользователь задаёт газ или молярную массу вместе с запросом
распределения, сначала добавь update_state с этими свойствами.

Если в запросе есть новые параметры газа и визуализация, включи update_state перед
визуализацией. Если запрошены процесс и распределение, включи plot_process перед
plot_maxwell. Не добавляй изменение состояния, если пользователь просит только график
и не сообщает новых параметров. Не повторяй уже завершённые действия из контекста.

Если в контексте есть pending, пользователь отвечает на уточнение. Верни ровно один
вызов инструмента pending.tool с дополненными аргументами ответа, кроме случая
pending.needs=state: тогда верни один update_state с параметрами из ответа. Остаток
плана вернуть не нужно. Если намерение всё ещё непонятно, верни kind=clarify с одним
конкретным вопросом в message и пустым calls.

Для неподдерживаемого или неоднозначного нового запроса также используй kind=clarify.
Для исполняемого плана используй kind=tools, message=null и непустой calls.
"""


def _nullable_string(description: str) -> dict:
    return {
        "anyOf": [{"type": "string"}, {"type": "null"}],
        "description": description,
    }


_UPDATE_STATE_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "const": "update_state"},
        "arguments": {
            "type": "object",
            "properties": {
                field: _nullable_string(f"Явно указанное значение {field} или null")
                for field in _FIELDS
            }
            | {
                "gas_name": _nullable_string("Название газа или null"),
                "molar_mass": _nullable_string(
                    "Молярная масса с единицей Pint или null"
                ),
                "gamma": {
                    "anyOf": [{"type": "number"}, {"type": "null"}],
                    "description": "Показатель адиабаты или null",
                },
                "recalculate": {
                    "anyOf": [
                        {"type": "string", "enum": list(_FIELDS)},
                        {"type": "null"},
                    ]
                }
            },
            "required": [*list(_FIELDS), *_PROPERTY_FIELDS, "recalculate"],
            "additionalProperties": False,
        },
    },
    "required": ["name", "arguments"],
    "additionalProperties": False,
}

_PROCESS_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "const": "plot_process"},
        "arguments": {
            "type": "object",
            "properties": {
                "process_type": {
                    "anyOf": [
                        {
                            "type": "string",
                            "enum": [
                                "isothermal",
                                "isobaric",
                                "isochoric",
                                "adiabatic",
                            ],
                        },
                        {"type": "null"},
                    ]
                },
                "final_value": _nullable_string(
                    "Конечный объём или температура с единицей либо null"
                ),
            },
            "required": ["process_type", "final_value"],
            "additionalProperties": False,
        },
    },
    "required": ["name", "arguments"],
    "additionalProperties": False,
}

_MAXWELL_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "const": "plot_maxwell"},
        "arguments": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    "required": ["name", "arguments"],
    "additionalProperties": False,
}

_AGENT_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["tools", "clarify"]},
        "message": _nullable_string("Конкретный вопрос пользователю или null"),
        "calls": {
            "type": "array",
            "items": {
                "anyOf": [
                    _UPDATE_STATE_SCHEMA,
                    _PROCESS_TOOL_SCHEMA,
                    _MAXWELL_TOOL_SCHEMA,
                ]
            },
        },
    },
    "required": ["kind", "message", "calls"],
    "additionalProperties": False,
}

_ARGUMENT_FIELDS = {
    "update_state": {*_FIELDS, *_PROPERTY_FIELDS, "recalculate"},
    "plot_process": {"process_type", "final_value"},
    "plot_maxwell": set(),
}
_PROCESS_TYPES = {"isothermal", "isobaric", "isochoric", "adiabatic"}


def _clean_nullable_string(value, field: str):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Поле {field} должно быть непустой строкой или null")
    return value.strip()


def _validate_arguments(name: str, arguments) -> dict:
    expected = _ARGUMENT_FIELDS[name]
    if not isinstance(arguments, dict) or set(arguments) != expected:
        raise ValueError(f"Неожиданная структура аргументов инструмента {name}")

    result = dict(arguments)
    if name == "update_state":
        for field in (*_FIELDS, "gas_name", "molar_mass"):
            result[field] = _clean_nullable_string(result[field], field)
        recalculate = result["recalculate"]
        if recalculate is not None and recalculate not in _FIELDS:
            raise ValueError("Поле recalculate должно быть p, V, n, T или null")
        gamma = result["gamma"]
        if gamma is not None:
            if isinstance(gamma, bool) or not isinstance(gamma, Real):
                raise ValueError("Поле gamma должно быть числом или null")
            gamma = float(gamma)
            if not math.isfinite(gamma) or gamma <= 1:
                raise ValueError("Поле gamma должно быть конечным числом больше 1")
            result["gamma"] = gamma
    elif name == "plot_process":
        process_type = result["process_type"]
        if process_type is not None and process_type not in _PROCESS_TYPES:
            raise ValueError("Неизвестный тип процесса в плане агента")
        result["final_value"] = _clean_nullable_string(
            result["final_value"], "final_value"
        )
    return result


def _parse_agent_plan(result) -> AgentPlan:
    if not isinstance(result, dict) or set(result) != {"kind", "message", "calls"}:
        raise ValueError("LLM вернула неожиданную структуру плана агента")
    kind = result["kind"]
    if kind not in {"tools", "clarify"}:
        raise ValueError("LLM вернула неизвестный тип плана агента")
    raw_calls = result["calls"]
    if not isinstance(raw_calls, list):
        raise ValueError("Поле calls плана агента должно быть массивом")

    calls = []
    for raw_call in raw_calls:
        if not isinstance(raw_call, dict) or set(raw_call) != {"name", "arguments"}:
            raise ValueError("LLM вернула неожиданную структуру вызова инструмента")
        name = raw_call["name"]
        if name not in _ARGUMENT_FIELDS:
            raise ValueError(f"LLM вернула неизвестный инструмент: {name}")
        calls.append(ToolCall(name, _validate_arguments(name, raw_call["arguments"])))

    message = result["message"]
    if kind == "clarify":
        message = _clean_nullable_string(message, "message")
        if message is None or calls:
            raise ValueError("Уточнение должно содержать вопрос и не содержать вызовов")
    elif message is not None or not calls:
        raise ValueError("Исполняемый план должен содержать вызовы и message=null")
    return AgentPlan(kind, message, tuple(calls))


def plan_agent_actions(description: str, context: dict | None = None) -> AgentPlan:
    description = description.strip()
    if not description:
        raise ValueError("Введите запрос агенту")
    payload = json.dumps(
        {"request": description, "context": context or {}}, ensure_ascii=False
    )
    result = _request_json(
        payload, _AGENT_SYSTEM_PROMPT, "ideal_gas_agent_plan", _AGENT_PLAN_SCHEMA
    )
    return _parse_agent_plan(result)
