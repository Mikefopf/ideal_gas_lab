from __future__ import annotations

from dataclasses import dataclass, field

from gas import GasState
from plots import maxwell_speeds
from plots import plot_maxwell_distribution as draw_maxwell_distribution
from plots import plot_process as draw_process
from processes import adiabatic, isobaric, isochoric, isothermal

_FIELDS = ("p", "V", "n", "T")


@dataclass(frozen=True)
class NeedsInput:
    kind: str
    question: str
    draft: dict = field(default_factory=dict)


@dataclass(frozen=True)
class StateToolResult:
    state: GasState
    text: str


@dataclass(frozen=True)
class ProcessToolResult:
    final_state: GasState
    A: object
    Q: object
    delta_U: object
    text: str
    figure: object


@dataclass(frozen=True)
class MaxwellToolResult:
    molar_mass: str
    gamma: float
    text: str
    figure: object


def format_state(state: GasState, title: str = "Состояние газа:") -> str:
    return "\n".join(
        (
            title,
            f"p = {state.p.to_compact():.3f~P}",
            f"V = {state.V.to('L').to_compact():.6f~P}",
            f"n = {state.n.to_compact():.6f~P}",
            f"T = {state.T.to_compact():.3f~P}",
        )
    )


def format_process(result) -> str:
    return "\n".join(
        (
            format_state(result.final_state, "Конечное состояние газа:"),
            f"A = {result.A.to('J').magnitude:.3f} Дж",
            f"Q = {result.Q.to('J').magnitude:.3f} Дж",
            f"ΔU = {result.delta_U.to('J').magnitude:.3f} Дж",
            "Проверка первого начала: Q = ΔU + A",
        )
    )


def format_maxwell(speeds) -> str:
    most_probable, average, rms = speeds
    return "\n".join(
        (
            "Характерные скорости:",
            f"Наиболее вероятная: {most_probable.magnitude:.3f} м/с",
            f"Средняя: {average.magnitude:.3f} м/с",
            f"Среднеквадратичная: {rms.magnitude:.3f} м/с",
        )
    )


def update_state(
    current_state: GasState | None, draft: dict, arguments: dict
) -> StateToolResult | NeedsInput:
    values = {
        field: getattr(current_state, field) if current_state is not None else None
        for field in _FIELDS
    }
    values.update(draft)
    for field in _FIELDS:
        if arguments[field] is not None:
            values[field] = arguments[field]

    recalculate = arguments["recalculate"]
    if recalculate is not None:
        values[recalculate] = None

    known = sum(values[field] is not None for field in _FIELDS)
    if known < 3:
        missing = 3 - known
        return NeedsInput(
            "state",
            f"Укажите ещё {missing} независимые величины из p, V, n, T "
            "с единицами измерения.",
            values,
        )

    gamma = current_state.gamma if current_state is not None else 1.4
    candidate = GasState(**values, gamma=gamma)
    try:
        candidate.solve()
    except ValueError:
        if known == 4 and recalculate is None:
            return NeedsInput(
                "recalculate",
                "Величины не удовлетворяют pV = nRT. Какую величину "
                "пересчитать: p, V, n или T?",
                values,
            )
        raise
    return StateToolResult(candidate, format_state(candidate))


def build_process(
    current_state: GasState | None, arguments: dict, show: bool = True
) -> ProcessToolResult | NeedsInput:
    if current_state is None:
        return NeedsInput(
            "state", "Сначала укажите любые три величины состояния: p, V, n, T."
        )

    process_type = arguments["process_type"]
    if process_type is None:
        return NeedsInput(
            "process",
            "Какой процесс построить: изотермический, изобарный, "
            "изохорный или адиабатический?",
        )

    final_value = arguments["final_value"]
    if final_value is None:
        name = (
            "конечный объём"
            if process_type in {"isothermal", "adiabatic"}
            else "конечную температуру"
        )
        return NeedsInput("process", f"Укажите {name} процесса с единицей измерения.")

    processes = {
        "isothermal": (isothermal, "Изотермический процесс"),
        "isobaric": (isobaric, "Изобарный процесс"),
        "isochoric": (isochoric, "Изохорный процесс"),
        "adiabatic": (adiabatic, "Адиабатический процесс"),
    }
    calculate, title = processes[process_type]
    result = calculate(current_state, final_value)
    figure, _ = draw_process(result.points, title, show=show)
    return ProcessToolResult(
        result.final_state,
        result.A,
        result.Q,
        result.delta_U,
        format_process(result),
        figure,
    )


def build_maxwell(
    current_state: GasState | None,
    known_molar_mass: str | None,
    arguments: dict,
    show: bool = True,
) -> MaxwellToolResult | NeedsInput:
    if current_state is None:
        return NeedsInput(
            "state", "Сначала укажите любые три величины состояния: p, V, n, T."
        )

    molar_mass = arguments["molar_mass"] or known_molar_mass
    if molar_mass is None:
        return NeedsInput(
            "maxwell",
            "Укажите название газа или молярную массу; при желании укажите gamma.",
        )

    gamma = arguments["gamma"]
    if gamma is not None:
        gamma = GasState._validate_gamma(gamma)
    else:
        gamma = current_state.gamma
    speeds = maxwell_speeds(current_state.T, molar_mass)
    figure, _ = draw_maxwell_distribution(
        current_state.T, molar_mass, show=show
    )
    current_state.gamma = gamma
    return MaxwellToolResult(
        molar_mass, gamma, format_maxwell(speeds), figure
    )
