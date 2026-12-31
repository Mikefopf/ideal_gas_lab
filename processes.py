from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import pint

from gas import GasState, R, ureg


class ProcessResult(NamedTuple):
    final_state: GasState
    points: dict
    A: ureg.Quantity
    Q: ureg.Quantity
    delta_U: ureg.Quantity


def _parameter(value, unit: str, name: str):
    try:
        quantity = ureg.Quantity(value).to(unit)
    except pint.DimensionalityError as exc:
        raise ValueError(f"Величина {name} должна иметь размерность {unit}") from exc
    if not math.isfinite(quantity.magnitude) or quantity.magnitude <= 0:
        raise ValueError(f"Величина {name} должна быть конечной и положительной")
    return quantity


def _fractions(num_points: int) -> np.ndarray:
    if num_points < 2:
        raise ValueError("Количество точек должно быть не меньше двух")
    return np.linspace(0.0, 1.0, num_points)


def _heat_capacities(state: GasState):
    c_v = R / (state.gamma - 1)
    return c_v, state.gamma * c_v


def _internal_energy_change(state: GasState, final_T) -> ureg.Quantity:
    c_v, _ = _heat_capacities(state)
    return (state.n * c_v * (final_T - state.T)).to("J")


def isothermal(initial: GasState, final_V, num_points: int = 100) -> ProcessResult:
    initial.solve()
    final_V = _parameter(final_V, "m^3", "конечный объём")
    fractions = _fractions(num_points)

    volumes = initial.V + fractions * (final_V - initial.V)
    temperatures = initial.T * np.ones(num_points)
    pressures = (initial.n * R * temperatures / volumes).to("Pa")
    final_state = GasState(
        pressures[-1],
        volumes[-1],
        initial.n,
        temperatures[-1],
        gamma=initial.gamma,
        gas_name=initial.gas_name,
        molar_mass=initial.molar_mass,
    ).solve()

    work = (initial.n * R * initial.T * np.log(final_V / initial.V)).to("J")
    delta_u = 0.0 * ureg.J
    return ProcessResult(
        final_state,
        {"p": pressures, "V": volumes, "T": temperatures},
        work,
        work,
        delta_u,
    )


def isobaric(initial: GasState, final_T, num_points: int = 100) -> ProcessResult:
    initial.solve()
    final_T = _parameter(final_T, "K", "конечная температура")
    fractions = _fractions(num_points)

    temperatures = initial.T + fractions * (final_T - initial.T)
    pressures = initial.p * np.ones(num_points)
    volumes = (initial.n * R * temperatures / pressures).to("m^3")
    final_state = GasState(
        pressures[-1],
        volumes[-1],
        initial.n,
        temperatures[-1],
        gamma=initial.gamma,
        gas_name=initial.gas_name,
        molar_mass=initial.molar_mass,
    ).solve()

    work = (initial.p * (final_state.V - initial.V)).to("J")
    _, c_p = _heat_capacities(initial)
    heat = (initial.n * c_p * (final_T - initial.T)).to("J")
    delta_u = _internal_energy_change(initial, final_T)
    return ProcessResult(
        final_state,
        {"p": pressures, "V": volumes, "T": temperatures},
        work,
        heat,
        delta_u,
    )


def isochoric(initial: GasState, final_T, num_points: int = 100) -> ProcessResult:
    initial.solve()
    final_T = _parameter(final_T, "K", "конечная температура")
    fractions = _fractions(num_points)

    temperatures = initial.T + fractions * (final_T - initial.T)
    volumes = initial.V * np.ones(num_points)
    pressures = (initial.n * R * temperatures / volumes).to("Pa")
    final_state = GasState(
        pressures[-1],
        volumes[-1],
        initial.n,
        temperatures[-1],
        gamma=initial.gamma,
        gas_name=initial.gas_name,
        molar_mass=initial.molar_mass,
    ).solve()

    work = 0.0 * ureg.J
    delta_u = _internal_energy_change(initial, final_T)
    return ProcessResult(
        final_state,
        {"p": pressures, "V": volumes, "T": temperatures},
        work,
        delta_u,
        delta_u,
    )


def adiabatic(initial: GasState, final_V, num_points: int = 100) -> ProcessResult:
    initial.solve()
    final_V = _parameter(final_V, "m^3", "конечный объём")
    fractions = _fractions(num_points)

    volumes = initial.V + fractions * (final_V - initial.V)
    pressures = (initial.p * (initial.V / volumes) ** initial.gamma).to("Pa")
    temperatures = (pressures * volumes / (initial.n * R)).to("K")
    final_state = GasState(
        pressures[-1],
        volumes[-1],
        initial.n,
        temperatures[-1],
        gamma=initial.gamma,
        gas_name=initial.gas_name,
        molar_mass=initial.molar_mass,
    ).solve()

    work = (
        (initial.p * initial.V - final_state.p * final_state.V) / (initial.gamma - 1)
    ).to("J")
    heat = 0.0 * ureg.J
    delta_u = _internal_energy_change(initial, final_state.T)
    return ProcessResult(
        final_state,
        {"p": pressures, "V": volumes, "T": temperatures},
        work,
        heat,
        delta_u,
    )
