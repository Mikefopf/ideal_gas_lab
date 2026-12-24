import math

import matplotlib.pyplot as plt
import numpy as np
import pint

from gas import R, ureg


def plot_process(points: dict, title: str = "Процесс", show: bool = True):
    pressure = points["p"].to("Pa").magnitude
    volume = points["V"].to("m^3").magnitude
    temperature = points["T"].to("K").magnitude

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    diagrams = (
        (volume, pressure, "V, м³", "p, Па", "p–V"),
        (temperature, pressure, "T, К", "p, Па", "p–T"),
        (temperature, volume, "T, К", "V, м³", "V–T"),
    )
    for ax, (x, y, xlabel, ylabel, subtitle) in zip(axes, diagrams):
        ax.plot(x, y, color="tab:blue", linewidth=2)
        ax.scatter(x[0], y[0], color="tab:green", label="Начало", zorder=3)
        ax.scatter(x[-1], y[-1], color="tab:red", label="Конец", zorder=3)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=subtitle)
        ax.grid(alpha=0.3)

    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    if show:
        plt.show()
    return fig, axes


def _maxwell_parameter(value, unit: str, name: str):
    try:
        quantity = ureg.Quantity(value).to(unit)
    except pint.DimensionalityError as exc:
        raise ValueError(f"Величина {name} должна иметь размерность {unit}") from exc
    if not math.isfinite(quantity.magnitude) or quantity.magnitude <= 0:
        raise ValueError(f"Величина {name} должна быть конечной и положительной")
    return quantity


def maxwell_speeds(temperature, molar_mass):
    temperature = _maxwell_parameter(temperature, "K", "температура")
    molar_mass = _maxwell_parameter(molar_mass, "kg/mol", "молярная масса")
    factor = R * temperature / molar_mass
    return (
        np.sqrt(2 * factor).to("m/s"),
        np.sqrt(8 * factor / math.pi).to("m/s"),
        np.sqrt(3 * factor).to("m/s"),
    )


def _maxwell_density(speed, temperature, molar_mass, gas_constant):
    return (
        4
        * np.pi
        * (molar_mass / (2 * np.pi * gas_constant * temperature)) ** 1.5
        * speed**2
        * np.exp(-molar_mass * speed**2 / (2 * gas_constant * temperature))
    )


def plot_maxwell_distribution(temperature, molar_mass, show: bool = True):
    temperature = _maxwell_parameter(temperature, "K", "температура")
    molar_mass = _maxwell_parameter(molar_mass, "kg/mol", "молярная масса")
    most_probable, average, rms = maxwell_speeds(temperature, molar_mass)

    temperature_si = temperature.magnitude
    molar_mass_si = molar_mass.magnitude
    gas_constant = R.to("J/(mol*K)").magnitude
    speeds = np.linspace(0.0, 4 * rms.magnitude, 1000)
    density = _maxwell_density(
        speeds, temperature_si, molar_mass_si, gas_constant
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(speeds, density, color="tab:blue", linewidth=2)
    characteristic_speeds = (
        (most_probable, "tab:green", "Наиболее вероятная"),
        (average, "tab:orange", "Средняя"),
        (rms, "tab:red", "Среднеквадратичная"),
    )
    for speed, color, label in characteristic_speeds:
        speed_si = speed.magnitude
        speed_density = _maxwell_density(
            speed_si, temperature_si, molar_mass_si, gas_constant
        )
        ax.axvline(
            speed_si,
            color=color,
            linestyle="--",
            alpha=0.8,
            label=f"{label}: {speed_si:.1f} м/с",
        )
        ax.scatter(speed_si, speed_density, color=color, zorder=3)

    molar_mass_g = molar_mass.to("g/mol").magnitude
    ax.set(
        xlabel="Модуль скорости v, м/с",
        ylabel="Плотность вероятности f(v), с/м",
        title=(
            "Распределение Максвелла по модулю скорости\n"
            f"T = {temperature_si:.1f} К, M = {molar_mass_g:.3f} г/моль"
        ),
        xlim=(0, speeds[-1]),
        ylim=(0, None),
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax
