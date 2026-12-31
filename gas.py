from __future__ import annotations

import math
from numbers import Real

import pint


ureg = pint.UnitRegistry()
R = ureg.Quantity("molar_gas_constant")

_GAS_GAMMAS = {
    "аргон": 5 / 3,
    "воздух": 1.4,
    "водород": 1.4,
    "гелий": 5 / 3,
    "кислород": 1.4,
    "криптон": 5 / 3,
    "ксенон": 5 / 3,
    "неон": 5 / 3,
    "азот": 1.4,
    "air": 1.4,
    "argon": 5 / 3,
    "helium": 5 / 3,
    "hydrogen": 1.4,
    "krypton": 5 / 3,
    "neon": 5 / 3,
    "nitrogen": 1.4,
    "oxygen": 1.4,
    "xenon": 5 / 3,
}


def gamma_for_gas(gas_name: str | None) -> float | None:
    if gas_name is None:
        return None
    return _GAS_GAMMAS.get(gas_name.strip().casefold())


class GasState:
    def __init__(
        self,
        p=None,
        V=None,
        n=None,
        T=None,
        gamma=None,
        gas_name=None,
        molar_mass=None,
    ):
        self.p = self._to_si(p, "Pa", "p")
        self.V = self._to_si(V, "m^3", "V")
        self.n = self._to_si(n, "mol", "n")
        self.T = self._to_si(T, "K", "T")
        self.gas_name = self._validate_gas_name(gas_name)
        self.molar_mass = self._to_si(molar_mass, "kg/mol", "molar_mass")
        if gamma is None:
            gamma = gamma_for_gas(self.gas_name) or 1.4
        self.gamma = self._validate_gamma(gamma)

    @staticmethod
    def _validate_gas_name(value) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Название газа должно быть непустой строкой")
        return value.strip()

    @staticmethod
    def _validate_gamma(value) -> float:
        if not isinstance(value, Real):
            raise ValueError("Величина gamma должна быть вещественным числом")
        value = float(value)
        if not math.isfinite(value) or value <= 1:
            raise ValueError("Величина gamma должна быть конечной и больше 1")
        return value

    @staticmethod
    def _to_si(value, unit: str, name: str):
        if value is None:
            return None
        try:
            quantity = ureg.Quantity(value).to(unit)
        except pint.DimensionalityError as exc:
            raise ValueError(f"Величина {name} должна иметь размерность {unit}") from exc
        if not math.isfinite(quantity.magnitude) or quantity.magnitude <= 0:
            raise ValueError(f"Величина {name} должна быть конечной и положительной")
        return quantity

    def solve(self, *, p=None, V=None, n=None, T=None) -> GasState:
        if p is not None:
            self.p = self._to_si(p, "Pa", "p")
        if V is not None:
            self.V = self._to_si(V, "m^3", "V")
        if n is not None:
            self.n = self._to_si(n, "mol", "n")
        if T is not None:
            self.T = self._to_si(T, "K", "T")

        known = sum(value is not None for value in (self.p, self.V, self.n, self.T))
        if known == 4:
            self._validate()
            return self
        if known != 3:
            raise ValueError("Укажите ровно три величины: p, V, n, T")

        if self.p is None:
            self.p = (self.n * R * self.T / self.V).to("Pa")
        elif self.V is None:
            self.V = (self.n * R * self.T / self.p).to("m^3")
        elif self.n is None:
            self.n = (self.p * self.V / (R * self.T)).to("mol")
        else:
            self.T = (self.p * self.V / (self.n * R)).to("K")
        return self

    def _validate(self) -> None:
        ratio = (self.p * self.V / (self.n * R * self.T)).to("dimensionless")
        if not math.isclose(ratio.magnitude, 1.0, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("Величины не удовлетворяют уравнению pV = nRT")

    def __repr__(self) -> str:
        return f"GasState(p={self.p}, V={self.V}, n={self.n}, T={self.T})"
