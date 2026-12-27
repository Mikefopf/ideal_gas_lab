from __future__ import annotations

import math
from numbers import Real

import pint


ureg = pint.UnitRegistry()
R = ureg.Quantity("molar_gas_constant")


class GasState:
    def __init__(self, p=None, V=None, n=None, T=None, gamma=1.4):
        self.p = self._to_si(p, "Pa", "p")
        self.V = self._to_si(V, "m^3", "V")
        self.n = self._to_si(n, "mol", "n")
        self.T = self._to_si(T, "K", "T")
        self.gamma = self._validate_gamma(gamma)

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
