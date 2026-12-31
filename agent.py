from __future__ import annotations

from dataclasses import dataclass, field

import pint

from agent_tools import (
    MaxwellToolResult,
    NeedsInput,
    ProcessToolResult,
    StateToolResult,
    build_maxwell,
    build_process,
    update_state,
)
from gas import GasState
from gas_input import AgentPlan, ToolCall, plan_agent_actions


@dataclass
class PendingPlan:
    needs: str
    call: ToolCall
    remaining: tuple[ToolCall, ...]


@dataclass
class AgentSession:
    current_state: GasState | None = None
    molar_mass: str | None = None
    draft: dict = field(default_factory=dict)
    pending: PendingPlan | None = None
    show_plots: bool = True

    def handle_message(self, message: str) -> str:
        try:
            if self.pending is not None:
                return self._resume(message)
            plan = plan_agent_actions(message, self._context())
            return self._accept_plan(plan)
        except (ValueError, TypeError, pint.errors.PintError) as exc:
            return f"Ошибка: {exc}"

    def _accept_plan(self, plan: AgentPlan) -> str:
        if plan.kind == "clarify":
            return plan.message or "Уточните запрос."
        repeated = [
            name
            for name in ("plot_process", "plot_maxwell")
            if sum(call.name == name for call in plan.calls) > 1
        ]
        if repeated:
            return (
                "В одном запросе можно построить только один график каждого типа. "
                "Уточните, какой именно график нужен."
            )
        ranks = {"update_state": 0, "plot_process": 1, "plot_maxwell": 2}
        calls = sorted(plan.calls, key=lambda call: ranks[call.name])
        return self._execute(calls)

    def _execute(self, calls: list[ToolCall]) -> str:
        outputs = []
        for index, call in enumerate(calls):
            try:
                result = self._dispatch(call)
            except (ValueError, TypeError, pint.errors.PintError) as exc:
                self.pending = None
                self.draft = {}
                outputs.append(f"Ошибка: {exc}")
                break

            if isinstance(result, NeedsInput):
                if result.draft:
                    self.draft = result.draft
                self.pending = PendingPlan(
                    result.kind, call, tuple(calls[index + 1 :])
                )
                outputs.append(result.question)
                break

            if isinstance(result, StateToolResult):
                self.current_state = result.state
                self.draft = {}
            elif isinstance(result, ProcessToolResult):
                self.current_state = result.final_state
            elif isinstance(result, MaxwellToolResult):
                self.molar_mass = result.molar_mass
            outputs.append(result.text)
        else:
            self.pending = None
        return "\n\n".join(outputs)

    def _dispatch(self, call: ToolCall):
        if call.name == "update_state":
            return update_state(self.current_state, self.draft, call.arguments)
        if call.name == "plot_process":
            return build_process(
                self.current_state, call.arguments, show=self.show_plots
            )
        if call.name == "plot_maxwell":
            return build_maxwell(
                self.current_state,
                self.molar_mass,
                call.arguments,
                show=self.show_plots,
            )
        raise ValueError(f"Неизвестный инструмент: {call.name}")

    def _resume(self, message: str) -> str:
        pending = self.pending
        if pending is None:
            raise ValueError("Отсутствует действие для продолжения")
        plan = plan_agent_actions(message, self._context())
        if plan.kind == "clarify":
            return plan.message or "Уточните ответ."
        if len(plan.calls) != 1:
            raise ValueError("Ожидался один ответ на уточняющий вопрос")

        expected = (
            "update_state"
            if pending.needs in {"state", "recalculate"}
            else pending.call.name
        )
        answer = plan.calls[0]
        if answer.name != expected:
            raise ValueError("Ответ не соответствует ожидаемому уточнению")

        if expected == pending.call.name:
            arguments = dict(pending.call.arguments)
            for name, value in answer.arguments.items():
                if value is not None:
                    arguments[name] = value
            resumed = ToolCall(pending.call.name, arguments)
            calls = [resumed, *pending.remaining]
        else:
            calls = [answer, pending.call, *pending.remaining]
        return self._execute(calls)

    def _context(self) -> dict:
        state = None
        if self.current_state is not None:
            state = {
                field: str(getattr(self.current_state, field))
                for field in ("p", "V", "n", "T")
            }
            state["gamma"] = self.current_state.gamma
        context = {
            "current_state": state,
            "molar_mass": self.molar_mass,
            "draft": {name: str(value) for name, value in self.draft.items()},
            "pending": None,
        }
        if self.pending is not None:
            context["pending"] = {
                "needs": self.pending.needs,
                "tool": self.pending.call.name,
                "call": self._call_context(self.pending.call),
                "remaining": [
                    self._call_context(call) for call in self.pending.remaining
                ],
            }
        return context

    @staticmethod
    def _call_context(call: ToolCall) -> dict:
        return {"name": call.name, "arguments": call.arguments}
