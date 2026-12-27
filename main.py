import pint

from gas import GasState
from gas_input import (
    parse_gas_parameters,
    parse_gas_properties,
    parse_process_parameter,
)
from plots import maxwell_speeds, plot_maxwell_distribution, plot_process
from processes import adiabatic, isobaric, isochoric, isothermal


def read_state() -> GasState:
    print("Опишите газ в свободной форме, указав любые три величины: p, V, n, T.")
    print("Например: давление 2 атм, объём 5 л, количество вещества 1 моль.")
    description = input("Параметры газа: ")
    parameters = parse_gas_parameters(description)
    return GasState(**parameters).solve()


def print_state(state: GasState) -> None:
    print(f"p = {state.p.to_compact():.3f~P}")
    print(f"V = {state.V.to('L').to_compact():.6f~P}")
    print(f"n = {state.n.to_compact():.6f~P}")
    print(f"T = {state.T.to_compact():.3f~P}")


def solve_equation() -> GasState:
    print("\nРешение уравнения pV = nRT")
    state = read_state()
    print("\nСостояние газа:")
    print_state(state)
    return state


def simulate_process(last_state: GasState | None = None) -> None:
    print("\nНачальное состояние газа")
    if last_state is None:
        initial = read_state()
    else:
        print("Последнее успешно рассчитанное состояние из режима 1:")
        print_state(last_state)
        print("1 — использовать это состояние")
        print("2 — задать новые параметры")
        source = input("Начальные параметры: ").strip()
        if source == "1":
            initial = last_state
        elif source == "2":
            initial = read_state()
        else:
            raise ValueError("Неизвестный источник начальных параметров")

    print("\nВыберите процесс:")
    print("1 — изотермический (конечный объём)")
    print("2 — изобарный (конечная температура)")
    print("3 — изохорный (конечная температура)")
    print("4 — адиабатический (конечный объём)")
    choice = input("Процесс: ").strip()

    if choice == "1":
        description = input("Опишите конечный объём в свободной форме: ")
        final_parameter = parse_process_parameter(description, "V")
        result = isothermal(initial, final_parameter)
        title = "Изотермический процесс"
    elif choice == "2":
        description = input("Опишите конечную температуру в свободной форме: ")
        final_parameter = parse_process_parameter(description, "T")
        result = isobaric(initial, final_parameter)
        title = "Изобарный процесс"
    elif choice == "3":
        description = input("Опишите конечную температуру в свободной форме: ")
        final_parameter = parse_process_parameter(description, "T")
        result = isochoric(initial, final_parameter)
        title = "Изохорный процесс"
    elif choice == "4":
        description = input("Опишите конечный объём в свободной форме: ")
        final_parameter = parse_process_parameter(description, "V")
        result = adiabatic(initial, final_parameter)
        title = "Адиабатический процесс"
    else:
        raise ValueError("Неизвестный тип процесса")

    print("\nКонечное состояние газа:")
    print_state(result.final_state)
    print(f"A = {result.A.to('J').magnitude:.3f} Дж")
    print(f"Q = {result.Q.to('J').magnitude:.3f} Дж")
    print(f"ΔU = {result.delta_U.to('J').magnitude:.3f} Дж")
    print("Проверка первого начала: Q = ΔU + A")
    plot_process(result.points, title)


def show_maxwell_distribution(last_state: GasState | None = None) -> None:
    print("\nРаспределение Максвелла по модулю скорости")
    print("\nНачальное состояние газа")
    if last_state is None:
        state = read_state()
    else:
        print("Последнее успешно рассчитанное состояние из режима 1:")
        print_state(last_state)
        print("1 — использовать это состояние")
        print("2 — задать новые параметры")
        source = input("Начальные параметры: ").strip()
        if source == "1":
            state = last_state
        elif source == "2":
            state = read_state()
        else:
            raise ValueError("Неизвестный источник начальных параметров")

    description = input(
        "Введите название газа или молярную массу; при желании укажите gamma: "
    )
    properties = parse_gas_properties(description)
    if properties.gamma is not None:
        state.gamma = properties.gamma
    most_probable, average, rms = maxwell_speeds(state.T, properties.molar_mass)
    print("\nХарактерные скорости:")
    print(f"Наиболее вероятная: {most_probable.magnitude:.3f} м/с")
    print(f"Средняя: {average.magnitude:.3f} м/с")
    print(f"Среднеквадратичная: {rms.magnitude:.3f} м/с")
    plot_maxwell_distribution(state.T, properties.molar_mass)


def main() -> None:
    last_state = None
    while True:
        print("\n=== ideal_gas_lab ===")
        print("1 — решить уравнение состояния")
        print("2 — смоделировать процесс")
        print("3 — построить распределение Максвелла")
        print("0 — выйти")
        choice = input("Выберите режим: ").strip()
        if choice == "0":
            break
        try:
            if choice == "1":
                last_state = solve_equation()
            elif choice == "2":
                simulate_process(last_state)
            elif choice == "3":
                show_maxwell_distribution(last_state)
            else:
                print("Неизвестный пункт меню.")
        except (ValueError, TypeError, pint.errors.PintError) as exc:
            print(f"Ошибка: {exc}")
        except (KeyboardInterrupt, EOFError):
            print()
            break


if __name__ == "__main__":
    main()
