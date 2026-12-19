import pint

from gas import GasState
from plots import plot_process
from processes import adiabatic, isobaric, isochoric, isothermal


def read_state() -> GasState:
    print("Введите три величины с единицами; неизвестную оставьте пустой.")
    p = input("Давление p (например, 2 atm): ").strip() or None
    volume = input("Объём V (например, 5 liter): ").strip() or None
    amount = input("Количество вещества n (например, 1 mol): ").strip() or None
    temperature = input("Температура T (например, 25 celsius): ").strip() or None
    return GasState(p, volume, amount, temperature).solve()


def print_state(state: GasState) -> None:
    print(f"p = {state.p.to('Pa').magnitude:.3f} Па")
    print(f"V = {state.V.to('m^3').magnitude:.6f} м³")
    print(f"n = {state.n.to('mol').magnitude:.6f} моль")
    print(f"T = {state.T.to('K').magnitude:.3f} К")


def solve_equation() -> None:
    print("\nРешение уравнения pV = nRT")
    state = read_state()
    print("\nСостояние газа в СИ:")
    print_state(state)


def simulate_process() -> None:
    print("\nНачальное состояние газа")
    initial = read_state()
    print("\nВыберите процесс:")
    print("1 — изотермический (конечный объём)")
    print("2 — изобарный (конечная температура)")
    print("3 — изохорный (конечная температура)")
    print("4 — адиабатический (конечный объём)")
    choice = input("Процесс: ").strip()

    if choice == "1":
        final_parameter = input("Конечный объём: ").strip()
        result = isothermal(initial, final_parameter)
        title = "Изотермический процесс"
    elif choice == "2":
        final_parameter = input("Конечная температура: ").strip()
        result = isobaric(initial, final_parameter)
        title = "Изобарный процесс"
    elif choice == "3":
        final_parameter = input("Конечная температура: ").strip()
        result = isochoric(initial, final_parameter)
        title = "Изохорный процесс"
    elif choice == "4":
        final_parameter = input("Конечный объём: ").strip()
        result = adiabatic(initial, final_parameter)
        title = "Адиабатический процесс"
    else:
        raise ValueError("Неизвестный тип процесса")

    print("\nКонечное состояние в СИ:")
    print_state(result.final_state)
    print(f"A = {result.A.to('J').magnitude:.3f} Дж")
    print(f"Q = {result.Q.to('J').magnitude:.3f} Дж")
    print(f"ΔU = {result.delta_U.to('J').magnitude:.3f} Дж")
    print("Проверка первого начала: Q = ΔU + A")
    plot_process(result.points, title)


def main() -> None:
    while True:
        print("\n=== ideal_gas_lab ===")
        print("1 — решить уравнение состояния")
        print("2 — смоделировать процесс")
        print("0 — выйти")
        choice = input("Выберите режим: ").strip()
        if choice == "0":
            break
        try:
            if choice == "1":
                solve_equation()
            elif choice == "2":
                simulate_process()
            else:
                print("Неизвестный пункт меню.")
        except (ValueError, TypeError, pint.errors.PintError) as exc:
            print(f"Ошибка: {exc}")
        except (KeyboardInterrupt, EOFError):
            print()
            break


if __name__ == "__main__":
    main()
