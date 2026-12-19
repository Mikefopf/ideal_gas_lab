import matplotlib.pyplot as plt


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
