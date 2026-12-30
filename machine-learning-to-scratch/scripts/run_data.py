"""Draw one figure per generated dataset and write them to ``reports/data/figures/``."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.config import REPORTS_DIR
from mllab.datasets.plots import FIGURES, contact_sheet, draw
from mllab.plots import apply_style


def main() -> None:
    apply_style()
    output = REPORTS_DIR / "data" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        figure = draw(name)
        figure.savefig(output / f"{name}.png")
        plt.close(figure)
    overview = contact_sheet(["housing", "habitats", "bikes", "deliveries", "inspection", "digits"])
    overview.savefig(REPORTS_DIR / "data" / "overview.png")
    plt.close(overview)
    print(f"Wrote {len(FIGURES)} dataset figures to {output}")


if __name__ == "__main__":
    main()
