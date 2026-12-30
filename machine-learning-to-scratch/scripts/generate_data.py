"""Regenerate every bundled dataset in ``data/``. No downloads are involved."""

from mllab.config import DATA_DIR
from mllab.datasets import (
    bikes,
    churn,
    co2,
    digits,
    fruits,
    groups,
    habitats,
    housing,
    inspection,
    latent,
    loans,
    machines,
    messages,
    sensors,
)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    housing.generate_data().to_csv(housing.DATA_PATH, index=False)
    observations, truth = co2.generate_data()
    observations.to_csv(DATA_DIR / "synthetic_co2.csv", index=False)
    truth.to_csv(DATA_DIR / "co2_generator_truth.csv", index=False)
    sensors.generate_data().to_csv(sensors.DATA_PATH, index=False)
    churn.generate_data().to_csv(churn.DATA_PATH, index=False)
    habitats.generate_data().to_csv(habitats.DATA_PATH, index=False)
    messages.generate_data().to_csv(messages.DATA_PATH, index=False)
    inspection.generate_data().to_csv(inspection.DATA_PATH, index=False)
    loans.generate_data().to_csv(loans.DATA_PATH, index=False)
    bikes.generate_data().to_csv(bikes.DATA_PATH, index=False)
    machines.generate_data().to_csv(machines.DATA_PATH, index=False)
    for name, generate in (groups.GENERATORS | latent.GENERATORS).items():
        generate().to_csv(DATA_DIR / f"synthetic_{name}.csv", index=False)
    for module in (fruits, digits):
        module.generate_data().to_csv(module.DATA_PATH, index=False)
    print(f"Wrote the synthetic datasets to {DATA_DIR}")


if __name__ == "__main__":
    main()
