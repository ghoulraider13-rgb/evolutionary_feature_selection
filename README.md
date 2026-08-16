# Evolutionary Feature Selector

A genetic-algorithm-driven feature selection pipeline that evolves compact, high-accuracy feature subsets for scikit-learn classifiers — demonstrated on the breast cancer dataset where it **cuts features by 50 % while raising accuracy from 97 % to 99 %**.

## Results

| Trial | Generations | Features Used | Accuracy |
|-------|-------------|---------------|----------|
| Baseline | 0 | 30 / 30 | 97.08 % |
| Midpoint | 5 | ~15 / 30 | 98.83 % |
| Apex | 15 | ~15 / 30 | 99.42 % |

> The genetic algorithm retains only the most informative features, reducing model complexity and improving generalisation.

## Repository Structure

```
.
├── main.py            # Entry point — runs the 3-trial experiment
├── ga_engine.py       # Core GA: population init, selection, crossover, mutation
├── fitness.py         # Dataset loading & fitness evaluation
├── requirements.txt   # Python dependencies
├── requirements-dev.txt  # Test dependencies
├── tests/             # Unit test suite (pytest)
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the experiment

```bash
python main.py
```

You will see output for each trial followed by a final evolution report.

## How It Works

1. **Baseline** — A `RandomForestClassifier` is trained on all 30 features to establish a performance floor.
2. **Genetic Algorithm** — A population of 20 binary chromosomes (one bit per feature) is evolved through selection, single-point crossover, and bit-flip mutation (rate = 0.1).
3. **Midpoint check** (Gen 5) — Progress is logged after 5 generations.
4. **Apex check** (Gen 15) — The same population is evolved for 10 more generations and the best chromosome is reported.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                                    # run the suite
pytest --cov=. --cov-report=term-missing  # with coverage
```

The suite stubs the dataset and the GA where possible, so it runs in a few
seconds and covers `fitness.py`, `ga_engine.py`, and `main.py`.

## License

MIT
