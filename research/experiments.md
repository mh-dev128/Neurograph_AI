# Experiments

Each entry should record the command, seed, configuration and output file.

| Experiment | Command | Output |
|---|---|---|
| Control forecasting comparison | `python scripts/run_experiment.py --ticker AAPL --synthetic --deep` | `results/AAPL_synthetic.json` |
| Feature ablation on the control universe | `python scripts/run_ablation.py --target AAPL --synthetic` | `results/ablation_AAPL_synthetic.json` |

Real-data experiments follow the same commands without `--synthetic`, after `scripts/download_data.py`.
