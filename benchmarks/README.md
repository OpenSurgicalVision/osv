# Benchmarks & Leaderboard

This directory contains benchmark datasets, evaluation harnesses, and baseline golden metrics.

- [`llm_scene_v1/`](llm_scene_v1/README.md): can a language model write a surgery simulator? Every model gets the same folder and one line.
  Its rounds, results and rules are in that folder, not in the leaderboard below.

## Submitting to the Leaderboard
To submit your model predictions:
1. Follow the data split protocol (patient-level test splits).
2. Generate prediction masks/outputs according to the standardized format.
3. Open a Pull Request with your predictions under `benchmarks/submissions/<your_team>/`.
