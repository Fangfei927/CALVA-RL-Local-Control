# CERN AI for GW Tutorial — Deep Loop Shaping

Tutorial materials for reinforcement learning control of gravitational-wave detectors.

---

## Contents

- `tutorial_train_rl_controller.py` — main RL training script  
- `SimulationASC/` — digital twin script and wrapped environment
- `custom_networks/` — policy architectures (Spongebob, Squidward)  
- `classical/` — classical control examples  
- `rl_playground.ipynb` — toy RL examples  
- `virgo_training_dashboard.ipynb` — training diagnostics  
- `presentations/` — slides  

---

## Setup

### Main environment (Lightsaber / ASC)

```bash
conda env create -f lightsaber_rl_clean_environment.yml
conda activate lightsaber_rl_clean
python tutorial_train_rl_controller.py
```

Outputs (ASD plots, actions, reward diagnostics) are saved in:

```
results/tutorial_run/
```

---

### RL playground (toy RL examples)

```bash
conda create -n rl_toy python=3.9 -y
conda activate rl_toy
pip install -r rl_playground_requirements.txt
```

Then open:

```bash
jupyter lab rl_playground.ipynb
```

---

## Notes

- The main environment contains the full physics-based simulation.
- The RL playground is separate to avoid dependency conflicts.

## Citation

If you use this tutorial, please cite it (see `CITATION.cff` or the
"Cite this repository" button).

Method: J. Buchli, B. Tracey, T. Andric, *et al.*,
*Improving cosmological reach of a gravitational wave observatory using Deep Loop Shaping*,
Science **389**, 1012–1015 (2025).
[doi:10.1126/science.adw1291](https://doi.org/10.1126/science.adw1291)
