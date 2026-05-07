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
