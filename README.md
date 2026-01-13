# gd_agent (v0.1 alpha)

WARNING: RESEARCH PREVIEW (WORK IN PROGRESS)
This repository contains experimental build-up code (v0.1) and is under active
development. It has not been fully tested.

## Overview
gd_agent is an experimental research project exploring Model-Based
Reinforcement Learning (MBRL) in high-frequency, deterministic physics
environments.

Specifically, it implements a DreamerV3 agent that can navigate Geometry Dash
levels autonomously. The project investigates how world models can learn
complex physics dynamics (gravity, momentum, and discrete state switching)
from offline demonstrations and then fine-tune via online interaction.

## Disclaimer
This tool is strictly for educational and AI research purposes only. It is
designed to study the capabilities of JAX-based world models in 60Hz
twitch-reaction environments. It is NOT intended for use as a cheat,
verification tool, or for any competitive play.

## Key Features
- World Model Backbone: DreamerV3 adapted for a 2D physics domain.
- Offline-to-Online Pipeline: Bootstraps with expert demonstrations to avoid
  cold-start exploration.
- Hybrid Input Monitoring: High-frequency recorder captures input with
  sub-millisecond precision for action labeling.
- Dual-System Architecture:
  - Body (Windows): Game execution, capture (dxcam), memory read (pymem).
  - Brain (WSL/Linux): JAX training loop with low-latency socket bridge.

## Project Structure
- `env.py`: Gymnasium environment with memory state, rewards, and screen capture.
- `env_mem.py`: Lightweight memory/audio-only environment used by recorders.
- `train_dreamer.py`: Main DreamerV3 training entry point (JAX).
- `train_idm.py`: IDM training from preprocessed image/action pairs (PyTorch).
- `recorder.py`: High-frequency data collection for expert demonstrations.
- `windows_body.py`: Windows host server that exposes the environment.
- `wsl_proxy_env.py`: WSL proxy environment that talks to the Windows host.
- `legacy/`, `legacy2/`, `legacy3/`: Archived experiments and older pipelines.

## Prerequisites
This project uses a split setup (Windows host + WSL/Linux training).

### Windows Host (Body)
- Python 3.10+
- Geometry Dash (windowed mode recommended)
- Dependencies: see `requirements-windows.txt`

### WSL / Linux (Brain)
- Python 3.10+
- CUDA-capable GPU recommended (RTX 30/40 series)
- Dependencies: see `requirements-wsl.txt`
- JAX/JAXLIB must match your CUDA version (use official install instructions)

## Getting Started (Experimental)
Note: This is a v0.1 build. Expect bugs and instability.

1) Collect data (optional, for pretraining)
```bash
python recorder.py
```
This generates `.npz` files in `dataset_v1_final/`.

2) Start the environment server (Windows)
```bash
python windows_body.py
```

3) Start training (WSL)
```bash
python train_dreamer.py
```
The agent ingests offline data (if available) and then begins online
interaction.

Optional: Train the IDM with PyTorch
```bash
python train_idm.py
```

## Data and Artifacts
Large data and logs are intentionally ignored by git:
`dataset_*`, `demos_*`, `checkpoints/`, `logdir/`, `temp/`, and `test_runs/`.

## Roadmap
- [ ] v0.1: Basic offline-to-online pipeline implementation.
- [ ] v0.2: Stability improvements for the socket bridge.
- [ ] v0.3: Action repeat = 1 for higher temporal precision.
- [ ] v0.4: Adaptive replay buffer for better sample efficiency.

## Contributing
This project is in a build-up phase. Issues, suggestions, and discussions about
MBRL architectures are welcome.

## License
MIT License

Created for AI Research | 2026
