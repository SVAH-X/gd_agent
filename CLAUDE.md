# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**gd_agent** is a research project implementing a Model-Based Reinforcement Learning (MBRL) agent using DreamerV3 to autonomously play Geometry Dash. It uses a dual-system architecture:

- **Body (Windows)**: Game execution, screen capture (DXCam), and memory reading (Pymem)
- **Brain (WSL/Linux)**: JAX-based DreamerV3 training with socket bridge to Windows

The pipeline is offline-to-online: bootstraps with expert demonstrations, then fine-tunes through online interaction.

## Key Commands

### Data Collection (Windows)
```bash
python recorder.py          # Record expert demonstrations (60 FPS video + 2000 Hz input)
```

### Data Processing
```bash
python reconstruct.py       # Convert raw recordings to .npz with reconstructed actions
python preprocess.py        # Convert .npz to .npy (128x128, BGR→RGB)
```

### Training
```bash
# Terminal 1 (Windows): Start environment server
python windows_body.py

# Terminal 2 (WSL): Run DreamerV3 training
python train_dreamer.py

# Optional: Train Inverse Dynamics Model (PyTorch)
python train_idm.py
```

### Testing & Utilities
```bash
python test_env.py          # Manual environment test (SPACE to toggle action)
python view_data.py         # Interactive episode viewer
python check_fps.py         # Analyze recording frame rate
```

## Architecture

### Cross-Platform Communication
`windows_body.py` serves the environment on port 5000. `wsl_proxy_env.py` connects from WSL to receive observations and send actions. This split is necessary because JAX/CUDA training works best on Linux while the game runs on Windows.

### Environment Classes
- `env.py` → `GeometryDashEnv`: Full environment with screen capture, memory reading, rewards
- `env_mem.py` → `GeometryDashMemEnv`: Lightweight memory/audio-only variant for recorders

### Data Flow
```
recorder.py → demos_v1_trimmed/ (.npz raw)
            ↓
reconstruct.py → dataset_v1_final/ (.npz with actions)
            ↓
preprocess.py → dataset_v1_fast/ (.npy 128x128 RGB)
            ↓
train_dreamer.py/train_idm.py
```

### Memory Reading (Geometry Dash v2.2)
Pointer chain starts at base `0x6A4E68` with offsets `[0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]`. From X position, relative offsets provide Y (`-0x9F0`), death flag (`-0xd0`), win flag (`-0x66`), and input state (`-0x107`). These may need updating for different game versions.

### Reward Structure
- Forward progress: `delta_x * 0.1` (clamped 0-100 pixels)
- Living reward: `+0.01`
- Death penalty: `-100.0`
- Win bonus: `+1000.0`

## Dependencies

**Windows** (requirements-windows.txt): dxcam, pymem, keyboard, gymnasium, opencv-python, numpy, pyaudiowpatch, pydirectinput

**WSL** (requirements-wsl.txt): numpy, jax, jaxlib, dreamerv3, embodied

## Data Formats

**NPZ** (compressed episodes):
- `images`: (N, H, W, 3) BGR uint8
- `actions`: (N,) binary
- `states`: (N, 3) [x, y, timestamp] float32

**NPY** (preprocessed):
- `*_imgs.npy`: (N, 128, 128, 3) RGB uint8
- `*_acts.npy`: (N,) binary uint8

## Important Notes

- This is experimental research code (v0.1 alpha)
- The Windows-WSL socket bridge adds latency; ensure both processes are running before training
- Action reconstruction uses hybrid velocity/acceleration detection in `reconstruct.py`
- Large datasets (30GB+) are stored in gitignored `dataset_*` and `demos_*` directories
