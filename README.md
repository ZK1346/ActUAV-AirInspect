# ActUAV and AirInspect

[![Project](https://img.shields.io/badge/Project-ActUAV--AirInspect-blue)](https://github.com/ZK1346/ActUAV-AirInspect)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This initial code release focuses on **ActUAV**, the reference method for the AirInspect benchmark described in *Bridging the Reachability-Completion Gap in Active UAV Vision-Language Navigation: A Benchmark and Framework*.

> **Release status:** AirInspect data is distributed separately. This branch contains ActUAV code and a mission configuration template; baseline implementations are being prepared separately. The AirSim, Unreal Engine, and WSL2 setup guide and a clean-machine end-to-end run are still pending.

## Method overview

ActUAV follows a Landmark–Target–Evidence (L–T–E) task protocol. AirInspect contains 800 tasks across three simulated urban scenes, with starting visibility (V), evidence clarity (C), and semantic reasoning (R) difficulty labels. A separate 96-image set was human-verified for evidence assessment.

- **Phase P** uses Qwen-Turbo to parse the natural-language instruction into landmark, target, and evidence fields.
- **Phases L–T** use YOLO-World detection and image-based visual servoing for navigation, with event-triggered Qwen-VL-Plus recovery.
- **Phase E** adjusts the viewpoint using target scale and horizontal centering checks. The `g_clear_enable` option controls a timed hover-and-settle step; the current implementation does not use an independent sliding-window image-stability gate.

The online terminal judge defaults to Qwen-VL-Plus. API credentials must be supplied through environment variables or a local mission configuration.

## Repository layout

```text
api/                         AirSim API wrapper
config/
  mission_config.example.json Mission and sensor configuration template
  semantic_mapping.yaml       Public semantic mapping
experiments/
  run_actuav.py               ActUAV batch entry point
  eval_slice.py               Task-list slicing helper
  preprocess_dataset.py       Dataset coordinate conversion helpers
modules/                      LLM, perception, control, planning, avoidance
perception/                   Target/evidence transition gates
scheduler/                    L–T–E state machine
utils/                        Runtime configuration, logging, and geometry helpers
```

The coordinate offset and start-height adjustment used by the current dataset are defined in `experiments/preprocess_dataset.py`. Recalibrate them when changing the Unreal scene or dataset coordinate frame.

## Installation and configuration

`requirements.txt` is an initial dependency inventory. Exact Python, CUDA/PyTorch, AirSim, Unreal Engine, and WSL2 versions will be documented after the environment is validated.

Create a local config copy and set credentials in the current shell. `.env.example` is a reference template; the scripts do not automatically load `.env`.

```bash
cp config/mission_config.example.json mission_config.json
export DASHSCOPE_API_KEY="your_api_key"
export QWEN_LLM_API_KEY="your_api_key"
export VLM_MODEL="qwen-vl-plus"
export AIRSIM_IP="127.0.0.1"
```

`DASHSCOPE_API_KEY` is used by the VLM client. `QWEN_LLM_API_KEY` is used by the Phase P text parser. `AIRSIM_IP` should point to the simulator host. Fill in scene-specific camera, sensor, and avoidance settings in the local config as needed. Do not commit `.env` or `mission_config.json`.

## Running ActUAV

After installing the simulator environment, obtaining the separate dataset archive, and reviewing the scene-specific config:

```bash
python experiments/run_actuav.py \
  --dataset <path-to-AirInspect-dataset> \
  --config mission_config.json \
  --output-dir results/ActUAV \
  --reach-m 20
```

This command documents the current entry point; it has not yet been validated on a clean machine. The AirSim/Unreal Engine build, scene assets, AirSim settings, and Windows-to-WSL2 connectivity will be documented in a later setup guide.

## Dataset

The dataset archive is maintained separately and is not included in this code repository. Dataset download, schema, extraction layout, and evaluation instructions will be documented with the data release.

## Citation

```bibtex
@inproceedings{zhao2027airinspect,
  title     = {Bridging the Reachability-Completion Gap in Active UAV Vision-Language Navigation: A Benchmark and Framework},
  author    = {Zhao, Lin and Li, Xiangxian and Gu, Yang and Lu, Anran and Zheng, Yawen and Li, Haiyan and Liu, Juan and Bian, Yulong and Huang, Di},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code in this repository is released under the MIT License. Dataset files, simulator binaries, Unreal Engine assets, and third-party model weights are distributed separately and are not covered by this code license.
