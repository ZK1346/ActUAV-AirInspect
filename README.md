# AirInspect and ActUAV

Official project repository for the AAAI-27 paper:

> **Bridging the Reachability-Completion Gap in Active UAV Vision-Language Navigation: A Benchmark and Framework**<br>
>
> arxiv:https://arxiv.org/abs/2612.22279
> 
> Lin Zhao, Xiangxian Li\*, Yang Gu, Anran Lu, Yawen Zheng, Haiyan Li, Juan Liu, Yulong Bian, Di Huang
> \*Corresponding author

> [!NOTE]
> **Release notice:** This is the initial project page. We plan to release the full **AirInspect** benchmark—including task annotations, evaluation scripts, and environment setup details—and the **ActUAV** codebase before the paper's official publication.

## Overview

Most UAV vision-language navigation benchmarks evaluate whether an agent reaches a destination. They do not fully measure whether it can acquire task-valid visual evidence. We refer to this difference between reaching a target and completing an inspection as the **reachability-completion gap**.

- **AirInspect** is a simulated urban inspection benchmark built around a **Landmark–Target–Evidence (L–T–E)** protocol. It supports separate evaluation of semantic navigation, terminal viewpoint refinement, and evidence acquisition.
- **ActUAV** is a hierarchical active-perception framework for this task. It separates long-range semantic navigation from near-field viewpoint refinement through event-triggered Vision–Language Intervention (VLI) and Spatial-Quality Gating (SG).

## AirInspect Benchmark

- **800 inspection tasks** across three simulated urban environments built with Unreal Engine 4 and AirSim.
- **Three difficulty dimensions:** starting visibility ($V$), evidence clarity ($C$), and semantic reasoning ($R$), forming eight diagnostic partitions.

<!-- Figure 2 placeholder. Replace this note with:
![AirInspect Benchmark Overview](assets/figures/figure2.png)
-->
> **Figure 2 placeholder** — AirInspect benchmark overview. Add the figure at `assets/figures/figure2.png`.

## ActUAV Framework

ActUAV organizes UAV inspection into three stages:

1. **Phase P — Semantic Anchoring:** parses a natural-language instruction into a Landmark–Target–Evidence triplet.
2. **Phases L–T — Semantic Navigation:** combines open-vocabulary visual tracking and image-based visual servoing with event-triggered VLM recovery.
3. **Phase E — Evidence Viewpoint Refinement:** applies bounded target-scale and horizontal-centering rules, followed by hover settling before evidence capture.

<!-- Figure 3 placeholder. Replace this note with:
![ActUAV Framework Overview](assets/figures/figure3.png)
-->
> **Figure 3 placeholder** — ActUAV framework overview. Add the figure at `assets/figures/figure3.png`.

## Release Roadmap

- [x] Initial project overview
- [ ] ActUAV reference code and configuration templates
- [ ] AirInspect task annotations and simulation environment resources
- [ ] AirSim / Unreal Engine 4 setup and evaluation guide

## Citation

Citation details will be added when the paper's publication information is final.
