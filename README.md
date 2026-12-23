# ATLAS: Autonomous Traffic Learning and Adaptation System

Cooperative multi-agent reinforcement learning for traffic signal control on a heterogeneous Mumbai arterial corridor, simulated in SUMO and controlled through TraCI.

> Paper accepted at the 11th International Conference on Data Management, Analytics & Innovation (ICDMAI 2027), CHRIST University, Bengaluru, 15–17 January 2027.

## Overview

ATLAS controls 5 signalised junctions in a star layout: a central hub (J0) connected to four peripheral junctions. Traffic is mixed (cars, bikes, auto-rickshaws, buses, trucks and ambulances). The project compares four control strategies of increasing sophistication.

| Stage | Controller | Description |
|---|---|---|
| 1 | Fixed-time | Predefined signal programs (baseline) |
| 2 | Rule-based | Adapts phases to observed traffic |
| 3 | Independent Q-learning | One learner per junction |
| 4 | QMIX | Cooperative agents trained with a centralised mixing network |

In Stage 4, each agent chooses to **hold**, **extend** or **switch** its phase. Its observation includes phase-aware features (green-lane queue, red-lane queue and time in phase).

## Results

| Metric | Fixed-Time | Rule-Based | Indep. Q-Learning | QMIX |
|---|---|---|---|---|
| Avg waiting time (s) | 46.48 | 39.58 | 41.14 | **36.46** |
| Avg queue length (veh) | 59.28 | 53.08 | **50.51** | 50.90 |
| Avg travel time (s) | 130.95 | 122.25 | 126.37 | **121.09** |
| Throughput (veh) | 140.5 | 150.0 | **153.9** | 151.0 |
| Avg speed (m/s) | 6.49 | 6.81 | **7.04** | **7.04** |
| Fuel consumption (SUMO output) | 29.02M | 28.81M | 28.67M | **28.35M** |

Compared with fixed-time control, QMIX reduces waiting time by 21.6%, queue length by 14.1% and travel time by 7.5%, and raises throughput by 7.5%. Independent Q-learning remains slightly ahead on queue length and throughput.

## Project structure

```
agents/               Q-network, mixing network, replay buffer, Stage 3 agent
simulations/          Environment wrappers
sumo_map/network/     Road network and vehicle routes
sumo_map/adaptive/    SUMO config and the control script for each stage
utils/                Metric helpers
```

## Getting started

**Requirements:** Python 3, [SUMO](https://eclipse.dev/sumo/) with the `SUMO_HOME` environment variable set, and the packages in `requirements.txt`. The scripts currently call `sumo.exe`, so they expect Windows.

```bash
git clone https://github.com/HetDedhia21/ATLAS.git
cd ATLAS
pip install -r requirements.txt

python sumo_map/adaptive/traci_control_stage1.py   # fixed-time
python sumo_map/adaptive/traci_control_stage2.py   # rule-based
python sumo_map/adaptive/traci_control_stage3.py   # independent Q-learning
python sumo_map/adaptive/traci_control_stage4.py   # QMIX
```

## Team

- Het Dedhia
- Sakshi Gund
- Tanish Gupta

**Guide:** Dr. Sheetal Jagtap

K J Somaiya Institute of Technology, Mumbai
