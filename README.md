# GazeSafe

[GazeSafe](https://uark-aicv.github.io/GazeSafe/) studies how robots use a worker’s gaze to decide when and where to support a heavy load.

## Demonstrations

Download **7,000 simulated demonstrations** in LeRobot v3.0, with 1,000 per workspace.

| Download | Generator task | Arms | Cameras | Steps |
|---|---|---:|---:|---:|
| [Cabinet Doors](https://huggingface.co/datasets/phamtrongthang/GazeSafe-cabinetdoors) | `cabinetdoors` | 2 | 4 | 140,000 |
| [Ceiling Panel](https://huggingface.co/datasets/phamtrongthang/GazeSafe-ceilingpanel) | `ceilingpanel` | 2 | 4 | 95,000 |
| [Under-Car 1-Pin](https://huggingface.co/datasets/phamtrongthang/GazeSafe-undercar-1pin) | `undercar_1pin` | 2 | 4 | 95,000 |
| [Glass Rack](https://huggingface.co/datasets/phamtrongthang/GazeSafe-glassrack) | `glassrack` | 2 | 4 | 200,000 |
| [Under-Car Multi-Bolt](https://huggingface.co/datasets/phamtrongthang/GazeSafe-undercar-multibolt) | `undercar_multibolt` | 2 | 4 | 140,000 |
| [Wide Shield (3-Arm)](https://huggingface.co/datasets/phamtrongthang/GazeSafe-wideshield-3arm) | `wideshield_3arm` | 3 | 5 | 130,000 |
| [Under-Car (4-Arm)](https://huggingface.co/datasets/phamtrongthang/GazeSafe-undercar-4arm) | `undercar_4arm` | 4 | 6 | 122,000 |

## Generate locally

After [setup](generation/SETUP.md), choose a task from the table.

```bash
.venv/bin/python generate.py --task cabinetdoors --episodes 1000
```
