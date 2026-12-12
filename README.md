# Population dispersal with external inflow and selection of stationary branches

HSE University · Faculty of Computer Science · 2026

This project investigates stationary solutions of a reaction–diffusion equation with cubic growth, external inflow and reflecting boundaries. We use shooting, numerical continuation and a generalised Kantorovich reduction to study symmetry breaking on a strip and a rectangle, and examine how temporary redistribution selects stationary branches.

## Materials

- [Research paper (PDF)](paper.pdf)
- [Defence presentation (PowerPoint)](presentation.pptx)
- [Source code and reproduction guide](code/README.md)
- [Reference execution log](code/reference_run.log)
- [References and reading links](references/README.md)

## Main findings

| Result | Mean release rate |
|---|---:|
| Strip pitchfork | 0.23729424 |
| Rectangle pitchfork | 0.12772443 |
| Rectangle fold under odd forcing (M = 2) | 0.11470728 |
| Rectangle pitchfork under even forcing | 0.12769922 |

The continuation paths describe stationary equilibria, not physical-time dynamics or guaranteed temporal stability. See the paper for the assumptions, numerical checks and limitations.

## Reproduction

Use Linux or WSL, Python and `g++` on PATH. From the repository root:

```bash
cd code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

After the full run, `python validate.py` checks a subset of numerical invariants. All numerical outputs and figures are generated locally; no external dataset is required. See [code/README.md](code/README.md) for the full file guide and environment details.

## AI assistance

As disclosed in the paper, ChatGPT assisted with code integration, numerical checks, figures and manuscript preparation.
