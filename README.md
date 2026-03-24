# LongCat-Flash-Prover

An open-source implementation of [LongCat-Flash-Prover: Advancing Native Formal Reasoning via Agentic Tool-Integrated Reinforcement Learning](https://arxiv.org/abs/2603.21065) (Meituan LongCat Team, 2026).

This repository provides a modular, research-grade implementation of all core algorithms and pipelines described in the paper, including the novel **HisPO** reinforcement learning algorithm, **Hybrid-Experts Iteration Framework**, and **AST-based Legality Detection** for reward hacking prevention.

## Architecture

```
longcat-flash-prover/
├── configs/default.yaml              # Hyperparameters
├── scripts/
│   ├── train.py                      # Training entry point
│   └── evaluate.py                   # Evaluation (Pass@k)
├── src/longcat_flash_prover/
│   ├── config.py                     # Configuration dataclasses
│   ├── models/
│   │   ├── moe.py                    # MoE Transformer (RoPE, GQA, TopK Router, SwiGLU)
│   │   └── experts.py                # NativeFormalExpert (AF / Sketcher / Prover)
│   ├── hispo/
│   │   └── policy_optimization.py    # HisPO algorithm (Eq 8-9)
│   ├── verification/
│   │   ├── lean4_client.py           # Lean4 Server client (V_syn)
│   │   ├── semantic.py               # LLM-as-judge consistency (V_con)
│   │   └── legality.py              # AST legality detection (V_leg)
│   ├── pipeline/
│   │   ├── auto_formalization.py     # Auto-Formalization pipeline
│   │   ├── sketching.py              # Lemma-style Sketching pipeline
│   │   ├── proving.py                # Whole-Proof & Sketch-Proof pipeline
│   │   └── hybrid_iteration.py       # Hybrid-Experts Iteration Framework
│   ├── data/
│   │   ├── synthesis.py              # Trajectory synthesis & curation
│   │   ├── difficulty.py             # Difficulty estimation (Eq 7)
│   │   └── sampling.py              # Diversity sampling
│   └── training/
│       ├── sft.py                    # Supervised Fine-Tuning
│       ├── cold_start.py             # Cold-Start phase
│       ├── iteration.py              # Iteration phase (SFT + HisPO RL)
│       └── trainer.py                # Full training pipeline
└── tests/
    ├── test_hispo.py                 # HisPO, Pass@k, difficulty, sampling tests
    └── test_verification.py          # Legality detection, Lean4 lexer tests
```

## Key Components

### HisPO (Hierarchical Importance Sampling Policy Optimization)

The core RL algorithm that stabilizes MoE model training for long-horizon agentic tasks. It addresses train-inference discrepancy by decomposing the importance sampling ratio (Eq 8):

```
r_{i,t}(θ) = r^{dis}_{i,t}(θ) × r^{stale}_{i,t}(θ)
```

And applies hierarchical gradient masking (Eq 9):
- **Sequence-level masking**: masks entire sequences with high geometric-mean discrepancy
- **Token-level masking**: masks individual tokens exceeding the discrepancy threshold
- **Triplet clipping**: asymmetric clip bounds for positive/negative advantages

### Native Formal Reasoning

Three decomposed capabilities, each with dedicated expert models and verification tools:

| Capability | Expert | Tools | Output |
|---|---|---|---|
| Auto-Formalization | π_af | V_syn, V_con | Lean4 formal statement |
| Sketching | π_sk | V_syn, V_theo | Lemma-style proof skeleton |
| Proving | π_pf | V_syn, V_leg | Complete formal proof |

### Hybrid-Experts Iteration Framework

Synthesizes 6 types of training trajectories through a progressive pipeline:

1. **D_af** / **D'_af**: Single-turn / TIR auto-formalization
2. **D_whole_pf** / **D'_whole_pf**: Single-turn / TIR whole-proof
3. **D'_sk**: TIR sketching
4. **D'_sk_pf**: TIR sketch-proof

### AST-based Legality Detection

Prevents reward hacking during RL training by detecting:
- Illegal `import` / `open` statements
- Theorem statement tampering
- Injected `axiom` / `lemma` / `instance` declarations
- Dangerous `set_option` / `attribute` modifications

Includes a lightweight Lean4 lexer and parser for AST-level consistency checking.

## Installation

```bash
pip install -e .
```

### Requirements

- Python >= 3.10
- PyTorch >= 2.1.0
- Transformers >= 4.40.0
- A Lean4 server (e.g., [Kimina-Lean-Server](https://github.com/project-numina/kimina-lean-server)) for verification

## Usage

### Training

```bash
# Cold-start phase only
python scripts/train.py \
    --config configs/default.yaml \
    --cold-start-data data/cold_start.jsonl \
    --general-data data/general.jsonl \
    --cold-start-only

# Full pipeline (cold-start + iterations)
python scripts/train.py \
    --config configs/default.yaml \
    --cold-start-data data/cold_start.jsonl \
    --iteration-data data/iter1.jsonl data/iter2.jsonl \
    --output-dir outputs/
```

### Evaluation

```bash
# Evaluate theorem proving on MiniF2F
python scripts/evaluate.py \
    --model outputs/final_model.pt \
    --benchmark minif2f \
    --mode sketch_proof_tir \
    --budget 32

# Evaluate auto-formalization on all benchmarks
python scripts/evaluate.py \
    --model outputs/final_model.pt \
    --benchmark all \
    --task auto_formalization
```

### Using Components Independently

```python
from longcat_flash_prover.hispo import HisPOLoss
from longcat_flash_prover.config import HisPOConfig

# HisPO loss computation
config = HisPOConfig(delta_seq=0.3, delta_tok=0.5)
loss_fn = HisPOLoss(config)

loss, stats = loss_fn(
    log_pi=current_log_probs,
    log_pi_old=old_train_log_probs,
    log_mu=inference_log_probs,
    advantages=advantages,
    seq_mask=mask,
)
```

```python
from longcat_flash_prover.verification import LegalityChecker

# Legality detection
checker = LegalityChecker()
result = checker.check_theorem_consistency(
    original_statement="theorem foo : 1 + 1 = 2",
    proof_code=generated_proof,
)
print(result.is_legal, result.violations)
```

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Paper Reference

```bibtex
@article{longcat-flash-prover-2026,
    title={LongCat-Flash-Prover: Advancing Native Formal Reasoning via Agentic Tool-Integrated Reinforcement Learning},
    author={Meituan LongCat Team},
    journal={arXiv preprint arXiv:2603.21065},
    year={2026}
}
```

## License

This implementation is provided for research and educational purposes.
