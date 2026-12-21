# Graphene Memcomputing Chip for Frontier LLM Inference

## Motivation

I have decided to release, to the open public domain, the theoretical graphene chip design that allows for at least 50x power savings, ~150x datacenter-footprint savings, 3-5x speed improvement of hosting large language models through realising memcomputing on the quantum substrate as quantum memcomputing. 

Large language models have taken over the technological landscape and with it, humanity is slated to use up to 1000 terawatt-hours per year of electricity in data centers in model training and inference, but the technology and policies to handle unethical release of heat and wanton pollution to mine rare earths remain elusive. Additionally, the requirements to host such models requires so much power and cooling infrastructure that it will remain infeasible for anyone to host frontier models in residential capacity, allowing further centralisation of LLMs, and this monopoly of computational capacity allows further wanton destruction of the environment when these companies are too big to fail. 

This chip design is an answer to all of this by solving a large gap in conventional memcomputing designs to offer stable wave interference up to 300 K temperatures. The core primitive is a tiling of simple graphene Mach-Zehnder interferometers, where their configured interference patterns are pre-trained to produce the computational capacity we need. Basically geometry -> weights -> memcomputing. 

I am well aware of the exaggeration of the promise here and have tried to derisk this as much as possible. This bundle is meant to clear most of the theoretical problems right before fabrication, allowing for anyone with a graphene lab to pick up and produce these chips, such that I am not expected to work on this any further. All of the computation have been formalised so that people can trust the computed results. Since graphene production is much more simpler than silicon chips, allowing countries to produce such chips without complicated lithography techniques or tools, I expect this to break the monopoly of silicon chips on the household, potentially even embedding intelligence everywhere. 

You can find here the full-system formalization of a graphene Mach-Zehnder memcomputing chip running DeepSeek-V3 inference at 100 tokens/s decode and 128K-context prefill, built on the 6.6 aJ-per-call tile primitive. You may find the following here.

- A canonical system model (`system_model.py`) whose consistency is machine-checked
- A Kwant-verified 6.6 aJ/call Mach-Zehnder graphene tile primitive
- A Lean 4 formalization of 33 compositional and energy-accounting theorems across 8 modules
- Synthesizable Verilog for the INT8 MAC with gate-count cross-check
- Monte Carlo yield + routing + repair analysis at the advertised defect density

## Paper

*Quantum memcomputing on graphene: tile primitive, Boolean universality, and a frontier-model inference chip* — [alphaXiv](https://www.alphaxiv.org/abs/2612.quantum-memcomputing-graphene-inference-chip) · [PDF](https://github.com/danieltanfh95/papers/raw/main/quantum-memcomputing-graphene.pdf).

## Numbers for reference.

All numbers derive from `formalization-bundle-v7.7.1/system_model.py` and are enforced by `check_all.py`.

| Metric | Value |
|---|---|
| Decode power (20% clock util.) | 186 W |
| Decode power (100% clock util.) | 240 W |
| Prefill burst power (canonical) | 6.95 kW |
| TTFT target | 12 s |
| TTFT witness (sim, canonical B=256) | 9.104 s |
| Combined causal LB | 11.36 s |
| Two-pool resource LB | 9.091 s |
| INT8 MAC gate count (yosys oracle) | 1,270 NANDs |
| Tiles per MAC | 17,780 |
| MCM | 19 dies × 450 cm² |
| 2-DGX H100 baseline (rated TDP) | 20.4 kW |
| 2-DGX H100 baseline (realistic, 60-80% TDP on memory-bound) | 12-16 kW |
| Decode energy advantage | 50-110× (realistic to rated) |
| K/V tile block size `B*` | 256 (above `B_min = 171`) |
| DCDC canonical package rail | 1 V, η = 90.49% |
| Repair-aware yield @ 10 defects/cm² | 100.0% |
| Barron drive magnitude bound | \|V\| ≤ 1.0 |

## Folder structure

```
formalization-bundle-v7.7.1/        # the auditable bundle
├── system_model.py                 # SystemConfig: 36 derived properties, 11 consistency assertions
├── constants.py                    # canonical physical + process constants (cited)
├── check_all.py                    # machine checks; expected tail: ALL CHECKS PASS
├── lean/
│   ├── GrapheneMemcomputing.lean   # umbrella + core theorems (mathlib v4.37.1, lake build green)
│   ├── KVTileBounds.lean           # K/V tile minimum block size
│   ├── TwoPoolTTFT.lean            # two-pool TTFT resource floor
│   ├── DCDCLosses.lean             # DC-DC efficiency identity and monotonicity
│   ├── HammingSECDED.lean          # Hamming (72, 64) SEC-DED correctness
│   ├── BarronDriveBound.lean       # Barron drive triangle inequality
│   ├── AreaAdditivity.lean         # die-area additivity and budget closure
│   ├── MACTileCount.lean           # INT8 MAC tile-count identity
│   └── README.md                   # module summary + claim-to-theorem catalogue
├── hdl/
│   ├── wallace_mac.v               # Baugh-Wooley signed MAC, yosys-synthesizable
│   └── synth_counter.py            # DFF = 6 NAND-equivalent convention
├── device/
│   ├── power_delivery_network.py   # PDN via budget
│   ├── dcdc_converter_area.py      # GaN-on-Si buck sizing
│   └── ...
├── utilization/
│   ├── discrete_event_schedule.py  # priority-queue TTFT witness
│   ├── kv_tiled_reuse.py           # K/V tile recipe at B*=256
│   └── ...
├── yield/
│   ├── full_chip_yield.py          # multilayer + ECC
│   ├── spatial_monte_carlo.py      # routing-radius MC
│   └── repair_aware_yield.py       # codeword constraint
└── software/
    └── barron_fit.py               # K-term Barron fit + drive bound

LICENSE-Apache-2.0                  # code license
LICENSE-CC-BY-4.0                   # docs license
```

## Quick start

```bash
git clone <this-repo> graphene-memcomputing-chip
cd graphene-memcomputing-chip

# One-time setup
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy

# Optional toolchains (unlock Lean + yosys oracle checks)
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | bash -s -- -y
export PATH="$HOME/.elan/bin:$PATH"
brew install yosys  # or apt install yosys

# Run the full suite
cd formalization-bundle-v7.7.1
python3 check_all.py                   # expected: ALL CHECKS PASS
```

## Running the bundle

### Required environment

```bash
python3 --version          # 3.10 or newer
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy
```

### Optional toolchains

```bash
# Lean 4 + mathlib v4.37.1 for Lean theorem compilation
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | bash -s -- -y
export PATH="$HOME/.elan/bin:$PATH"

# yosys for Verilog synthesis gate-count oracle
brew install yosys          # macOS
# apt install yosys         # Debian/Ubuntu
```

### Full-suite expected output

```
======================================================================
SUMMARY
======================================================================
  Passed: 101
  Failed: 0

ALL CHECKS PASS
```

The checks cover:
- System model consistency (`SystemConfig.assert_consistent()`)
- Script-exit validation (every `.py` file in the bundle runs cleanly)
- Canonical tile-count matches (independent scripts agree on 17,780)
- Decode / prefill power cross-checks within 5 percent of `SystemConfig` re-derivation
- Duty cycle and thermal bounds
- Barron fit verdicts and parameter bounds across gate × K combinations
- Structure lints on the Lean and Verilog trees
- Sensitivity tests (inputs must drive outputs)
- Adversarial mutations (deliberately false claims must be rejected)

### Canonical model

```bash
python3 system_model.py
```

Reads `SystemConfig` fields and prints all derived properties. Scan for any assertion failure in `assert_consistent()` output. The system model is the single source of truth. Every downstream script imports from here.

### Verilog oracle

```bash
yosys -q -p 'read_verilog hdl/wallace_mac.v; synth -flatten -top mac_8bit; abc -g NAND; stat'
```

Compare against canonical `INT8_MAC_NANDS = 1270`. Current state: 731 NAND + 341 NOT + 33 DFF, where DFF = 6 NAND-equiv per project convention (`hdl/synth_counter.py`), total = 731 + 341 + 33 × 6 = 1,270.

### Lean theorems

```bash
cd lean && lake build
```

Mathlib v4.37.1. Should finish with warnings only, no `sorry`, no `admit`. If `lake exe cache get` modified mathlib's timestamps, `git checkout -- .` inside the mathlib checkout restores the mtimes without touching the gitignored `.olean` cache.

### TTFT witness

```bash
python3 utilization/discrete_event_schedule.py
```

Produces a side-by-side table for B ∈ {64, 128, 256}. Canonical B = 256 should give ~9.1 s. If the sim gives below `max(T_W, T_A) = 9.091 s`, the two-pool model is violated. If it exceeds `TTFT_MODE_C_s = 12.0 s`, the witness fails.

### K/V tile derivation

```bash
python3 utilization/kv_tiled_reuse.py
```

Prints the inequality `320 + 131072 / B ≤ 1088` and solves `B_min = 171 → B* = 256`. Any choice of `B < B_min` must raise `SystemConsistencyError`.

### DCDC closure

```bash
python3 device/dcdc_converter_area.py
```

GaN-on-Si 1 MHz synchronous buck. Canonical 1 V rail η = 90.49%, 1.34 cm² per die. If the margin (+0.49%) tightens below 0.5% under revised parameters, the PDN closure is at risk.

### Yield MC

```bash
python3 yield/repair_aware_yield.py
```

1,000 paired trials per density point across {0.1, 1, 10, 100} / cm². At Mode C canonical (10 / cm²), both models must yield 100%. The structural constraint becomes material above ~1,000 / cm².

### Barron scaffold

```bash
python3 software/barron_fit.py
```

Fits K ∈ {4, 12, 18} for NAND/AND/OR/XOR. Every row must show `max_err ≤ 0.001`, 0 sign errors, `|p| ≤ 2`, `|drive_max| ≤ 1.0`. The mutation `BARRON_DISABLE_DRIVE_PENALTY=1` must produce `|drive_max| > 1.0` on at least one row.
