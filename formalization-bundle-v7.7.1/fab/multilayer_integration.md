# Multilayer Integration: Transfer-Bonded Graphene Stack

A naive multilayer fabrication recipe that repeats 1500 °C graphene growth on completed metal and dielectric layers is thermally incompatible: metals melt or interdiffuse, dielectrics outgas, interconnect vias fail. This document specifies a viable multilayer process using **separately grown graphene layers plus transfer bonding**, which replaces the "repeat the growth step" instruction.

The Zhao 2024 epitaxial graphene-on-SiC platform (cited in the paper) produces wafer-scale graphene on 4-inch SiC wafers. The transfer-bonded integration takes each graphene layer from its own growth wafer, transfers it onto the growing chip stack, and completes gate/interconnect/dielectric at low temperature. Each layer adds device depth without re-exposing lower layers to high temperatures.

## Process at a glance

```
  LAYER N
  +------------------------------------------------+
  |  Graphene device layer  (transferred, 300 K)   |
  |  Top-gate dielectric    (ALD HfO2 at 200-300 C)|
  |  Metal interconnect     (sputter, lithography) |
  |  Interlayer dielectric  (CVD SiO2 at 250 C)    |
  |  Via plugs              (CMOS-standard)        |
  +------------------------------------------------+

  BONDING INTERFACE
  +------------------------------------------------+
  | Al2O3 adhesion layer (ALD, <100 nm)            |
  +------------------------------------------------+

  LAYER N-1 (same stack, previously completed)
```

Each layer is built in isolation from the layers below. The high-temperature step (graphene growth at 1500 °C on SiC) happens ONLY on the separate growth wafer, never on the stack.

## Step-by-step for one device layer

### 1. Graphene growth (separate wafer, 1500 °C)

- Substrate: 4-inch semi-insulating 4H-SiC (0001) wafer, hydrogen-etched Si face
- Growth: argon-assisted graphitization at 1500 °C, 100 mbar Ar, 20 minutes
- Target: bilayer graphene with 0.6 eV bandgap (Zhao 2024 condition)
- Yield: 80-90% uniform coverage over 4-inch area

### 2. Transfer preparation (growth wafer)

- Spin-coat PMMA (300 nm, 495 K annealing) on growth wafer
- Slot a sacrificial support layer (PDMS or thermal-release tape)
- Etch SiC substrate with KOH underneath to release graphene+PMMA film
- Rinse in DI water, catch floating film on target wafer surface

### 3. Alignment and bond (target wafer at previous layer's top surface)

- Target wafer carries completed layer N-1 with ALD-grown 50 nm Al2O3 adhesion
- Align graphene film to layer N-1 features (contact aligner, ±1 μm)
- Press at 50 °C for 30 minutes under 5 N/cm^2
- Peel sacrificial support
- Dissolve PMMA in acetone, rinse in IPA

### 4. Device patterning on transferred graphene

- E-beam lithography: define source/drain contacts, gate regions for MZ arms
- Oxygen plasma etch to pattern graphene
- Sputter 50 nm Ti/Au source/drain contacts
- Lift-off

### 5. Top-gate dielectric (low T)

- ALD HfO2 at 250 °C (5 nm nominal)
- Post-deposition anneal at 300 °C for 30 min in N2

### 6. Top-gate metal

- Sputter 100 nm Ti/TiN top gate
- Pattern by lithography + wet etch

### 7. Interconnect

- CVD SiO2 at 250 °C as interlayer dielectric
- Lithography + RIE for via holes
- Sputter W + CMP for via plugs
- Repeat for 2-3 metal levels as needed for routing

### 8. Interlayer bonding prep

- ALD Al2O3 (50 nm) on top surface as next-layer adhesion
- CMP planarization to < 1 nm RMS

Layer N's growth and transfer run in parallel with layer N+1's patterning on the stack.

## Why transfer bonding avoids the thermal incompatibility

The naive growth-pattern-grow-pattern cycle ON THE SAME STACK fails because the second 1500 °C growth would:
- Melt Ti/TiN gates (Ti melts at 1668 °C but reacts with Au at 1050 °C)
- Decompose HfO2 to Hf + O2 at ~1000 °C in reducing atmosphere
- Delaminate SiO2 interlayer dielectric at 1200 °C
- Short out via plugs by W-Ti interdiffusion at ~800 °C

The transfer-bonded recipe separates the high-T step from the stack. Growth happens on fresh SiC wafers; only low-T (< 300 °C) steps touch the growing device stack. This is the standard pattern in 3D NAND fab (TSV + wafer-to-wafer bonding).

## Cost estimate

For 10-layer prototype on 300 mm scale:

| Item | Cost |
|------|------|
| Growth wafers (10 × $500) | $5K |
| Transfer budget (20 attempts per good layer × $500) | $10K |
| Lithography per layer × 10 | $500K |
| Materials per layer × 10 (HfO2, Ti/TiN, SiO2, Al2O3) | $100K |
| Equipment time per layer × 10 (shared tool amortization) | $1M |
| Design + mask (NRE) | $1M |
| **Total prototype** | **~$2.6M** |

Scale-up to a 1000-layer production chip adds growth throughput (~100 wafers/day on one furnace), parallel stacking infrastructure, and per-chip amortization bringing per-unit cost into the ~$500-1000 range at 1M chip volume.

## Status

The transfer-bonded process is physically compatible with the materials involved: graphene growth happens on fresh SiC wafers at 1500 °C, stack steps stay below 300 °C.

The paper cites a "100-tile array on a 1 mm^2 silicon-carbide wafer slice... with academic shuttle tape-out at 15 nm feature placing the demonstrator cost in the 10,000 to 100,000 dollar range." The 10-layer prototype described here is 1-2 orders of magnitude beyond that (same wafer scale, 10x depth) and is a credible next step after a working single-layer demonstrator exists.
