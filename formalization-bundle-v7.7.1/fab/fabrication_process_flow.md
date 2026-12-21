# Fabrication Process Flow for the Graphene Memcomputing Chip

A step-by-step recipe that a sufficiently equipped graphene fab can execute using published materials, published methods, standard tools.

## Target specifications

| Parameter | Value |
|-----------|-------|
| Function | MobileNet-V3-Large image classification |
| Chip size | ~27 × 27 mm |
| Layer count | 10 |
| Tile size | 20 μm² (20 nm feature size) |
| Total tiles | ~370 million |
| Power target | < 50 mW |

## Materials bill

### Substrate
- 4H-SiC wafer, 150-200 mm diameter, N-doped, polished one side
- Supplier: Cree, II-VI, Dow (standard commercial)
- Cost: ~$500-1000 per wafer

### Graphene growth
- Argon gas (99.999% purity) for epitaxial growth
- Hydrogen gas (99.999%) for post-growth cleanup

### Dielectrics
- Hexagonal boron nitride (hBN) crystals for exfoliation OR CVD growth
  - Supplier: 2D Semiconductors, HQ Graphene
  - Alternative: CVD-grown hBN from HfCl4 precursors
- HfO2 (atomic layer deposition precursor: tetrakis(dimethylamido)hafnium)
- Al2O3 (TMA + H2O for ALD encapsulation)

### Metals
- Gate electrode: Pd (10 nm) / Au (50 nm)
- Via metal: Cu electroplating
- Bond pads: Al or Au

### Lithography resists
- Electron beam: PMMA 950 A4 (for 20 nm features)
- Optical: standard i-line resist (for coarser patterning)

## Equipment requirements

### Minimum capability fab
Most of this exists in university clean rooms with 20 nm e-beam capability.

| Tool | Purpose | Example |
|------|---------|---------|
| SiC epitaxy furnace | Graphene growth | Aixtron, custom tube furnace |
| E-beam lithography | 20 nm feature patterning | Raith EBPG, JEOL JBX |
| RIE etch system | Graphene patterning | Oxford Plasmalab |
| ALD system | Dielectric deposition | Beneq TFS, Cambridge NanoTech |
| E-beam evaporation | Metal deposition | Kurt Lesker, AJA |
| CVD system | hBN growth | Custom tube furnace |
| Profilometer | Film thickness measurement | Dektak, Veeco |
| AFM | Nanoscale topography | Bruker Dimension |
| Raman spectroscopy | Graphene quality | Renishaw inVia |
| Probe station | Electrical testing | Cascade Microtech |

## Process flow

### Phase A: Substrate preparation

**Step A1**: 4H-SiC wafer inspection
- Visually inspect for defects, scratches
- AFM scan of 5×5 μm areas to confirm roughness < 1 nm
- Mark reject wafers

**Step A2**: Cleaning
- Piranha clean (H2SO4:H2O2 3:1, 90°C, 10 min)
- RCA SC-1 (NH4OH:H2O2:H2O 1:1:5, 70°C, 10 min)
- RCA SC-2 (HCl:H2O2:H2O 1:1:6, 70°C, 10 min)
- HF dip (5% dilute, 30 sec) to remove native oxide
- DI water rinse, N2 dry

**Step A3**: Hydrogen etching
- Load into furnace at 1600°C
- H2 flow 10 sccm, pressure 50 mbar
- Hold 15 min to smooth surface
- Cool under Ar

### Phase B: Epitaxial graphene growth

**Step B1**: Furnace preparation
- Pump to base pressure < 10⁻⁶ mbar
- Ar flush 3x, final pressure 100 mbar Ar

**Step B2**: Growth
- Ramp to 1500°C at 10°C/min under Ar atmosphere
- Hold 15 min for silicon sublimation
- Graphene forms from exposed carbon
- Target: 1-2 graphene monolayers (controlled by sublimation time)

**Step B3**: Cooldown
- Cool to 500°C at 5°C/min under Ar
- Below 500°C: free cool

**Step B4**: Characterization
- Raman: confirm G and 2D peaks, 2D/G ratio > 2 for monolayer
- AFM: confirm coverage > 95%
- Transport (Hall bar): confirm mobility > 5000 cm²/V·s at room T

### Phase C: Mach-Zehnder tile patterning

**Step C1**: Alignment marks
- Spin PMMA 950 A4, 4000 rpm, bake 180°C 5 min
- E-beam write alignment marks (20 μm × 20 μm crosses)
- Develop: MIBK:IPA 1:3, 60 sec
- Evaporate Cr (5 nm) / Au (50 nm)
- Lift-off in acetone

**Step C2**: MZ arm definition
- Spin fresh PMMA 950 A4
- E-beam write MZ tile pattern:
  - Arm width: 100 nm (Gen 2)
  - Arm length: 500 nm
  - Beam splitter regions at each end
- Develop
- O2 plasma etch (20 W, 5 mTorr, 10 sec) to pattern graphene
- Resist strip in acetone

**Step C3**: Verification
- SEM inspection of 10 random tiles per die
- Measure actual arm width and length
- Reject dies with > 10% dimensional error

### Phase D: Gate dielectric

**Step D1**: Nucleation layer
- Place wafer in ALD chamber
- Preheat to 250°C
- 10 cycles of Al2O3 as nucleation surface for HfO2

**Step D2**: HfO2 deposition
- 30 cycles of tetrakis(dimethylamido)hafnium + H2O
- Deposition temperature: 250°C
- Target thickness: 3 nm (confirmed by ellipsometry)

**Step D3**: Anneal
- Rapid thermal anneal 400°C in N2, 60 sec
- Densifies dielectric

### Phase E: Gate electrodes

**Step E1**: Gate pattern
- Spin PMMA 950 A4
- E-beam write gate electrodes (covering MZ arm length)
- Each MZ tile gets two independent gate electrodes (one per arm)
- Develop in MIBK:IPA

**Step E2**: Metal deposition
- E-beam evaporate Pd (10 nm) at 1 Å/s
- Follow with Au (50 nm) at 2 Å/s
- Lift-off in acetone with ultrasonic

**Step E3**: Probe test
- Spot-check 10% of tiles with probe station
- Measure gate-channel capacitance
- Measure channel resistance vs gate voltage
- Verify Dirac point location

### Phase F: Inter-layer dielectric and vias

**Step F1**: hBN spacer
- Transfer CVD hBN (5 nm) via standard polymer transfer
- Confirm uniformity by AFM

**Step F2**: Via patterning
- Optical lithography for vias (10 μm pitch, 2 μm diameter)
- RIE etch through hBN

**Step F3**: Via metallization
- Sputter Ti (10 nm) / Cu (200 nm)
- CMP planarization
- Confirm via continuity

### Phase G: Repeat for upper layers

Steps B through F repeat for each additional layer, with the thermal-budget constraint that cumulative temperature exposure must stay below the first layer's growth temperature. Per-layer yield baseline: 80-90% (10-layer total: 10-35%). Alignment tolerance: 50 nm between layers (standard lithography).

See `multilayer_integration.md` in this directory for the transfer-bonded integration path that replaces in-situ regrowth and avoids the thermal incompatibility.

### Phase H: Edge I/O and package

**Step H1**: Edge pad definition
- Define bond pads at wafer edge for PCIe I/O
- Metal thickness 500 nm for bonding

**Step H2**: Dicing
- Protect active area with resist
- Dice wafer into individual chips
- Edge polish to ensure no damage to stack

**Step H3**: Package mounting
- Mount chip on ceramic substrate with thermal paste
- Wire bond edge pads to PCB
- Encapsulate with epoxy (except active area)

**Step H4**: Burn-in
- 48 hour test at nominal operating voltages
- Monitor for drift
- Characterize power consumption

## Known failure modes and mitigation

### Graphene growth failures
- **Incomplete coverage**: increase sublimation time, reduce ramp rate
- **Multilayer formation**: reduce temperature or time
- **Strain cracks**: slower cooldown, buffer layer

### Lithography failures
- **Line edge roughness**: use PMMA dilution, slower e-beam write
- **Alignment errors**: better alignment marks, more frequent check
- **Overetch**: better endpoint detection, shorter etch time

### Dielectric failures
- **Pinhole formation**: more ALD cycles, higher deposition temperature
- **Breakdown**: thicker dielectric (6 nm instead of 3), two-layer stack
- **Trapped charge**: hydrogen anneal post-deposition

### Yield at scale
- Expected first-run yield: 10-30% at chip level (GCV-1, 10 layers)
- With process maturation: 60-80% expected after iterative calibration
- Full cephalon (1000 layers) requires fundamental yield improvements

## Cost model

Per-prototype-run material + labor + tool-time estimate, 10-layer stack.

| Phase | Material | Labor | Tool time | Subtotal |
|-------|----------|-------|-----------|----------|
| Substrate prep | $1K | $5K | $2K | $8K |
| Graphene growth | $2K | $10K | $20K | $32K |
| Pattern (×10 layers) | $10K | $200K | $500K | $710K |
| Dielectric (×10) | $5K | $50K | $100K | $155K |
| Metals (×10) | $10K | $100K | $50K | $160K |
| Vias (×10) | $5K | $30K | $40K | $75K |
| Package | $2K | $20K | $10K | $32K |
| **Total per prototype run** | $35K | $415K | $722K | **$1.17M** |
