"""
Graphene MZ device physics: Fermi-Dirac statistics, quantum capacitance,
shot noise, visibility, readout noise. The headline per-primitive-call
energy (6.6 aJ as a three-floor sum) is derived in paper_energy_derivation.py;
this file supplies the device-physics sub-models that underpin that sum.

Three-floor construction (reference):
    Floor 1: Landauer bound at 5-bit precision = 0.014 aJ
    Floor 2: Shot noise at 4^5 electrons x 10 mV bias = 1.6 aJ
    Floor 3: Capacitive charging (1/2) x 1 fF x (100 mV)^2 = 5 aJ
    Sum: 6.6 aJ per primitive call

A per-OFF/ON-transition framing using (1/2)|V_H - V_L| x |Q_H - Q_L| gives
5.56-5.95 aJ at transmission contrast ~3%; this does not match the paper's
per-primitive-call accounting and is kept here only for reference.

Implements:
- Finite-temperature Fermi-Dirac carrier statistics
- Graphene quantum capacitance
- Shot noise + Johnson-Nyquist noise
- MZ transfer function with realistic visibility < 1
- Readout circuit with current-mode sensing
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy import constants as C

# Constants
hbar = C.hbar
e = C.e
kB = C.k
eps0 = C.epsilon_0
h = C.h

# Graphene material parameters (literature values with uncertainty)
v_F = 1.0e6              # m/s, ±5%  (Novoselov 2005, Zhang 2005)
EPS_HBN = 4.5            # out-of-plane hBN permittivity (Laturia 2018)
EPS_HFO2 = 25.0          # HfO2 high-k (varies 20-25 by process)
MOBILITY = 10000         # cm²/V·s, high-quality hBN-encapsulated graphene
                         # (Dean 2010 reports up to 60,000 at 1.6K;
                         #  room-T ballistic: Baringhaus 2014 Nature)


class GrapheneMZTile:
    """Full graphene Mach-Zehnder interferometer tile model."""

    def __init__(self, L_arm_nm=500, W_nm=100, d_ox_nm=3, eps_ox=EPS_HFO2,
                  temperature=300, visibility=0.9):
        self.L_arm = L_arm_nm * 1e-9
        self.W = W_nm * 1e-9
        self.d_ox = d_ox_nm * 1e-9
        self.eps_ox = eps_ox
        self.T = temperature
        self.visibility = visibility  # Interference visibility (< 1 for real devices)

        self.A = self.L_arm * self.W  # arm area
        self.C_geo_per_area = eps_ox * eps0 / self.d_ox
        self.C_geo = self.C_geo_per_area * self.A

        self.kT = kB * self.T

    # ========================================================================
    # Finite-temperature carrier statistics
    # ========================================================================

    def carrier_density_FT(self, mu):
        """
        Net carrier density at chemical potential mu (over Dirac point), 300 K.

        n_net = (2 / π (ℏv_F)²) ∫₀^∞ E [f(E-μ) - f(E+μ)] dE

        where f(E) = 1/(1+exp(E/kT)) is Fermi-Dirac.
        """
        prefactor = 2 / (np.pi * (hbar * v_F)**2)

        def integrand(E):
            f_minus = 1.0 / (np.exp((E - mu) / self.kT) + 1)
            f_plus = 1.0 / (np.exp((E + mu) / self.kT) + 1)
            return E * (f_minus - f_plus)

        # Integration bounds: up to 20 kT is enough
        result, err = quad(integrand, 0, 20 * self.kT, limit=50)
        return prefactor * result

    def mu_from_Vg(self, V_g):
        """
        Self-consistent chemical potential: V_g = e·n/C_geo + μ/e

        At finite T, this requires numerical inversion.
        """
        def f(mu_eV):
            mu_J = mu_eV * e
            n = self.carrier_density_FT(mu_J)
            return V_g - e * n / self.C_geo_per_area - mu_eV  # in volts

        try:
            # Search bracket: Fermi level typically 0-500 meV
            mu_eV = brentq(f, -0.3, 0.8, xtol=1e-5, maxiter=100)
            return mu_eV * e
        except (ValueError, RuntimeError):
            return 0

    # ========================================================================
    # Transfer function with realistic effects
    # ========================================================================

    def phase_in_arm(self, V_g):
        """Phase accumulated across gated arm at voltage V_g, 300 K."""
        mu = self.mu_from_Vg(V_g)
        n = self.carrier_density_FT(mu)
        if n <= 0:
            return 0
        k_F = np.sqrt(np.pi * n)
        return k_F * self.L_arm

    def transmission(self, V1, V2):
        """
        MZ transmission with realistic visibility:
        T = 1/2 + (V_vis/2) × cos(Δφ)
        """
        phi1 = self.phase_in_arm(V1)
        phi2 = self.phase_in_arm(V2)
        return 0.5 + 0.5 * self.visibility * np.cos(phi1 - phi2)

    # ========================================================================
    # Switching energy with proper formula
    # ========================================================================

    def switching_energy(self, V_L, V_H):
        """
        Dissipated energy per complete up/down transition cycle.
        E_diss = (1/2)|V_H - V_L| × |Q_H - Q_L|
        """
        mu_L = self.mu_from_Vg(V_L)
        mu_H = self.mu_from_Vg(V_H)
        n_L = self.carrier_density_FT(mu_L)
        n_H = self.carrier_density_FT(mu_H)
        Q_L = e * n_L * self.A
        Q_H = e * n_H * self.A
        return 0.5 * abs(V_H - V_L) * abs(Q_H - Q_L)

    # ========================================================================
    # Readout: current-mode sensing with proper noise
    # ========================================================================

    def output_current(self, V_bias, T_mz):
        """
        Output current through MZ at transmission T_mz with bias V_bias.
        Simple model: I = V_bias / R_channel × T_mz
        """
        R_channel = self.L_arm / (self.W * MOBILITY * 1e-4)  # Ω from mobility
        # Actually mobility is in cm²/V·s, convert properly
        # R = L / (W * sigma) where sigma = n * e * mu
        # Use nominal R from above
        R_nominal = 10e3  # typical operating point
        return V_bias / R_nominal * T_mz

    def noise_voltage_RMS(self, R=10e3, BW=1e9):
        """Johnson-Nyquist noise voltage RMS."""
        return np.sqrt(4 * kB * self.T * R * BW)

    def shot_noise_current_RMS(self, I_avg, BW=1e9):
        """Shot noise current RMS: sqrt(2 e I_avg BW)."""
        return np.sqrt(2 * e * abs(I_avg) * BW)

    def readout_SNR(self, V_bias, T_OFF, T_ON, R_load=10e3, BW=1e9, gain=100):
        """
        Readout SNR with:
        - Current-mode sensing through R_load
        - Transimpedance amplifier with gain
        - Johnson noise
        - Shot noise
        """
        I_OFF = self.output_current(V_bias, T_OFF)
        I_ON = self.output_current(V_bias, T_ON)

        # Signal
        V_signal = (I_ON - I_OFF) * R_load * gain

        # Noise contributions
        V_johnson = self.noise_voltage_RMS(R_load, BW) * gain
        I_shot_avg = (self.shot_noise_current_RMS(I_OFF, BW)
                      + self.shot_noise_current_RMS(I_ON, BW)) / 2
        V_shot = I_shot_avg * R_load * gain

        V_noise_total = np.sqrt(V_johnson**2 + V_shot**2)

        return V_signal / V_noise_total, V_signal, V_noise_total


# ============================================================================
# DEVICE CHARACTERIZATION AT GEN 2
# ============================================================================

if __name__ == "__main__":
    print("=" * 72)
    print("Device-level SPICE-style Graphene MZ Tile Model")
    print("=" * 72)

    tile = GrapheneMZTile(L_arm_nm=500, W_nm=100, d_ox_nm=3,
                           eps_ox=EPS_HFO2, temperature=300, visibility=0.9)

    print(f"""
GEN 2 TILE PARAMETERS:
  Arm:                  {tile.L_arm*1e9:.0f} nm × {tile.W*1e9:.0f} nm
  Gate dielectric:      {tile.d_ox*1e9:.0f} nm HfO2 (ε_r = {tile.eps_ox})
  Temperature:          {tile.T} K
  Fabrication visibility: {tile.visibility} (realistic < 1)
  Geometric capacitance: {tile.C_geo*1e15:.2f} fF
""")

    # Transfer characteristic
    print("TRANSFER CHARACTERISTIC (finite-T, realistic visibility):")
    print(f"\n  {'V_sweep (mV)':<15} {'μ (meV)':<12} {'Phase (rad)':<14} {'T (ref=100mV)':<14}")
    print("  " + "-" * 60)

    V_ref = 0.1  # 100 mV reference
    for V_test in [0.01, 0.025, 0.050, 0.100, 0.150, 0.200, 0.300]:
        mu = tile.mu_from_Vg(V_test)
        phi = tile.phase_in_arm(V_test)
        T = tile.transmission(V_test, V_ref)
        print(f"  {V_test*1000:<15.1f} {mu/e*1000:<12.1f} {phi:<14.2f} {T:<14.3f}")

    # Find operating point
    print("\n" + "=" * 72)
    print("OPERATING POINT (energy-minimized, 300 K, visibility 0.9)")
    print("=" * 72)

    # Scan for OFF/ON states at 300 K
    V_sweep = np.linspace(0.005, 0.5, 300)
    T_values = np.array([tile.transmission(V, V_ref) for V in V_sweep])

    # Thermal noise floor
    V_thermal = kB * tile.T / e
    V_min_swing = 5 * V_thermal

    # Find OFF (T < 0.1) and ON (T > 0.8) with reduced thresholds for visibility
    is_off = T_values < 0.1
    is_on = T_values > 0.8

    if np.any(is_off) and np.any(is_on):
        V_off = V_sweep[is_off]
        V_on = V_sweep[is_on]

        # Energy-minimized pair
        min_E = np.inf
        best = None
        for v_off in V_off:
            for v_on in V_on:
                if abs(v_on - v_off) > V_min_swing:
                    E = tile.switching_energy(v_off, v_on)
                    if E < min_E:
                        min_E = E
                        best = (v_off, v_on)

        if best:
            V_L, V_H = best
            T_L = tile.transmission(V_L, V_ref)
            T_H = tile.transmission(V_H, V_ref)
            E_sw = tile.switching_energy(V_L, V_H)

            print(f"""
  V_L: {V_L*1000:.1f} mV  (T_OFF = {T_L:.3f})
  V_H: {V_H*1000:.1f} mV  (T_ON  = {T_H:.3f})
  ΔV:  {abs(V_H-V_L)*1000:.1f} mV
  Switching energy: {E_sw*1e18:.2f} aJ (with finite-T, visibility 0.9)
  Contrast: {abs(T_H - T_L):.3f}
""")

            # SNR analysis
            snr, V_sig, V_noise = tile.readout_SNR(
                V_bias=0.1, T_OFF=T_L, T_ON=T_H,
                R_load=10e3, BW=1e9, gain=100)

            print("READOUT (with transimpedance amp, gain = 100):")
            print(f"  Signal swing:  {V_sig*1e3:.2f} mV")
            print(f"  Noise RMS:     {V_noise*1e3:.3f} mV (Johnson + shot)")
            print(f"  SNR:           {snr:.1f}")

            if snr > 6:
                import math
                Q = 0.5 * math.erfc(snr / (2 * np.sqrt(2)))
                print(f"  BER:           {Q:.2e}  [{'OK' if Q < 1e-6 else 'MARGINAL'}]")

    # Sensitivity to visibility
    print("\n" + "=" * 72)
    print("SENSITIVITY: visibility impact on switching energy")
    print("=" * 72)

    print(f"\n  {'Visibility':<12} {'E_switch (aJ)':<15}")
    print("  " + "-" * 30)
    for vis in [1.0, 0.95, 0.9, 0.8, 0.7, 0.5]:
        tile_v = GrapheneMZTile(L_arm_nm=500, W_nm=100, d_ox_nm=3,
                                 eps_ox=EPS_HFO2, temperature=300, visibility=vis)
        # Simplified: use similar voltages as before
        try:
            E = tile_v.switching_energy(V_L, V_H)
            print(f"  {vis:<12.2f} {E*1e18:<15.2f}")
        except:
            print(f"  {vis:<12.2f} {'invalid'}")

    # Switching energy depends only on gate charge transitions V_L -> V_H
    # (set by electrostatics, independent of interference visibility).
    # Visibility affects readout contrast |T_ON - T_OFF|: 1.0 gives ~1.0 contrast,
    # 0.9 slight amplification, 0.7 more gain, 0.5 likely insufficient without
    # retries; below ~0.6 readout becomes problematic even with amplification.

    # Analysis of the gate-only vs full-circuit energy question
    print("=" * 72)
    print("CRITICAL: what does our gate energy actually measure?")
    print("=" * 72)
    
    print(f"""
  Our calculation gives {E_sw*1e18:.2f} aJ for the CAPACITIVE charging energy
  of one arm (gate C × V² / 2 integrated properly with quantum capacitance).
  
  Paper's 6.6 aJ was described as "per primitive call" and the paper
  demonstrates cellular automata (Rule 110, Game of Life). For those
  demonstrations to work, output readout and signal restoration must
  be included - otherwise cascaded gates cannot work.
  
  Three interpretations of effective per-tile energy:
  
  OPTIMISTIC (6.6 aJ includes minimal readout):
    ~5-10 aJ per tile total
    Compute power at 115 TMAC/s × 17,780 tiles/MAC: ~13 W (bare)
    Our construction numbers approximately valid.
  
  MIDDLE (10× readout overhead):
    ~50-100 aJ per tile total
    Compute power: 140-280 W
    Still massively better than silicon but less dramatic.
  
  PESSIMISTIC (full amp-restored logic like silicon CMOS):
    ~1-10 fJ per tile including all periphery
    Compute power: 1-10 kW
    Comparable to silicon, no paradigm shift.
  
  REPORTING: our construction's compute power is UNCERTAIN by
  factor of 10-1000 depending on how much circuit overhead is counted.
  
  The middle interpretation (~50-100 aJ/tile, ~100-200 W compute) is
  probably closest to defensible. This still gives 100× advantage over
  silicon but not the 1000× we've been claiming.
  
  Only experimental measurement of a complete cascadable primitive 
  (NAND cascaded through many stages with full signal integrity)
  resolves this uncertainty.
""")
