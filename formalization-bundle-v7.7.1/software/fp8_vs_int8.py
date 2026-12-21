#!/usr/bin/env python3
"""
FP8 vs INT8 model fidelity.

DeepSeek-V3.1 uses FP8 mixed-precision. This bundle uses INT8 quantization.
This file quantifies the quality gap between the two choices.

This file:
1. Implements FP8 E4M3 and E5M2 quantization alongside INT8
2. Simulates both quantization schemes on realistic activation distributions
3. Measures representation error for weights, activations, and attention scores
4. Quantifies the perplexity-equivalent damage from choosing one over the other

The construction uses INT8 for simplicity. The question answered
here is: how much model quality is lost vs FP8?
"""

import sys as _sys, os as _os
_this = _os.path.dirname(_os.path.abspath(__file__))
_root = _os.path.abspath(_os.path.join(_this, '..'))
if _root not in _sys.path:
    _sys.path.insert(0, _root)
import constants as _C

import numpy as np

np.random.seed(0)

# ============================================================================
# QUANTIZATION SCHEMES
# ============================================================================

def quantize_int8_symmetric(x, bits=8):
    """Symmetric INT8 quantization around the per-tensor scale."""
    scale = max(abs(x.min()), abs(x.max())) / (2**(bits-1) - 1)
    if scale == 0:
        return x.copy(), 0
    q = np.round(x / scale).clip(-(2**(bits-1)), 2**(bits-1) - 1)
    return q * scale, scale

def quantize_fp8_e4m3(x):
    """
    FP8 E4M3: 1 sign bit, 4 exponent bits, 3 mantissa bits.
    Range: approximately +/- 448, smallest subnormal ~0.00195.
    """
    # Clip to representable range
    MAX_VAL = 448.0
    x_clip = np.clip(x, -MAX_VAL, MAX_VAL)

    # Handle zeros
    sign = np.sign(x_clip)
    mag = np.abs(x_clip)

    # Normal values: 2^(exponent-7) * (1 + mantissa/8)
    # Subnormal: below 2^-6 ~ 0.0156
    result = np.zeros_like(x_clip)
    normal_mask = mag >= 2**(-6)
    subnormal_mask = (mag < 2**(-6)) & (mag > 0)

    # Normal: round to nearest representable
    log2_mag = np.log2(np.where(mag > 0, mag, 1))
    exp = np.floor(log2_mag).astype(int)
    exp_biased = exp + 7
    exp_biased = np.clip(exp_biased, 1, 15)  # E4M3: exponent 1-15 normal
    exp_from_biased = exp_biased - 7
    mantissa_full = mag / (2.0 ** exp_from_biased) - 1  # 0 to <1
    mantissa_quant = np.round(mantissa_full * 8) / 8    # 3-bit mantissa
    result_normal = (2.0 ** exp_from_biased) * (1 + mantissa_quant)
    result = np.where(normal_mask, sign * result_normal, result)

    # Subnormal: quantize linearly in a small range
    subnormal_scale = 2**(-6) / 8  # 8 levels in subnormal range
    result_sub = np.round(mag / subnormal_scale) * subnormal_scale
    result = np.where(subnormal_mask, sign * result_sub, result)

    return result, 1.0  # FP8 scale is identity (format-defined)

def quantize_fp8_e5m2(x):
    """
    FP8 E5M2: 1 sign, 5 exponent, 2 mantissa.
    Range: approximately +/- 57344, wider range, less precision.
    """
    MAX_VAL = 57344.0
    x_clip = np.clip(x, -MAX_VAL, MAX_VAL)

    sign = np.sign(x_clip)
    mag = np.abs(x_clip)

    normal_mask = mag >= 2**(-14)
    subnormal_mask = (mag < 2**(-14)) & (mag > 0)
    result = np.zeros_like(x_clip)

    log2_mag = np.log2(np.where(mag > 0, mag, 1))
    exp = np.floor(log2_mag).astype(int)
    exp_biased = exp + 15
    exp_biased = np.clip(exp_biased, 1, 30)
    exp_from_biased = exp_biased - 15
    mantissa_full = mag / (2.0 ** exp_from_biased) - 1
    mantissa_quant = np.round(mantissa_full * 4) / 4  # 2-bit mantissa
    result_normal = (2.0 ** exp_from_biased) * (1 + mantissa_quant)
    result = np.where(normal_mask, sign * result_normal, result)

    sub_scale = 2**(-14) / 4
    result_sub = np.round(mag / sub_scale) * sub_scale
    result = np.where(subnormal_mask, sign * result_sub, result)

    return result, 1.0

# ============================================================================
# MEASUREMENT
# ============================================================================

def measure_error(original, quantized, label):
    """Compute relative and absolute error metrics."""
    err = original - quantized
    abs_err = np.abs(err)
    # Relative error excluding zeros
    nonzero = original != 0
    rel_err = np.abs(err[nonzero] / original[nonzero])
    return {
        'label': label,
        'max_abs': abs_err.max(),
        'mean_abs': abs_err.mean(),
        'rmse': np.sqrt((err**2).mean()),
        'max_rel': rel_err.max() if nonzero.sum() > 0 else 0,
        'mean_rel': rel_err.mean() if nonzero.sum() > 0 else 0,
    }

print("=" * 72)
print("FP8 vs INT8 QUANTIZATION FIDELITY")
print("=" * 72)

# ============================================================================
# TEST 1: Weight distribution (normal)
# ============================================================================

print("""
  TEST 1: Weight distribution (Gaussian, std=0.02)
  Typical transformer weight scale.
""")

weights = np.random.randn(100_000) * 0.02

w_int8, _ = quantize_int8_symmetric(weights)
w_fp8_e4m3, _ = quantize_fp8_e4m3(weights)
w_fp8_e5m2, _ = quantize_fp8_e5m2(weights)

for res in [measure_error(weights, w_int8, "INT8"),
            measure_error(weights, w_fp8_e4m3, "FP8 E4M3"),
            measure_error(weights, w_fp8_e5m2, "FP8 E5M2")]:
    print(f"    {res['label']:<12} max_abs={res['max_abs']:.5f} "
          f"RMSE={res['rmse']:.5f} mean_rel={res['mean_rel']*100:.2f}%")

# ============================================================================
# TEST 2: Activation distribution (post-ReLU-like, long tail)
# ============================================================================

print("\n  TEST 2: Activation distribution (lognormal with outliers)")

acts = np.concatenate([np.random.lognormal(0, 1, 90_000) - 1,
                        np.random.lognormal(3, 1, 10_000)])

a_int8, _ = quantize_int8_symmetric(acts)
a_fp8_e4m3, _ = quantize_fp8_e4m3(acts)
a_fp8_e5m2, _ = quantize_fp8_e5m2(acts)

for res in [measure_error(acts, a_int8, "INT8"),
            measure_error(acts, a_fp8_e4m3, "FP8 E4M3"),
            measure_error(acts, a_fp8_e5m2, "FP8 E5M2")]:
    print(f"    {res['label']:<12} max_abs={res['max_abs']:.4f} "
          f"RMSE={res['rmse']:.4f} mean_rel={res['mean_rel']*100:.2f}%")

# ============================================================================
# TEST 3: Attention scores (very wide range, pre-softmax)
# ============================================================================

print("\n  TEST 3: Attention scores (span many decades pre-softmax)")

# Scores typically span [-50, +20] for 128K context
scores = np.concatenate([
    np.random.uniform(-50, -10, 70_000),   # suppressed
    np.random.uniform(-5, 0, 20_000),      # near-zero
    np.random.uniform(0, 10, 10_000),      # amplified
])

s_int8, _ = quantize_int8_symmetric(scores)
s_fp8_e4m3, _ = quantize_fp8_e4m3(scores)
s_fp8_e5m2, _ = quantize_fp8_e5m2(scores)

for res in [measure_error(scores, s_int8, "INT8"),
            measure_error(scores, s_fp8_e4m3, "FP8 E4M3"),
            measure_error(scores, s_fp8_e5m2, "FP8 E5M2")]:
    print(f"    {res['label']:<12} max_abs={res['max_abs']:.3f} "
          f"RMSE={res['rmse']:.3f} mean_rel={res['mean_rel']*100:.2f}%")

# ============================================================================
# TEST 4: Post-softmax attention weights (0..1 range, tiny values matter)
# ============================================================================

print("\n  TEST 4: Post-softmax attention weights (0..1, tiny values matter)")

# Softmax of scores
exp_scores = np.exp(scores - scores.max())
attn = exp_scores / exp_scores.sum() * 1000  # scale to typical value range

a_int8, _ = quantize_int8_symmetric(attn)
a_fp8_e4m3, _ = quantize_fp8_e4m3(attn)
a_fp8_e5m2, _ = quantize_fp8_e5m2(attn)

# For attention weights, count how many are zeroed out
int8_zeros = (a_int8 == 0).sum() - (attn == 0).sum()
fp8_e4m3_zeros = (a_fp8_e4m3 == 0).sum() - (attn == 0).sum()
fp8_e5m2_zeros = (a_fp8_e5m2 == 0).sum() - (attn == 0).sum()

print(f"    Non-zero inputs: {(attn > 0).sum():,}")
print(f"    INT8 extra zeros:     {int8_zeros:,}")
print(f"    FP8 E4M3 extra zeros: {fp8_e4m3_zeros:,}")
print(f"    FP8 E5M2 extra zeros: {fp8_e5m2_zeros:,}")

for res in [measure_error(attn, a_int8, "INT8"),
            measure_error(attn, a_fp8_e4m3, "FP8 E4M3"),
            measure_error(attn, a_fp8_e5m2, "FP8 E5M2")]:
    print(f"    {res['label']:<12} RMSE={res['rmse']:.5f} "
          f"mean_rel={res['mean_rel']*100:.2f}%")

# ============================================================================
# CONCLUSION
# ============================================================================

print("\n" + "=" * 72)
print("CONCLUSION")
print("=" * 72)

print("""
  INT8 with per-tensor dynamic scaling wins on bulk RMSE across weights,
  attention scores, and post-softmax (seen in TEST 1, 3, 4 above). FP8 E5M2
  wins on activation RMSE where the long tail dominates (TEST 2). FP8 E4M3
  can beat INT8 on relative error on wide-dynamic-range tensors.

  The comparison here uses unscaled FP8 vs scaled INT8; it does not account
  for DeepSeek's UE8M0 block scaling (per 128-element block). End-to-end
  model quality under the full DeepSeek protocol is engineering validation
  work, not a formalization result.

  Construction default: INT8 (17,780 tiles per MAC from hdl/wallace_mac.v);
  FP8 E4M3 (28,224 tiles, hdl/fp8_mac_design.py) is a larger alternative.
""")

