#!/usr/bin/env python
"""Joint log-posterior of every chain on one sky: is a separated chain in a second mode?

Cold review 2026-12-15 (ROADMAP Step 1.3). On sky r000 the dispersed-start chain c2 (phi x 2)
stays at higher phi power than the other three chains for the whole run. The stored ``logp``
is Block 2's HMC target (psi_lensed at that moment of the sweep), so it cannot compare chains.
This rebuilds the sky exactly as ``coverage_ensemble_chain.py`` does (same seeds, same noise
draw) and evaluates, on thinned stored draws, the joint log-density over
(a_lm, phi, C_l^TT, C_L^phiphi), with C in linear units (the measure the conjugate priors use):

  log p = -chi2/2                                     (data | lensed a_lm)
          - sum_l [S_l/(2 C_l) + (l + 1/2) ln C_l]     (a_lm | C_l^TT)       } psi_lensed
          + log pi(C_l^TT)                             (flat, or InvGamma(nu/2, nu C_fid/2))
          - sum_L [S_L/(2 C_L) + (L + 1/2) ln C_L]     (phi | C_L^phiphi)
          + log pi(C_L^phiphi)                         (InvGamma(nu/2, nu C_fid/2))

up to one constant shared by all chains of the sky. Each term is reported per chain.

Self-checks printed: the rebuilt truths equal the chain file's, and chi2 / N_pix at the draws
is near 1 (a wrong noise draw would give about 2).

Login-node sized: one model build, ~4 x 72 evaluations at thin 50. Writes one npz.

Usage:
  python scripts/diagnostics/joint_logpost.py --chain0 <ensemble dir> --multi <multichain dir> \
      --sky 0 --out <file.npz> [--strict] [--thin 50]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts", "pipeline"))
sys.path.insert(0, os.path.join(REPO, "diffcmb"))

import tensorflow as tf  # noqa: E402
from coverage_ensemble_chain import (  # noqa: E402
    _STREAM_CLPP_PRIOR,
    _STREAM_CLTT_PRIOR,
    _STREAM_NOISE,
    _STREAM_TRUTH,
    _synalm_pair,
    draw_from_invgamma_prior,
)

from diffcmb import CosmologyAdvancedSampling  # noqa: E402
from diffcmb.lensing import (  # noqa: E402
    _alm_hp_to_packed,
    lens_map_tf,
    log_prob_phi_block,
)
from diffcmb.power import fiducial_spectra  # noqa: E402

# The production A_phi = 3000 ensembles (scripts/diagnostics/check_chain0_reproduces.py).
LMAX, NSIDE, NOISESIG, A_PHI, NU_PP, NU_TT = 64, 64, 30.0, 3000.0, 30.0, 30.0


def build_sky(r: int, strict: bool):
    """Model with the noisy data map of sky r, and its truths, as coverage_ensemble_chain.py."""
    model = CosmologyAdvancedSampling(
        _lmax=LMAX, _NSIDE=NSIDE, _noisesig=NOISESIG, data_mode="synthetic",
        dtype=tf.complex128, use_matrixfree_sht=True, lensing_operator="exact",
        beam_fwhm_arcmin=None, noise_map=None)
    model._ensure_tf_tensors()
    sigma_pix = 1.0 / np.sqrt(model.Ninv[model.unmasked_idx])
    cl_tt_fid, cl_pp_fid = fiducial_spectra(LMAX)
    cl_pp_fid = A_PHI * cl_pp_fid
    cl_true = (draw_from_invgamma_prior(cl_tt_fid, NU_TT, LMAX, _STREAM_CLTT_PRIOR + r)
               if strict else cl_tt_fid)
    rng_prior = np.random.default_rng(_STREAM_CLPP_PRIOR + r)
    cl_pp_true = np.zeros(LMAX)
    for ell in range(2, LMAX):
        cl_pp_true[ell] = NU_PP * cl_pp_fid[ell] / 2.0 / rng_prior.gamma(NU_PP / 2.0, scale=1.0)
    alm_hp, phi_hp = _synalm_pair(cl_true, cl_pp_true, LMAX, _STREAM_TRUTH + r)
    alm_true = _alm_hp_to_packed(alm_hp, LMAX)
    phi_true = _alm_hp_to_packed(phi_hp, LMAX)
    t_lensed = lens_map_tf(model, tf.constant(alm_true, tf.float64), phi_hp).numpy()
    rng_noise = np.random.default_rng(_STREAM_NOISE + r)
    noisy = np.zeros(model.NPIX)
    noisy[model.unmasked_idx] = t_lensed + rng_noise.normal(
        0.0, 1.0, size=len(model.unmasked_idx)) * sigma_pix
    model.prior_map = noisy
    model.prior_map_masked = tf.convert_to_tensor(noisy[model.unmasked_idx], dtype=tf.float64)
    truths = {"cl_true": cl_true, "cl_phiphi_true": cl_pp_true,
              "alm_true_packed": alm_true, "phi_true_packed": phi_true}
    return model, truths, cl_tt_fid, cl_pp_fid


def log_invgamma(c: np.ndarray, nu: float, c_fid: np.ndarray) -> float:
    """sum over l of log InvGamma(c; nu/2, nu c_fid/2), dropping the c-independent constant."""
    return float(np.sum(-(nu / 2.0 + 1.0) * np.log(c) - nu * c_fid / 2.0 / c))


def alm_prior_terms(params: np.ndarray) -> float:
    """sum_l [S_l / (2 C_l) + (l + 1/2) ln C_l]: psi_lensed's a_lm-prior part (ln C_0 = ln C_1 = 0).

    ``compute_sl_phi_np`` weights m = 0 once and m > 0 twice, as psi_lensed's ``l_weights``."""
    from diffcmb.lensing import compute_sl_phi_np
    n_lncl = LMAX - 2
    lncl = params[:n_lncl]
    s_l = compute_sl_phi_np(params[n_lncl:], LMAX)[2:LMAX]
    return float(np.sum(s_l / (2.0 * np.exp(lncl))) + np.sum((np.arange(2, LMAX) + 0.5) * lncl))


def chain_terms(model, d, thin: int, strict: bool, cl_tt_fid, cl_pp_fid) -> dict:
    """Per thinned draw: -chi2/2, a_lm prior, phi prior, C priors, total log p, chi2 / N_pix."""
    from diffcmb.lensing import psi_lensed
    n_lncl = LMAX - 2
    ell = np.arange(2, LMAX)
    out = {k: [] for k in ("lik", "alm_prior", "phi_prior", "cltt_prior", "clpp_prior",
                           "total", "chi2_per_pix")}
    for i in range(0, d["alm_samples"].shape[0], thin):
        params = d["alm_samples"][i]
        phi = d["phi_samples"][i]
        lnpp = d["cl_phiphi_samples"][i]
        p_tf = tf.constant(params, tf.float64)
        f_tf = tf.constant(phi, tf.float64)
        psi = float(psi_lensed(model, p_tf, f_tf).numpy())
        lp_phi = float(log_prob_phi_block(
            model, p_tf, f_tf, np.concatenate([[0.0, 0.0], np.exp(lnpp)])).numpy())
        phi_part = (-lp_phi - psi) + float(np.sum((ell + 0.5) * lnpp))
        alm_part = alm_prior_terms(params)
        chi2_half = psi - alm_part
        pi_tt = (log_invgamma(np.exp(params[:n_lncl]), NU_TT, cl_tt_fid[2:LMAX])
                 if strict else 0.0)
        pi_pp = log_invgamma(np.exp(lnpp), NU_PP, cl_pp_fid[2:LMAX])
        out["lik"].append(-chi2_half)
        out["alm_prior"].append(-alm_part)
        out["phi_prior"].append(-phi_part)
        out["cltt_prior"].append(pi_tt)
        out["clpp_prior"].append(pi_pp)
        out["total"].append(-psi - phi_part + pi_tt + pi_pp)
        out["chi2_per_pix"].append(2.0 * chi2_half / len(model.unmasked_idx))
    return {k: np.asarray(v) for k, v in out.items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--chain0", required=True)
    p.add_argument("--multi", required=True)
    p.add_argument("--sky", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--strict", action="store_true", help="C_l^TT carries the nu = 30 prior")
    p.add_argument("--thin", type=int, default=50)
    a = p.parse_args(argv)

    files = [os.path.join(a.chain0, f"chain_r{a.sky:03d}.npz")]
    files += sorted(f for f in glob.glob(os.path.join(a.multi, f"chain_r{a.sky:03d}_c[0-9]*.npz"))
                    if not f.endswith("_ckpt.npz"))
    model, truths, cl_tt_fid, cl_pp_fid = build_sky(a.sky, a.strict)

    res = {}
    for f in files:
        d = np.load(f)
        for k, v in truths.items():
            saved = np.asarray(d[k])
            if saved.shape != v.shape or not np.allclose(saved, v, rtol=1e-10, atol=0):
                raise SystemExit(f"{f}: rebuilt {k} differs from the chain file's; wrong settings")
        name = os.path.basename(f)[:-4]
        res[name] = chain_terms(model, d, a.thin, a.strict, cl_tt_fid, cl_pp_fid)

    ref = np.mean([np.mean(v["total"]) for v in res.values()])
    print(f"sky r{a.sky:03d} ({'strict' if a.strict else 'flat'} C_l^TT prior), thin {a.thin}; "
          f"log p relative to the mean over chains ({ref:.1f}); mean (sd) per chain")
    print(f"{'chain':16s} {'total':>16s} {'-chi2/2':>16s} {'alm|C':>16s} {'phi|Cpp':>16s} "
          f"{'pi(Ctt)':>12s} {'pi(Cpp)':>12s} {'chi2/Npix':>10s}")
    save = {}
    for name, v in res.items():
        cols = []
        for k in ("total", "lik", "alm_prior", "phi_prior"):
            m = np.mean(v[k]) - (ref if k == "total" else 0.0)
            cols.append(f"{m:9.1f} ({np.std(v[k]):5.1f})")
        cols.append(f"{np.mean(v['cltt_prior']):12.1f}")
        cols.append(f"{np.mean(v['clpp_prior']):12.1f}")
        cols.append(f"{np.mean(v['chi2_per_pix']):10.4f}")
        print(f"{name:16s} " + " ".join(cols))
        for k, arr in v.items():
            save[f"{name}_{k}"] = arr
    np.savez(a.out, files=np.array(files), thin=a.thin, strict=a.strict, **save)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
