"""How physical is the A_phi = 3000 validation regime? (cold review 2026-12-09, S3 and S4)

S4: the rms deflection of the amplified phi, against the HEALPix pixel and the
l = lmax scale. Deflections scale as sqrt(A_phi), so the amplified sky is not a
scaled copy of the physical one.

S3: figure 4(a) reports "the lensing each sky received" (+6 % at l ~ 15, -41 %
at l ~ 54). The production model lenses an unlensed sky that stops at
l = lmax - 1, so lensing moves power out of the band and nothing flows in from
l >= lmax. This script lenses the same Gaussian realizations with the
production geodesic operator (`lensing._exact_lensing_geometry`, ducc0
synthesis_general) twice:
  trunc  unlensed input truncated at lmax - 1 (the model the chains sample);
  ext    the same modes extended to ext_fac * lmax (what a sky with power
         beyond the band would do under the same band-limited phi);
and measures the in-band (l < lmax) power ratio lensed / unlensed, per bin,
on an nside_hi grid so pixel aliasing does not enter. trunc - ext is the part
of the figure-4 curve that is the band limit, not lensing.
camb  CAMB's lensed / unlensed TT with Alens = A_phi (all L of phi, no band
      limit, non-perturbative correlation-function method): an independent
      check of ext, which differs from it only by phi at L >= lmax.

Usage (login node is fine: a few minutes on 4 threads):
  PYTHONPATH=diffcmb python scripts/diagnostics/lensing_regime_amplified.py \
      --out results/analysis/review_20261209/lensing_regime_A3000.npz
"""

from __future__ import annotations

import argparse
import os
import sys

import healpy as hp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts/
import _paths  # noqa: E402,F401  (puts every script folder on sys.path)

from diffcmb.lensing import _alm_hp_to_packed, _exact_lensing_geometry  # noqa: E402

FIG4_BINS = ((2, 10), (10, 20), (20, 30), (30, 45), (45, 64))
SBC_BINS = ((2, 10), (10, 30), (30, 60), (60, 64))


def rms_deflection(cl_pp, lmax):
    """rms |grad phi| in radians for phi band-limited to L < lmax."""
    L = np.arange(2, lmax)
    return float(np.sqrt(np.sum((2 * L + 1) / (4 * np.pi) * L * (L + 1) * cl_pp[2:lmax])))


def lens_on_grid(alm_hp, lmax_hp, phi_packed, lmax, nside_hi, nthreads):
    """Lensed map of alm_hp (healpy order, lmax_hp) on an nside_hi grid, geodesic remap."""
    import ducc0

    loc = _exact_lensing_geometry(phi_packed, nside_hi, lmax,
                                  np.arange(hp.nside2npix(nside_hi)))
    return ducc0.sht.synthesis_general(
        alm=np.ascontiguousarray(alm_hp[None, :].astype(np.complex128)), spin=0,
        lmax=lmax_hp, loc=loc, epsilon=1e-10, nthreads=nthreads)[0]


def binned_percent(ratio, bins, lmax):
    """(2l+1)-weighted mean of (ratio - 1) per bin, in per cent."""
    out = []
    for lo, hi in bins:
        ell = np.arange(lo, min(hi, lmax))
        w = 2.0 * ell + 1.0
        out.append(float(np.sum(w * (ratio[ell] - 1.0)) / np.sum(w)) * 100.0)
    return np.array(out)


def transfer(cl_tt, cl_pp_amp, lmax, n_real, ext_fac, nside_hi, nthreads, seed):
    """In-band lensed/unlensed power ratios (trunc, ext) and the realized rms deflection."""
    lh, lh_ext = lmax - 1, ext_fac * lmax - 1
    cl_pp_band = np.zeros(lmax)
    cl_pp_band[2:] = cl_pp_amp[2:lmax]
    sums = {k: np.zeros(lmax) for k in ("unl", "trunc", "ext")}
    d2 = 0.0
    rng = np.random.default_rng(seed)
    for _ in range(n_real):
        np.random.seed(int(rng.integers(2**31)))
        alm_ext = hp.synalm(cl_tt[: lh_ext + 1], lmax=lh_ext, new=True)
        alm_T = hp.resize_alm(alm_ext, lh_ext, lh_ext, lh, lh)
        phi_hp = hp.synalm(cl_pp_band, lmax=lh, new=True)
        phi_packed = _alm_hp_to_packed(phi_hp, lmax)
        sums["unl"] += hp.alm2cl(alm_T)
        sums["trunc"] += hp.anafast(lens_on_grid(alm_T, lh, phi_packed, lmax, nside_hi,
                                                 nthreads), lmax=lh, iter=3)
        sums["ext"] += hp.anafast(lens_on_grid(alm_ext, lh_ext, phi_packed, lmax, nside_hi,
                                               nthreads), lmax=lh, iter=3)
        _, dth, dph = hp.alm2map_der1(phi_hp, nside_hi, lmax=lh)
        d2 += float(np.mean(dth**2 + dph**2))
    unl = np.where(sums["unl"] > 0, sums["unl"], np.inf)
    return sums["trunc"] / unl, sums["ext"] / unl, float(np.sqrt(d2 / n_real))


def camb_alens_ratio(lmax_out, a_phi):
    """CAMB lensed/unlensed TT with Alens = a_phi, or None if CAMB refuses."""
    import camb

    from diffcmb.power import LCDM_PARAMS

    p = LCDM_PARAMS
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=p[0], ombh2=p[1], omch2=p[2], mnu=p[3], omk=p[4], tau=p[5])
    pars.InitPower.set_params(As=2e-9, ns=0.965, r=0)
    pars.set_for_lmax(max(lmax_out + 500, 1000), lens_potential_accuracy=1)
    pars.Alens = float(a_phi)
    try:
        pw = camb.get_results(pars).get_cmb_power_spectra(pars, CMB_unit="muK", raw_cl=True)
    except Exception as exc:  # noqa: BLE001 -- report and carry on without the check
        print(f"  CAMB Alens = {a_phi} failed: {exc}")
        return None
    unl = pw["unlensed_scalar"][:lmax_out, 0]
    lens = pw["lensed_scalar"][:lmax_out, 0]
    return np.where(unl > 0, lens / np.where(unl > 0, unl, 1.0), 1.0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lmax", type=int, default=64)
    p.add_argument("--phi_amplitude", type=float, default=3000.0)
    p.add_argument("--n_real", type=int, default=16)
    p.add_argument("--ext_fac", type=int, default=3)
    p.add_argument("--nside_hi", type=int, default=256)
    p.add_argument("--nthreads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 4)))
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--no_camb", action="store_true")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)

    from diffcmb.power import fiducial_spectra

    lmax = a.lmax
    cl_tt, _ = fiducial_spectra(a.ext_fac * lmax)
    _, cl_pp = fiducial_spectra(lmax)
    cl_pp_amp = a.phi_amplitude * cl_pp

    rms_th = rms_deflection(cl_pp_amp, lmax)
    pix = hp.nside2resol(lmax)
    print(f"A_phi = {a.phi_amplitude:g}, lmax = nside = {lmax}")
    print(f"  rms deflection (theory, L < {lmax}): {np.degrees(rms_th) * 60:.1f} arcmin "
          f"= {np.degrees(rms_th):.3f} deg; physical (A_phi = 1): "
          f"{np.degrees(rms_deflection(cl_pp, lmax)) * 60:.2f} arcmin")
    print(f"  HEALPix pixel at nside {lmax}: {np.degrees(pix) * 60:.1f} arcmin "
          f"(rms / pixel = {rms_th / pix:.2f}); half-wavelength at l = {lmax}: "
          f"{180.0 / lmax:.2f} deg (rms / that = {np.degrees(rms_th) / (180.0 / lmax):.2f})")

    r_trunc, r_ext, rms_real = transfer(cl_tt, cl_pp_amp, lmax, a.n_real, a.ext_fac,
                                        a.nside_hi, a.nthreads, a.seed)
    print(f"  realized rms deflection over {a.n_real} skies: "
          f"{np.degrees(rms_real) * 60:.1f} arcmin")
    r_camb = None if a.no_camb else camb_alens_ratio(lmax, a.phi_amplitude)

    out = {"rms_deflection_rad": rms_th, "rms_deflection_realized_rad": rms_real,
           "pixel_rad": pix, "ratio_trunc": r_trunc, "ratio_ext": r_ext,
           "phi_amplitude": a.phi_amplitude, "lmax": lmax, "n_real": a.n_real}
    if r_camb is not None:
        out["ratio_camb"] = r_camb
    for name, bins in (("fig4", FIG4_BINS), ("sbc", SBC_BINS)):
        cols = {"trunc": binned_percent(r_trunc, bins, lmax),
                "ext": binned_percent(r_ext, bins, lmax)}
        if r_camb is not None:
            cols["camb"] = binned_percent(r_camb, bins, lmax)
        print(f"\n  in-band (lensed/unlensed - 1) in %, (2l+1)-weighted, {name} bins")
        print("  bin        " + "".join(f"{k:>9s}" for k in cols) + "   trunc-ext")
        for i, (lo, hi) in enumerate(bins):
            print(f"  [{lo:2d},{min(hi, lmax):2d})    "
                  + "".join(f"{cols[k][i]:9.2f}" for k in cols)
                  + f"   {cols['trunc'][i] - cols['ext'][i]:9.2f}")
        for k, v in cols.items():
            out[f"binned_{name}_{k}"] = v
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        np.savez(a.out, **out)
        print(f"\nwrote {a.out}")
    return out


if __name__ == "__main__":
    main()
