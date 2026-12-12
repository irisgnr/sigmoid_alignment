"""
Differentiable Correlation Functions: ξ(r), ω(r), η(r)

This module provides differentiable estimators for:
- ξ(r): galaxy position-position correlation
- ω(r): galaxy position-orientation correlation
- η(r): galaxy orientation-orientation correlation

All estimators use pre-computed neighbor pairs (via KDTree) for efficiency,
with gradients flowing through weights (for ξ) or orientations (for ω, η).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

# Neighbor Pair Construction (not differentiable, computed once)


def build_neighbor_pairs(
    pos: np.ndarray, r_max: float, box_size: float = 250.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build neighbor pair list using scipy KDTree.

    Args:
        pos: [N, 3] galaxy positions
        r_max: maximum separation to consider
        box_size: simulation box size for periodic boundary conditions

    Returns:
        i_idx, j_idx: arrays of pair indices (both directions included)
    """
    tree = cKDTree(pos, boxsize=box_size)
    pairs = tree.query_pairs(r_max, output_type="ndarray")

    if len(pairs) == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    # Include both (i,j) and (j,i) pairs
    i_idx = np.concatenate([pairs[:, 0], pairs[:, 1]])
    j_idx = np.concatenate([pairs[:, 1], pairs[:, 0]])

    return i_idx.astype(np.int32), j_idx.astype(np.int32)



@jax.jit
def get_pi(pos_i, pos_j):
    # pos_i and pos_j are in xyz coordinates
    L = (pos_i + pos_j) / 2
    L_norm = jnp.linalg.norm(L, axis=-1)
    r_parallel = jnp.sum( (pos_j - pos_i) * L, axis=1) / L_norm
    return r_parallel


# projected position-shape correlation function w_g+

@partial(jax.jit, static_argnums=(4, 5, 6))
def compute_wgplus_sneh(
    pos: jnp.ndarray,
    orientations: jnp.ndarray,
    i_idx: jnp.ndarray,
    j_idx: jnp.ndarray,
    rp_bins: tuple,
    pi_bins: tuple,
    box_size: float = 250.0,
) -> jnp.ndarray:
    """
    Differentiable ω(r) estimator.

    ω(r) = <(n̂ · r̂)²> - 1/3
    w_g+(r_p) = integral of omega(r, Pi) over Pi from -Pi_max to Pi_max

    Differentiable w.r.t. orientations, which depend on IA parameters
    (μ_cen, μ_sat) through Dimroth-Watson sampling.

    Args:
        pos: [N, 3] galaxy positions (fixed) (in xyz coordinates)
        orientations: [N, 3] galaxy orientation vectors (differentiable)
        i_idx, j_idx: pre-computed neighbor pair indices
        r_bins: tuple of bin edges
        box_size: simulation box size

    Returns:
        w_g+: [n_bins] correlation function values
    """
    rp_bins_arr = jnp.array(rp_bins)
    n_rp_bins = len(rp_bins) - 1

    pi_bins_arr = jnp.array(pi_bins)
    n_pi_bins = len(pi_bins) - 1

    # Normalize orientation vectors
    ori_norm = orientations / (
        jnp.linalg.norm(orientations, axis=-1, keepdims=True) + 1e-12
    )

    # find PI and r_p distances
    # ra, dec, r_lookback = pos[:,0], pos[:,1], pos[:,2]
    # Pi = r_lookback[j_idx] - r_lookback[i_idx]

    # ra, dec, r_lookback = pos[:,0], pos[:,1], pos[:,2]
    # Pi = r_lookback[j_idx] - r_lookback[i_idx]

    # x = r_lookback*jnp.cos(dec*jnp.pi/180)*jnp.cos(ra*jnp.pi/180)
    # y = r_lookback*jnp.cos(dec*jnp.pi/180)*jnp.sin(ra*jnp.pi/180)
    # z = r_lookback*jnp.sin(dec*jnp.pi/180)
    # x_diff, y_diff, z_diff = (x[j_idx] - x[i_idx]), (y[j_idx] - y[i_idx]), (z[j_idx] - z[i_idx])
    # d_tot = jnp.sqrt(x_diff**2 + y_diff**2 + z_diff**2)
    # r_vec = jnp.zeros((len(x_diff), 3))
    # r_vec = r_vec.at[:,0].set(x_diff)
    # r_vec = r_vec.at[:,1].set(y_diff)
    # r_vec = r_vec.at[:,2].set(z_diff)
    # r_p = jnp.sqrt(d_tot**2 - Pi**2)

    # find PI and r_p distances
    Pi = get_pi(pos[i_idx], pos[j_idx])
    diff = pos[j_idx] - pos[i_idx]
    d_tot = jnp.sqrt(diff[:,0]**2 + diff[:,1]**2 + diff[:,2]**2)

    r_p = jnp.sqrt(d_tot**2 - Pi**2)

    # Unit separation vector
    r = d_tot
    r_hat = diff / (r[:, None] + 1e-12)

    # Position-orientation alignment: a_ij = (n̂_i · r̂_ij)²
    cos_theta = jnp.sum(ori_norm[i_idx] * r_hat, axis=-1)
    alignment = cos_theta**2

    # Bin assignment
    rp_bin_idx = jnp.searchsorted(rp_bins_arr, r_p, side="right") - 1
    rp_bin_idx = jnp.clip(rp_bin_idx, 0, n_rp_bins - 1)

    pi_bin_idx = jnp.searchsorted(pi_bins_arr, Pi, side="right") - 1
    pi_bin_idx = jnp.clip(pi_bin_idx, 0, n_pi_bins - 1)

    # Mask out pairs outside bin range
    # valid_mask_rp = (r_p >= rp_bins_arr[0]) & (r_p < rp_bins_arr[-1])
    # valid_mask_pi = (Pi >= pi_bins_arr[0]) & (Pi < pi_bins_arr[-1])
    valid_mask = (r_p >= rp_bins_arr[0]) & (r_p < rp_bins_arr[-1]) & (Pi >= pi_bins_arr[0]) & (Pi < pi_bins_arr[-1])
    alignment = jnp.where(valid_mask, alignment, 0.0)
    valid_count = valid_mask.astype(jnp.float32)

    # Sum alignments and counts per bin
    alignment_sum = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(alignment)
    pair_counts = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(valid_count)

    # ω(r) = <a_ij> - 1/3
    omega = (alignment_sum / (pair_counts + 1e-30)) - (1.0 / 3.0)

    # integrate to get w_g+
    delta_pi = pi_bins_arr[1] - pi_bins_arr[0] 
    # 2. Integrate out the Pi axis (axis=1) using the trapezoidal rule
    # Multiply by 2 to account for both negative and positive Pi directions
    w_g_plus = jnp.sum(omega, axis=1) * delta_pi
    # w_g_plus = 2 * jnp.trapezoid(omega, dx=delta_pi, axis=1)

    return w_g_plus


# WRONG
@partial(jax.jit, static_argnums=(7, 8, 9))
def compute_wgplus_with_randoms(
    pos: jnp.ndarray,
    pos_rand: jnp.ndarray,
    orientations: jnp.ndarray,
    i_idx: jnp.ndarray,
    j_idx: jnp.ndarray,
    i_rand: jnp.ndarray,
    j_shape: jnp.ndarray,
    rp_bins: tuple,
    pi_bins: tuple,
    box_size: float = 250.0,
) -> jnp.ndarray:
    """
    Differentiable ω(r) estimator.

    ω(r) = <(n̂ · r̂)²> - 1/3
    w_g+(r_p) = integral of omega(r, Pi) over Pi from -Pi_max to Pi_max

    Differentiable w.r.t. orientations, which depend on IA parameters
    (μ_cen, μ_sat) through Dimroth-Watson sampling.

    Args:
        pos: [N, 3] galaxy positions (fixed) (in xyz coordinates)
        orientations: [N, 3] galaxy orientation vectors (differentiable)
        i_idx, j_idx: pre-computed neighbor pair indices
        r_bins: tuple of bin edges
        box_size: simulation box size

    Returns:
        w_g+: [n_bins] correlation function values
    """
    rp_bins_arr = jnp.array(rp_bins)
    n_rp_bins = len(rp_bins) - 1

    pi_bins_arr = jnp.array(pi_bins)
    n_pi_bins = len(pi_bins) - 1

    # Normalize orientation vectors
    ori_norm = orientations / (
        jnp.linalg.norm(orientations, axis=-1, keepdims=True) + 1e-12
    )

    # find PI and r_p distances
    # ra, dec, r_lookback = pos[:,0], pos[:,1], pos[:,2]
    # Pi = r_lookback[j_idx] - r_lookback[i_idx]

    # ra, dec, r_lookback = pos[:,0], pos[:,1], pos[:,2]
    # Pi = r_lookback[j_idx] - r_lookback[i_idx]

    # x = r_lookback*jnp.cos(dec*jnp.pi/180)*jnp.cos(ra*jnp.pi/180)
    # y = r_lookback*jnp.cos(dec*jnp.pi/180)*jnp.sin(ra*jnp.pi/180)
    # z = r_lookback*jnp.sin(dec*jnp.pi/180)
    # x_diff, y_diff, z_diff = (x[j_idx] - x[i_idx]), (y[j_idx] - y[i_idx]), (z[j_idx] - z[i_idx])
    # d_tot = jnp.sqrt(x_diff**2 + y_diff**2 + z_diff**2)
    # r_vec = jnp.zeros((len(x_diff), 3))
    # r_vec = r_vec.at[:,0].set(x_diff)
    # r_vec = r_vec.at[:,1].set(y_diff)
    # r_vec = r_vec.at[:,2].set(z_diff)
    # r_p = jnp.sqrt(d_tot**2 - Pi**2)

    # find PI and r_p distances
    Pi = get_pi(pos[i_idx], pos[j_idx])
    Pi_rand = get_pi(pos_rand[i_rand], pos[j_shape])
    diff = pos[j_idx] - pos[i_idx]
    diff_rand = pos[j_shape] - pos_rand[i_rand]
    d_tot = jnp.sqrt(diff[:,0]**2 + diff[:,1]**2 + diff[:,2]**2)
    d_tot_rand = jnp.sqrt(diff_rand[:,0]**2 + diff_rand[:,1]**2 + diff_rand[:,2]**2)

    r_p = jnp.sqrt(d_tot**2 - Pi**2)
    r_p_rand = jnp.sqrt(d_tot_rand**2 - Pi_rand**2)

    # Unit separation vector
    r_hat = diff / (d_tot[:, None] + 1e-12)
    r_hat_rand = diff_rand / (d_tot_rand[:, None] + 1e-12)

    # Position-orientation alignment: a_ij = (n̂_i · r̂_ij)²
    cos_theta = jnp.sum(ori_norm[i_idx] * r_hat, axis=-1)
    alignment = cos_theta**2

    cos_theta_rand = jnp.sum(ori_norm[j_shape] * r_hat_rand, axis=-1)
    alignment_rand = cos_theta_rand**2

    # Bin assignment
    rp_bin_idx = jnp.searchsorted(rp_bins_arr, r_p, side="right") - 1
    rp_bin_idx = jnp.clip(rp_bin_idx, 0, n_rp_bins - 1)

    pi_bin_idx = jnp.searchsorted(pi_bins_arr, Pi, side="right") - 1
    pi_bin_idx = jnp.clip(pi_bin_idx, 0, n_pi_bins - 1)

    rp_bin_idx_rand = jnp.searchsorted(rp_bins_arr, r_p_rand, side="right") - 1
    rp_bin_idx_rand = jnp.clip(rp_bin_idx_rand, 0, n_rp_bins - 1)

    pi_bin_idx_rand = jnp.searchsorted(pi_bins_arr, Pi_rand, side="right") - 1
    pi_bin_idx_rand = jnp.clip(pi_bin_idx_rand, 0, n_pi_bins - 1)

    # Mask out pairs outside bin range
    # valid_mask_rp = (r_p >= rp_bins_arr[0]) & (r_p < rp_bins_arr[-1])
    # valid_mask_pi = (Pi >= pi_bins_arr[0]) & (Pi < pi_bins_arr[-1])
    valid_mask = (r_p >= rp_bins_arr[0]) & (r_p < rp_bins_arr[-1]) & (Pi >= pi_bins_arr[0]) & (Pi < pi_bins_arr[-1])
    valid_mask_rand = (r_p_rand >= rp_bins_arr[0]) & (r_p_rand < rp_bins_arr[-1]) & (Pi_rand >= pi_bins_arr[0]) & (Pi_rand < pi_bins_arr[-1])
    alignment = jnp.where(valid_mask, alignment, 0.0)
    valid_count = valid_mask.astype(jnp.float32)
    alignment_rand = jnp.where(valid_mask_rand, alignment_rand, 0.0)
    valid_count_rand = valid_mask_rand.astype(jnp.float32)

    # Sum alignments and counts per bin
    alignment_sum = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(alignment)
    pair_counts = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(valid_count)

    alignment_sum_rand = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx_rand, pi_bin_idx_rand].add(alignment_rand)
    pair_counts_rand = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx_rand, pi_bin_idx_rand].add(valid_count_rand)

    # ω(r) = <a_ij> - 1/3
    omega = (alignment_sum / (pair_counts + 1e-30)) - (1.0 / 3.0) - (alignment_sum_rand / (pair_counts_rand + 1e-30))

    # integrate to get w_g+
    delta_pi = pi_bins_arr[1] - pi_bins_arr[0] 
    # 2. Integrate out the Pi axis (axis=1) using the trapezoidal rule
    # Multiply by 2 to account for both negative and positive Pi directions
    w_g_plus = jnp.sum(omega, axis=1) * delta_pi
    # w_g_plus = 2 * jnp.trapezoid(omega, dx=delta_pi, axis=1)

    return w_g_plus


# ξ(r): Galaxy Position-Position Correlation


@partial(jax.jit, static_argnums=(4, 5))
def compute_xi(
    pos: jnp.ndarray,
    weights: jnp.ndarray,
    i_idx: jnp.ndarray,
    j_idx: jnp.ndarray,
    r_bins: tuple,
    box_size: float = 250.0,
) -> jnp.ndarray:
    """
    Differentiable ξ(r) estimator.

    ξ(r) = DD(r) / RR(r) - 1

    Differentiable w.r.t. weights, which depend on HOD parameters
    through Ncen and Nsat.

    Args:
        pos: [N, 3] galaxy positions (fixed)
        weights: [N] galaxy occupation weights (differentiable)
        i_idx, j_idx: pre-computed neighbor pair indices
        r_bins: tuple of bin edges
        box_size: simulation box size

    Returns:
        xi: [n_bins] correlation function values
    """
    r_bins_arr = jnp.array(r_bins)
    n_bins = len(r_bins) - 1

    # Compute separations with periodic boundary conditions
    diff = pos[j_idx] - pos[i_idx]
    diff = jnp.where(diff > box_size / 2, diff - box_size, diff)
    diff = jnp.where(diff < -box_size / 2, diff + box_size, diff)
    r = jnp.linalg.norm(diff, axis=-1)

    # Weighted pair counts (differentiable)
    w_pairs = weights[i_idx] * weights[j_idx]

    # Bin assignment
    bin_idx = jnp.searchsorted(r_bins_arr, r, side="right") - 1
    bin_idx = jnp.clip(bin_idx, 0, n_bins - 1)

    # Mask out pairs outside bin range
    valid_mask = (r >= r_bins_arr[0]) & (r < r_bins_arr[-1])
    w_pairs = jnp.where(valid_mask, w_pairs, 0.0)

    # DD: weighted pair counts per bin
    DD = jnp.zeros(n_bins).at[bin_idx].add(w_pairs)

    # RR: analytic expectation for uniform distribution
    total_weight = jnp.sum(weights)
    weight_sq_sum = jnp.sum(weights**2)
    N_eff_pairs = total_weight**2 - weight_sq_sum

    V_shells = (4.0 / 3.0) * jnp.pi * (r_bins_arr[1:] ** 3 - r_bins_arr[:-1] ** 3)
    V_total = box_size**3
    RR = N_eff_pairs * (V_shells / V_total)

    # ξ(r) = DD/RR - 1
    xi = DD / (RR + 1e-30) - 1.0

    return xi


# ω(r): Galaxy Position-Orientation Correlation


@partial(jax.jit, static_argnums=(4, 5))
def compute_omega(
    pos: jnp.ndarray,
    orientations: jnp.ndarray,
    i_idx: jnp.ndarray,
    j_idx: jnp.ndarray,
    r_bins: tuple,
    box_size: float = 250.0,
) -> jnp.ndarray:
    """
    Differentiable ω(r) estimator.

    ω(r) = <(n̂ · r̂)²> - 1/3

    Differentiable w.r.t. orientations, which depend on IA parameters
    (μ_cen, μ_sat) through Dimroth-Watson sampling.

    Args:
        pos: [N, 3] galaxy positions (fixed)
        orientations: [N, 3] galaxy orientation vectors (differentiable)
        i_idx, j_idx: pre-computed neighbor pair indices
        r_bins: tuple of bin edges
        box_size: simulation box size

    Returns:
        omega: [n_bins] correlation function values
    """
    r_bins_arr = jnp.array(r_bins)
    n_bins = len(r_bins) - 1

    # Normalize orientation vectors
    ori_norm = orientations / (
        jnp.linalg.norm(orientations, axis=-1, keepdims=True) + 1e-12
    )

    # Compute separations with periodic boundary conditions
    diff = pos[j_idx] - pos[i_idx]
    diff = jnp.where(diff > box_size / 2, diff - box_size, diff)
    diff = jnp.where(diff < -box_size / 2, diff + box_size, diff)
    r = jnp.linalg.norm(diff, axis=-1)

    # Unit separation vector
    r_hat = diff / (r[:, None] + 1e-12)

    # Position-orientation alignment: a_ij = (n̂_i · r̂_ij)²
    cos_theta = jnp.sum(ori_norm[i_idx] * r_hat, axis=-1)
    alignment = cos_theta**2

    # Bin assignment
    bin_idx = jnp.searchsorted(r_bins_arr, r, side="right") - 1
    bin_idx = jnp.clip(bin_idx, 0, n_bins - 1)

    # Mask out pairs outside bin range
    valid_mask = (r >= r_bins_arr[0]) & (r < r_bins_arr[-1])
    alignment = jnp.where(valid_mask, alignment, 0.0)
    valid_count = valid_mask.astype(jnp.float32)

    # Sum alignments and counts per bin
    alignment_sum = jnp.zeros(n_bins).at[bin_idx].add(alignment)
    pair_counts = jnp.zeros(n_bins).at[bin_idx].add(valid_count)

    # ω(r) = <a_ij> - 1/3
    omega = (alignment_sum / (pair_counts + 1e-30)) - (1.0 / 3.0)

    return omega


# η(r): Galaxy Orientation-Orientation Correlation


@partial(jax.jit, static_argnums=(4, 5))
def compute_eta(
    pos: jnp.ndarray,
    orientations: jnp.ndarray,
    i_idx: jnp.ndarray,
    j_idx: jnp.ndarray,
    r_bins: tuple,
    box_size: float = 250.0,
) -> jnp.ndarray:
    """
    Differentiable η(r) estimator.

    η(r) = <(n̂_i · n̂_j)²> - 1/3

    Differentiable w.r.t. orientations, which depend on IA parameters
    (μ_cen, μ_sat) through Dimroth-Watson sampling.

    Args:
        pos: [N, 3] galaxy positions (fixed)
        orientations: [N, 3] galaxy orientation vectors (differentiable)
        i_idx, j_idx: pre-computed neighbor pair indices
        r_bins: tuple of bin edges
        box_size: simulation box size

    Returns:
        eta: [n_bins] correlation function values
    """
    r_bins_arr = jnp.array(r_bins)
    n_bins = len(r_bins) - 1

    # Normalize orientation vectors
    ori_norm = orientations / (
        jnp.linalg.norm(orientations, axis=-1, keepdims=True) + 1e-12
    )

    # Compute separations with periodic boundary conditions
    diff = pos[j_idx] - pos[i_idx]
    diff = jnp.where(diff > box_size / 2, diff - box_size, diff)
    diff = jnp.where(diff < -box_size / 2, diff + box_size, diff)
    r = jnp.linalg.norm(diff, axis=-1)

    # Orientation-orientation alignment: a_ij = (n̂_i · n̂_j)²
    cos_theta = jnp.sum(ori_norm[i_idx] * ori_norm[j_idx], axis=-1)
    alignment = cos_theta**2

    # Bin assignment
    bin_idx = jnp.searchsorted(r_bins_arr, r, side="right") - 1
    bin_idx = jnp.clip(bin_idx, 0, n_bins - 1)

    # Mask out pairs outside bin range
    valid_mask = (r >= r_bins_arr[0]) & (r < r_bins_arr[-1])
    alignment = jnp.where(valid_mask, alignment, 0.0)
    valid_count = valid_mask.astype(jnp.float32)

    # Sum alignments and counts per bin
    alignment_sum = jnp.zeros(n_bins).at[bin_idx].add(alignment)
    pair_counts = jnp.zeros(n_bins).at[bin_idx].add(valid_count)

    # η(r) = <a_ij> - 1/3
    eta = (alignment_sum / (pair_counts + 1e-30)) - (1.0 / 3.0)

    return eta


# Validation against Halotools

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from diffHOD_IA import diffHOD_IA
    from diffHOD_IA_utils import mask_bad_halocat
    from halotools.mock_observables import ed_3d, ee_3d, tpcf
    from halotools.sim_manager import CachedHaloCatalog

    print("=" * 70)
    print("Validation: Differentiable Correlations vs Halotools")
    print("=" * 70)

    # Load halo catalog
    print("\nLoading Bolshoi-Planck halo catalog...")
    halocat = CachedHaloCatalog(
        simname="bolplanck",
        halo_finder="rockstar",
        redshift=0,
        version_name="halotools_v0p4",
    )
    mask_bad_halocat(halocat)
    subcat = halocat.halo_table[
        [
            "halo_id",
            "halo_upid",
            "halo_mvir",
            "halo_x",
            "halo_y",
            "halo_z",
            "halo_axisA_x",
            "halo_axisA_y",
            "halo_axisA_z",
            "halo_rvir",
            "halo_hostid",
            "halo_b_to_a",
        ]
    ]

    # Generate galaxy catalog
    print("\nGenerating galaxy catalog...")
    TARGET_PARAMS = np.asarray([0.78, 0.33, 12.54, 0.26, 12.68, 13.48, 1.0])
    SEED = 0
    BOX_SIZE = 250.0

    builder = diffHOD_IA(
        subcat=subcat,
        params=TARGET_PARAMS,
        do_discrete=True,
        do_nfw_fallback=True,
        seed=SEED,
        alignment_model="radial",
        alignment_strength="constant",
        relaxed=False,
        tau=0.1,
        Nmax_sat=256,
        t_rank=0.5,
    )

    catalog = builder.return_catalog()
    pos = np.array(catalog[:, 0:3])
    ori = np.array(catalog[:, 3:6])

    # Normalize orientations
    ori_norm = ori / (np.linalg.norm(ori, axis=-1, keepdims=True) + 1e-12)

    print(f"Generated {len(pos)} galaxies")

    # Setup radial bins
    r_bins = np.logspace(np.log10(0.1), np.log10(16.0), 21)
    r_mids = np.sqrt(r_bins[:-1] * r_bins[1:])
    r_max = float(r_bins[-1])
    r_bins_tuple = tuple(r_bins.tolist())

    # Build neighbor pairs
    print(f"\nBuilding neighbor pairs (r_max={r_max:.1f})...")
    i_idx, j_idx = build_neighbor_pairs(pos, r_max, BOX_SIZE)
    print(f"  Found {len(i_idx)} pairs")

    # Convert to JAX arrays
    pos_jax = jnp.array(pos)
    ori_jax = jnp.array(ori_norm)
    weights_jax = jnp.ones(len(pos))  # Unit weights for validation
    i_idx_jax = jnp.array(i_idx)
    j_idx_jax = jnp.array(j_idx)

    # Compute correlations: Differentiable
    print("\nComputing differentiable correlations...")
    xi_diff = compute_xi(
        pos_jax, weights_jax, i_idx_jax, j_idx_jax, r_bins_tuple, BOX_SIZE
    )
    omega_diff = compute_omega(
        pos_jax, ori_jax, i_idx_jax, j_idx_jax, r_bins_tuple, BOX_SIZE
    )
    eta_diff = compute_eta(
        pos_jax, ori_jax, i_idx_jax, j_idx_jax, r_bins_tuple, BOX_SIZE
    )

    # Compute correlations: Halotools
    print("Computing halotools correlations...")

    # ξ(r) via tpcf
    xi_halotools = tpcf(sample1=pos, rbins=r_bins, period=BOX_SIZE, num_threads=8)

    # ω(r) via ed_3d (position-orientation)
    omega_halotools = ed_3d(
        sample1=pos,
        orientations1=ori_norm,
        sample2=pos,
        rbins=r_bins,
        period=BOX_SIZE,
        num_threads=8,
    )

    # η(r) via ee_3d (orientation-orientation)
    eta_halotools = ee_3d(
        sample1=pos,
        orientations1=ori_norm,
        sample2=pos,
        orientations2=ori_norm,
        rbins=r_bins,
        period=BOX_SIZE,
        num_threads=8,
    )

    # Compute errors
    xi_diff_np = np.array(xi_diff)
    omega_diff_np = np.array(omega_diff)
    eta_diff_np = np.array(eta_diff)

    xi_err = np.abs(xi_diff_np - xi_halotools) / (np.abs(xi_halotools) + 1e-12) * 100
    omega_err = (
        np.abs(omega_diff_np - omega_halotools)
        / (np.abs(omega_halotools) + 1e-12)
        * 100
    )
    eta_err = (
        np.abs(eta_diff_np - eta_halotools) / (np.abs(eta_halotools) + 1e-12) * 100
    )

    # Print comparison tables
    print("\n" + "=" * 70)
    print("ξ(r) Comparison: Differentiable vs Halotools (tpcf)")
    print("=" * 70)
    print(f"{'r [Mpc/h]':>12} {'Halotools':>14} {'Differentiable':>14} {'% Error':>12}")
    print("-" * 56)
    for r, xi_h, xi_d, err in zip(r_mids, xi_halotools, xi_diff_np, xi_err):
        print(f"{r:12.3f} {xi_h:14.6f} {xi_d:14.6f} {err:11.4f}%")
    print(f"\nMean error: {np.mean(xi_err):.4f}%")

    print("\n" + "=" * 70)
    print("ω(r) Comparison: Differentiable vs Halotools (ed_3d)")
    print("=" * 70)
    print(f"{'r [Mpc/h]':>12} {'Halotools':>14} {'Differentiable':>14} {'% Error':>12}")
    print("-" * 56)
    for r, om_h, om_d, err in zip(r_mids, omega_halotools, omega_diff_np, omega_err):
        print(f"{r:12.3f} {om_h:14.6f} {om_d:14.6f} {err:11.4f}%")
    print(f"\nMean error: {np.mean(omega_err):.4f}%")

    print("\n" + "=" * 70)
    print("η(r) Comparison: Differentiable vs Halotools (ee_3d)")
    print("=" * 70)
    print(f"{'r [Mpc/h]':>12} {'Halotools':>14} {'Differentiable':>14} {'% Error':>12}")
    print("-" * 56)
    for r, eta_h, eta_d, err in zip(r_mids, eta_halotools, eta_diff_np, eta_err):
        print(f"{r:12.3f} {eta_h:14.6f} {eta_d:14.6f} {err:11.4f}%")
    print(f"\nMean error: {np.mean(eta_err):.4f}%")

    # Test gradients
    print("\n" + "=" * 70)
    print("Gradient Tests")
    print("=" * 70)

    # ξ gradients w.r.t. weights
    def xi_loss(w):
        return jnp.sum(
            compute_xi(pos_jax, w, i_idx_jax, j_idx_jax, r_bins_tuple, BOX_SIZE) ** 2
        )

    grad_xi = jax.grad(xi_loss)(weights_jax)
    print(
        f"\n∂(ξ loss)/∂weights: non-zero = {int(jnp.sum(jnp.abs(grad_xi) > 1e-12))}/{len(pos)}"
    )

    # ω gradients w.r.t. orientations
    def omega_loss(ori):
        return jnp.sum(
            compute_omega(pos_jax, ori, i_idx_jax, j_idx_jax, r_bins_tuple, BOX_SIZE)
            ** 2
        )

    grad_omega = jax.grad(omega_loss)(ori_jax)
    print(
        f"∂(ω loss)/∂orientations: non-zero = {int(jnp.sum(jnp.abs(grad_omega) > 1e-12))}/{len(pos) * 3}"
    )

    # η gradients w.r.t. orientations
    def eta_loss(ori):
        return jnp.sum(
            compute_eta(pos_jax, ori, i_idx_jax, j_idx_jax, r_bins_tuple, BOX_SIZE) ** 2
        )

    grad_eta = jax.grad(eta_loss)(ori_jax)
    print(
        f"∂(η loss)/∂orientations: non-zero = {int(jnp.sum(jnp.abs(grad_eta) > 1e-12))}/{len(pos) * 3}"
    )

    print("\n All gradients computed")

    # Create comparison plot
    print("\nCreating comparison plot...")

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Top row: Direct comparisons
    # ξ(r)
    ax1 = axes[0, 0]
    ax1.plot(r_mids, xi_halotools, "ko-", lw=2, ms=6, label="Halotools (tpcf)")
    ax1.plot(r_mids, xi_diff_np, "r^--", lw=2, ms=5, label="Differentiable", alpha=0.8)
    ax1.set_xlabel(r"$r$ [$h^{-1}$Mpc]", fontsize=12)
    ax1.set_ylabel(r"$\xi(r)$", fontsize=12)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.legend(fontsize=10)
    ax1.set_title(r"$\xi(r)$: Position-Position", fontsize=12)
    ax1.grid(True, alpha=0.3)

    # ω(r)
    ax2 = axes[0, 1]
    ax2.plot(r_mids, omega_halotools, "ko-", lw=2, ms=6, label="Halotools (ed_3d)")
    ax2.plot(
        r_mids, omega_diff_np, "r^--", lw=2, ms=5, label="Differentiable", alpha=0.8
    )
    ax2.set_xlabel(r"$r$ [$h^{-1}$Mpc]", fontsize=12)
    ax2.set_ylabel(r"$\omega(r)$", fontsize=12)
    ax2.set_xscale("log")
    ax2.legend(fontsize=10)
    ax2.set_title(r"$\omega(r)$: Position-Orientation", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(0, color="gray", linestyle="--", alpha=0.5)

    # η(r)
    ax3 = axes[0, 2]
    ax3.plot(r_mids, eta_halotools, "ko-", lw=2, ms=6, label="Halotools (ee_3d)")
    ax3.plot(r_mids, eta_diff_np, "r^--", lw=2, ms=5, label="Differentiable", alpha=0.8)
    ax3.set_xlabel(r"$r$ [$h^{-1}$Mpc]", fontsize=12)
    ax3.set_ylabel(r"$\eta(r)$", fontsize=12)
    ax3.set_xscale("log")
    ax3.legend(fontsize=10)
    ax3.set_title(r"$\eta(r)$: Orientation-Orientation", fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.axhline(0, color="gray", linestyle="--", alpha=0.5)

    # Bottom row: Percent errors
    # ξ error
    ax4 = axes[1, 0]
    ax4.plot(r_mids, xi_err, "bo-", lw=2, ms=6)
    ax4.axhline(0.1, color="green", linestyle="--", lw=2, label="0.1% threshold")
    ax4.set_xlabel(r"$r$ [$h^{-1}$Mpc]", fontsize=12)
    ax4.set_ylabel("% Error", fontsize=12)
    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.legend(fontsize=10)
    ax4.set_title(r"$\xi(r)$ Error", fontsize=12)
    ax4.grid(True, alpha=0.3)

    # ω error
    ax5 = axes[1, 1]
    ax5.plot(r_mids, omega_err, "bo-", lw=2, ms=6)
    ax5.axhline(0.1, color="green", linestyle="--", lw=2, label="0.1% threshold")
    ax5.set_xlabel(r"$r$ [$h^{-1}$Mpc]", fontsize=12)
    ax5.set_ylabel("% Error", fontsize=12)
    ax5.set_xscale("log")
    ax5.set_yscale("log")
    ax5.legend(fontsize=10)
    ax5.set_title(r"$\omega(r)$ Error", fontsize=12)
    ax5.grid(True, alpha=0.3)

    # η error
    ax6 = axes[1, 2]
    ax6.plot(r_mids, eta_err, "bo-", lw=2, ms=6)
    ax6.axhline(0.1, color="green", linestyle="--", lw=2, label="0.1% threshold")
    ax6.set_xlabel(r"$r$ [$h^{-1}$Mpc]", fontsize=12)
    ax6.set_ylabel("% Error", fontsize=12)
    ax6.set_xscale("log")
    ax6.set_yscale("log")
    ax6.legend(fontsize=10)
    ax6.set_title(r"$\eta(r)$ Error", fontsize=12)
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    # plt.savefig('differentiable_vs_halotools.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f""" Validation Results (Differentiable vs Halotools):
               ξ(r) mean error: {np.mean(xi_err):.4f}%  {"✅" if np.mean(xi_err) < 0.1 else "⚠️"}
               ω(r) mean error: {np.mean(omega_err):.4f}%  {"✅" if np.mean(omega_err) < 0.1 else "⚠️"}
               η(r) mean error: {np.mean(eta_err):.4f}%  {"✅" if np.mean(eta_err) < 0.1 else "⚠️"}

               Gradient Flow:
               ξ(r): HOD params → Ncen/Nsat → weights → ξ(r)
               ω(r): IA params → Dimroth-Watson → orientations → ω(r)
               η(r): IA params → Dimroth-Watson → orientations → η(r)

               All three correlation functions are fully differentiable and match
               halotools to high precision when using unit weights.
            """)
    
    print("=" * 70)
