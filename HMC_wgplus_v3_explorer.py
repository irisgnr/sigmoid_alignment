"""
Hamiltonian Monte Carlo inference of intrinsic alignment parameters using w_g+(r_p).
Based on Sneh's https://github.com/snehjp2/diffHOD-IA/blob/main/src/scripts/HMC_omega.py 
"""

import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jran
import numpy as np
from scipy.spatial import cKDTree
from jax import jit as jjit
from scipy.linalg import block_diag

import absl.logging
import numpyro
import numpyro.distributions as dist
# from diffHOD_IA_utils import mask_bad_halocat
# from halotools.sim_manager import CachedHaloCatalog
from numpyro.infer import MCMC, NUTS
from scipy.spatial import cKDTree
from astropy.cosmology import Cosmology

from randoms_coords_fns import get_randoms
from sigmoid_alignment_strength_jax import compound_sigmoid
import h5py
from intrinsic_alignment_jax_JX import align_to_halo, align_radially, sample_watson_orientations
from projection_jax import project_shape_to_sky, project_NCP, project_shape_fast

# from numpyro.infer.util import initialize_model
from numpyro.infer import SVI, Trace_ELBO, init_to_value
from numpyro.infer.autoguide import AutoDelta
from numpyro.infer import init_to_uniform
# from numpyro.infer.util import potential_energy
# from numpyro.infer.autoguide import AutoLaplaceApproximation
# from numpyro.infer.autoguide import AutoMultivariateNormal

absl.logging.set_verbosity(absl.logging.ERROR)

import matplotlib.pyplot as plt

print(f"devices: {jax.devices()}")


# Configuration
MOCK = 'sdss' #'hlwas'
h = 0.6766
USE_REDSHIFT = False # turn on or off redshift sigmoid
USE_LUMINOSITY = False
# ^ MAKE A BETTER WAY OF DOING THIS
RZ = True # if RZ = true, use r-z color, & if RZ = False use g-r color
FIX_K = False  # True = fix the k slope values to a constant value (8.0) instead of fitting them


MIN_X0C = -0.1
MAX_X0C = 2.6
MIN_KC = 0.2
MAX_KC = 20.0
MIN_X0L = -1.75
MAX_X0L = 1.0
MIN_KL = 0.2
MAX_KL = 20.0
MIN_X0Z = 0.1
MAX_X0Z = 2.0
MIN_KZ = 0.01 # -10.0
MAX_KZ = 10.0

MAX_MU = 0.95
BOX_SIZE = 250.0 # this is not actually used

# Increase samples per step for variance reduction
N_SAMPLES_PER_STEP = 15

# Seed for inference catalog
SEED_OPT = 999

# MCMC settings
N_WARMUP = 100
N_SAMPLES = 100
N_CHAINS = 2
# numpyro.set_host_device_count(N_CHAINS)


# Load target omega and covariance
print("\nLoading target w_g+(r_p) and covariance...")

SURVEY_FILES_DIR = "/home/i.reed/HMC/"
if MOCK == 'hlwas':
    DIFFSKY_DATA_DIR = "/home/i.reed/diffsky_hlwas_cuts/"
    HMC_RESULTS_DIR = "/home/i.reed/HMC/results_hlwas/"
    W_DIR = "/home/i.reed/HMC/W_hlwas/"
elif MOCK == 'sdss':
    DIFFSKY_DATA_DIR = "/scratch/i.reed/diffsky_sdss_catalogs/sdss_catalogs_100k/"
    HMC_RESULTS_DIR = "/home/i.reed/HMC/results_sdss/"
    W_DIR = "/home/i.reed/HMC/W_sdss/"

## TARGET ARRAYS MUST ALL HAVE THE SAME LENGTH OR JAX VMAP LATER WILL NOT WORK
names_des = ['eBOSS_lrg_SMALL', 'eBOSS_elg_SMALL', 'DESy3_redmagic_lowz_SMALL'] #, 'DESy3_redmagic_highz_SMALL',]       
names_desi = [] #['DESI_ELG_lowz_SMALL', 'DESI_LRG_highz_bright', 'DESI_LRG_highz_faint_SMALL', 'DESI_BGS_bright_blue', 'DESI_BGS_faint_red']
names_unions = [] #['UNIONS_DESI_BGS_blue_lowM', 'UNIONS_DESI_BGS_blue_highM_SMALL']
dataset_names = names_des + names_desi + names_unions

# PI_MAX = np.array([100, 100, 100, 100, 60, 60, 60, 60, 60])/h    # DES and UNIONS papers use 100 Mpc/h and DESI uses 60 Mpc/h
PI_MAX = np.array(([100]*len(names_des) + [60]*len(names_desi) + [100]*len(names_unions)))/h

n_datasets = len(dataset_names)
dataset_idxs = list(range(0, n_datasets))

### MULTIPLE DATASETS

length = 11 # max length for DESI is 12, and des start + length must be <= 17 for redmagic high z
start = 3 # DES start
WGPLUS_TARGET = np.array([])
RP_TARGET = np.array([])
covs = []

for dataset_name in dataset_names[0:len(names_des)]:
    WGPLUS_TARGET = np.append(WGPLUS_TARGET, np.load(SURVEY_FILES_DIR + "survey_" + dataset_name + "_wgp.npy")[start:start+length])
    if Path(SURVEY_FILES_DIR + "survey_" + dataset_name + "_cov.npy").is_file():
        covs.append(np.load(SURVEY_FILES_DIR + "survey_" + dataset_name + "_cov.npy")[start:start+length, start:start+length])
    else:
        dwgp = np.load(SURVEY_FILES_DIR + "survey_" + dataset_name + "_dwgp.npy")[start:start+length]
        covs.append(np.diag(dwgp**2))
    RP_TARGET = np.append(RP_TARGET, np.load(SURVEY_FILES_DIR + "survey_" + dataset_name + "_rp.npy")[start:start+length])

for dataset_name in dataset_names[len(names_des):len(names_des)+len(names_desi)]:
    WGPLUS_TARGET = np.append(WGPLUS_TARGET, np.load(SURVEY_FILES_DIR + "survey_" + dataset_name + "_wgp.npy")[0:length])
    dwgp = np.load(SURVEY_FILES_DIR + "survey_" + dataset_name + "_dwgp.npy")[0:length]
    covs.append(np.diag(dwgp**2))
    RP_TARGET = np.append(RP_TARGET, np.load(SURVEY_FILES_DIR + "survey_" + dataset_name + "_rp.npy")[0:length])

for dataset_name in dataset_names[len(names_des)+len(names_desi):]:
    WGPLUS_TARGET = np.append(WGPLUS_TARGET, np.load(SURVEY_FILES_DIR + "survey_" + dataset_name + "_wgp.npy")[:])
    dwgp = np.load(SURVEY_FILES_DIR + "survey_" + dataset_name + "_dwgp.npy")[:]
    covs.append(np.diag(dwgp**2))
    RP_TARGET = np.append(RP_TARGET, np.load(SURVEY_FILES_DIR + "survey_" + dataset_name + "_rp.npy")[:])

WGPLUS_COV = block_diag(*covs)

RP_TARGET = RP_TARGET/h  # put rp in Mpc

N_BINS = len(WGPLUS_TARGET)
print(f"  N_bins = {N_BINS}")
print(f"  Target w_g+ range: [{np.min(WGPLUS_TARGET):.4f}, {np.max(WGPLUS_TARGET):.4f}]")
print(f"  Covariance shape: {WGPLUS_COV.shape}")
print(
    f"  Diagonal std range: [{np.sqrt(np.min(np.diag(WGPLUS_COV))):.4e}, {np.sqrt(np.max(np.diag(WGPLUS_COV))):.4e}]"
)

# Add small regularization for numerical stability
WGP_COV_REG = WGPLUS_COV + 1e-10 * np.eye(N_BINS)
WGP_COV_JAX = jnp.array(WGP_COV_REG)
WGP_TARGET_JAX = jnp.array(WGPLUS_TARGET)

# Define r_bins to match the target
# need to change this for multiple datasets in case they have different ranges

rp_bins_centers = [np.logspace(np.log10(np.min(RP_TARGET[i*length:i*length+length])), np.log10(np.max(RP_TARGET[i*length:i*length+length])), length) 
                   for i in range(len(dataset_names))]
def edges_from_log_centers(rp):
    dlog = np.mean(np.diff(np.log10(rp)))
    return 10 ** (np.log10(rp[0]) - dlog / 2 + dlog * np.arange(len(rp) + 1))
rp_bins = [edges_from_log_centers(rp_bins_centers[j]) for j in range(len(dataset_names))]
RP_BINS_TUPLE = [tuple(rp_bins[j].tolist()) for j in range(len(dataset_names))]
RP_MIDS = rp_bins_centers #np.sqrt(rp_bins[:-1] * rp_bins[1:])
PI_BINS_TUPLE = [tuple(np.linspace(-pimax, pimax, 21)) for pimax in PI_MAX]


# Helper functions
def load_data(data_dir, dataset_name):
    data = {}
    with h5py.File(data_dir + dataset_name + '.hdf5') as file:
        for key in file:
            data[key] = file[key][:]
    return data

def luminosity_from_mag(redshift, r_mag, x, y, z):
    '''
    returns log(L/L0)
        Where L is the luminosity in units of L_solar, defined as 10**((mag_sun - r_abs_mag) / 2.5).
        r_abs_mag is the absolute magnitude in the LSST r band.
        And L0 is a reference value defined as the luminosity (using the equation above) of a galaxy with r_abs_mag = -22.
    '''
    cd = np.sqrt(x**2 + y**2 + z**2) # comoving distance
    d = (1 + redshift)*cd # luminosity distance
    r_abs_mag = r_mag - 5*np.log10(d* 10**6) + 5

    L_over_L0 = 10**((-22 - r_abs_mag) / 2.5)

    # d = np.sqrt(x**2 + y**2 + z**2) * (1 + redshift)
    # r_abs_mag = r_mag - 5*np.log10(d* 10**6) + 5
    
    # mag_sun = 4.64 # absolute magnitude with lsst r filter
    # L_over_Lsun = 10**((mag_sun - r_abs_mag) / 2.5)
    # L0 = 10**((mag_sun - (-22)) / 2.5)
    # # L0 = luminosity of galaxy with absolute magnitude in r band of -22, in units of L_sun
    # log_L_L0 = np.log10(np.asarray(L_over_Lsun/L0))

    return np.log10(np.asarray(L_over_L0))


def occupation_and_randoms(ra, dec, redshift, cosmo):
    n_bins = int(0.5 * (len(redshift))**(1/3))

    ra_min = np.min(ra)
    dec_min = np.min(dec)
    ra_max = np.max(ra)
    dec_max = np.max(dec)
    redshift_min = np.min(redshift)

    occ_hist2d, ra_edges, dec_edges = np.histogram2d(ra, dec, n_bins, 
                                           range=[[ra_min, ra_max], [dec_min, dec_max]])
    occ = occ_hist2d > 0
    
    n_samples = len(redshift) # * 10
    random_ra, random_dec, random_r = get_randoms(cosmo, n_samples, n_bins, ra, dec, redshift, occ)

    return random_ra, random_dec, random_r


def build_neighbor_pairs_numpy(pos: np.ndarray, r_max: float, box_size: float = 250.0):
    """Build neighbor pair list using scipy KDTree."""
    tree = cKDTree(pos, boxsize=None)
    pairs = tree.query_pairs(r_max, output_type="ndarray")

    if len(pairs) == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    i_idx = np.concatenate([pairs[:, 0], pairs[:, 1]])
    j_idx = np.concatenate([pairs[:, 1], pairs[:, 0]])

    return i_idx.astype(np.int32), j_idx.astype(np.int32)

def build_cross_pairs(pos_a, pos_b, r_max):
    # Pairs between data and randoms: i -> pos_a, j -> pos_b
    tree_a = cKDTree(pos_a)
    tree_b = cKDTree(pos_b)
    neighbors = tree_a.query_ball_tree(tree_b, r_max)
    counts = [len(nb) for nb in neighbors]
    i_idx = np.repeat(np.arange(len(pos_a), dtype=np.int32), counts)
    j_idx = np.concatenate([np.array(nb, dtype=np.int32) for nb in neighbors]) if sum(counts) else np.array([], dtype=np.int32)
    return i_idx, j_idx

@jax.jit
def get_r_p(pos_i, pos_j, Pi):
    diff = pos_j - pos_i
    xd, yd, zd = diff[:,0], diff[:,1], diff[:,2]
    d_tot = jnp.sqrt(xd**2 + yd**2 + zd**2)
    r_p = jnp.sqrt(d_tot**2 - Pi**2)
    return r_p

@jax.jit
def get_pi(pos_i, pos_j):
    L = (pos_i + pos_j) / 2
    L_norm = jnp.linalg.norm(L, axis=-1)
    r_parallel = jnp.sum( (pos_j - pos_i) * L, axis=1) / L_norm
    return r_parallel

@jjit
def xyz_to_radecr(x, y, z):
    r = jnp.sqrt(x**2 + y**2 + z**2)
    ra = jnp.arctan2( y, x)
    dec = jnp.arcsin( z/r )
    return ra, dec, r

@jjit
def separation_angle(pos_i, pos_j):
    # angle from i to j
    rai, deci, ri = xyz_to_radecr(pos_i[:,0], pos_i[:,1], pos_i[:,2])
    raj, decj, rj = xyz_to_radecr(pos_j[:,0], pos_j[:,1], pos_j[:,2])

    phi_i = jnp.arctan2( jnp.sin(raj - rai)*jnp.cos(decj), 
                         jnp.cos(deci)*jnp.sin(decj) - jnp.sin(deci)*jnp.cos(decj)*jnp.cos(raj - rai) )
    
    return phi_i

@partial(jjit, static_argnums=(6, 7))
def binning(
    pos: jnp.ndarray,
    pos_rand: jnp.ndarray,
    i_idx: jnp.ndarray,
    j_idx: jnp.ndarray,
    i_rand: jnp.ndarray,
    j_shape: jnp.ndarray,
    rp_bins: tuple,
    pi_bins: tuple,
    # i_RR: jnp.ndarray,
    # j_RR: jnp.ndarray,
):
    # find PI and r_p distances
    Pi = get_pi(pos[i_idx], pos[j_idx])
    r_p = get_r_p(pos[i_idx], pos[j_idx], Pi)
    Pi_rand = get_pi(pos_rand[i_rand], pos[j_shape])
    r_p_rand = get_r_p(pos_rand[i_rand], pos[j_shape], Pi_rand)
    # pi_RR = get_pi(pos_rand[i_RR], pos_rand[j_RR])
    # r_p_RR = get_r_p(pos_rand[i_RR], pos_rand[j_RR], pi_RR)

    # Bin assignment
    rp_bins_arr = jnp.array(rp_bins)
    n_rp_bins = len(rp_bins) - 1

    pi_bins_arr = jnp.array(pi_bins)
    n_pi_bins = len(pi_bins) - 1
    
    rp_bin_idx = jnp.searchsorted(rp_bins_arr, r_p, side="right") - 1
    rp_bin_idx = jnp.clip(rp_bin_idx, 0, n_rp_bins - 1)
    rp_bin_rand = jnp.searchsorted(rp_bins_arr, r_p_rand, side="right") - 1
    rp_bin_rand = jnp.clip(rp_bin_rand, 0, n_rp_bins - 1)
    # rp_bin_RR = jnp.searchsorted(rp_bins_arr, r_p_RR, side="right") - 1
    # rp_bin_RR = jnp.clip(rp_bin_RR, 0, n_rp_bins - 1)

    pi_bin_idx = jnp.searchsorted(pi_bins_arr, Pi, side="right") - 1
    pi_bin_idx = jnp.clip(pi_bin_idx, 0, n_pi_bins - 1)
    pi_bin_rand = jnp.searchsorted(pi_bins_arr, Pi_rand, side="right") - 1
    pi_bin_rand = jnp.clip(pi_bin_rand, 0, n_pi_bins - 1)
    # pi_bin_RR = jnp.searchsorted(pi_bins_arr, pi_RR, side="right") - 1
    # pi_bin_RR = jnp.clip(pi_bin_RR, 0, n_pi_bins - 1)

    valid_mask = (r_p >= rp_bins_arr[0]) & (r_p < rp_bins_arr[-1]) & (Pi >= pi_bins_arr[0]) & (Pi < pi_bins_arr[-1])
    valid_mask_rand = (r_p_rand >= rp_bins_arr[0]) & (r_p_rand < rp_bins_arr[-1]) & (Pi_rand >= pi_bins_arr[0]) & (Pi_rand < pi_bins_arr[-1])
    # valid_mask_RR = (r_p_RR >= rp_bins_arr[0]) & (r_p_RR < rp_bins_arr[-1]) & (pi_RR >= pi_bins_arr[0]) & (pi_RR < pi_bins_arr[-1])
    valid_count = valid_mask.astype(jnp.float32)
    valid_count_rand = valid_mask_rand.astype(jnp.float32)
    # valid_count_RR = valid_mask_RR.astype(jnp.float32)

    pair_counts = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(valid_count)
    pair_counts_rand = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_rand, pi_bin_rand].add(valid_count_rand)
    # pair_counts_RR = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_RR, pi_bin_RR].add(valid_count_RR)

    return rp_bin_idx, rp_bin_rand, pi_bin_idx, pi_bin_rand, valid_mask, valid_mask_rand, pair_counts, pair_counts_rand #, pair_counts_RR


# old version, no longer used
@partial(jjit, static_argnums=(6, 7))
def compute_wgplus_diff(
    pos: jnp.ndarray,
    pos_rand: jnp.ndarray,
    i_idx: jnp.ndarray,
    j_idx: jnp.ndarray,
    i_rand: jnp.ndarray,
    j_shape: jnp.ndarray,
    rp_bins: tuple,
    pi_bins: tuple,
    e1: jnp.ndarray,
    e2: jnp.ndarray,
    cos2: jnp.ndarray,
    sin2: jnp.ndarray,
    cos2_rand: jnp.ndarray,
    sin2_rand: jnp.ndarray,
    rp_bin_idx: jnp.ndarray,
    rp_bin_rand: jnp.ndarray,
    pi_bin_idx: jnp.ndarray, 
    pi_bin_rand: jnp.ndarray, 
    valid_mask: jnp.ndarray, 
    valid_mask_rand: jnp.ndarray, 
    pair_counts: jnp.ndarray, 
    pair_counts_rand: jnp.ndarray, 
    # pair_counts_RR: jnp.ndarray,
) -> jnp.ndarray:
    # pos is [N, 3] array with each row the xyz positions of galaxies
    # rand_pos is [N, 3] of the same thing for random catalog
    # i_idx and j_idx are data-data position pairs
    # i_rand and j_shape are pairs of random positions (i) with data positions (j). 
        # (called j_shape because the j positions are from data with shapes, and shapes are used later)

    e_plus = - e1[j_idx] * cos2 - e2[j_idx] * sin2
    e_plus_rand = - e1[j_shape] * cos2_rand - e2[j_shape] * sin2_rand

    # 3d correlation fn using estimator
    # find PI and r_p distances

    rp_bins_arr = jnp.array(rp_bins)
    n_rp_bins = len(rp_bins) - 1
    
    pi_bins_arr = jnp.array(pi_bins)
    n_pi_bins = len(pi_bins) - 1

    SpD = jnp.where(valid_mask, e_plus, 0.0)
    SpR = jnp.where(valid_mask_rand, e_plus_rand, 0.0)

    # Sum alignments and counts per bin
    # for each element of the array xi_numerator or valid_count, add it to the running total in its bin in the array

    SpD_sum = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(SpD)
    SpR_sum = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_rand, pi_bin_rand].add(SpR)

    # xi_g+(rp, pi) = (S+D - S+R) / RR
    xi_gplus = (SpD_sum / (pair_counts + 1e-30)) - (SpR_sum / (pair_counts_rand + 1e-30))
    # xi_gplus = (SpD_sum / (pair_counts_RR + 1e-12)) - (SpR_sum / (pair_counts_RR + 1e-12))

    # integrate to get w_g+
    delta_pi = pi_bins_arr[1] - pi_bins_arr[0] 
    # trapezoidal rule
    # w_g_plus = jnp.trapezoid(xi_gplus, dx=delta_pi, axis=1)

    w_g_plus = jnp.sum(xi_gplus, axis=1) * delta_pi

    # weighted avg integral approx.
    # w_g_plus_v2 = (jnp.sum(SpD_sum, axis=1)/jnp.sum(pair_counts, axis=1) - jnp.sum(SpR_sum, axis=1)/jnp.sum(pair_counts_rand, axis=1)) * 200
    # w_g_plus_v2 = (jnp.sum(SpD_sum, axis=1)/jnp.sum(pair_counts_RR, axis=1) - jnp.sum(SpR_sum, axis=1)/jnp.sum(pair_counts_RR, axis=1)) * 200

    return w_g_plus


def build_wgp_weights(catalog, rp_bins, pi_bins):
    """Instead of compute_wgplus_diff. Precompute W1, W2 so that w_g+ = e1 @ W1 + e2 @ W2. 
    (because e1 and e2 are the only thing that changes - angles, bins, etc. are all the same)
    I tested and this agrees with ~float32 precision"""
    pos, pos_rand = np.asarray(catalog["pos"]), np.asarray(catalog["pos_rand"])
    i_idx, j_idx = np.asarray(catalog["i_idx"]), np.asarray(catalog["j_idx"])
    i_rand, j_shape = np.asarray(catalog["i_rand"]), np.asarray(catalog["j_shape"])
    bv = {k: np.asarray(v) for k, v in catalog["binning_vars"].items()}

    n_gal = pos.shape[0]
    n_rp = len(rp_bins) - 1
    delta_pi = pi_bins[1] - pi_bins[0]

    def contrib(pos_i, pos_j, rp_b, pi_b, valid, counts, sign):
        phi = np.asarray(separation_angle(jnp.asarray(pos_i), jnp.asarray(pos_j)))
        # e_plus = -e1*cos2 - e2*sin2, divided by the pair count in its (rp, pi) bin
        w = sign * delta_pi * valid / (counts[rp_b, pi_b] + 1e-30)
        ok = valid & np.isfinite(phi)
        return np.where(ok, -w * np.cos(2 * phi), 0.0), np.where(ok, -w * np.sin(2 * phi), 0.0)

    c_dd, s_dd = contrib(pos[i_idx], pos[j_idx], bv["rp_bin_idx"], bv["pi_bin_idx"],
                         bv["valid_mask"], bv["pair_counts"], +1.0)
    c_dr, s_dr = contrib(pos_rand[i_rand], pos[j_shape], bv["rp_bin_rand"], bv["pi_bin_rand"],
                         bv["valid_mask_rand"], bv["pair_counts_rand"], -1.0)

    flat_dd = j_idx * n_rp + bv["rp_bin_idx"]
    flat_dr = j_shape * n_rp + bv["rp_bin_rand"]
    size = n_gal * n_rp
    W1 = (np.bincount(flat_dd, c_dd, size) + np.bincount(flat_dr, c_dr, size)).reshape(n_gal, n_rp)
    W2 = (np.bincount(flat_dd, s_dd, size) + np.bincount(flat_dr, s_dr, size)).reshape(n_gal, n_rp)
    return jnp.asarray(W1, dtype=jnp.float32), jnp.asarray(W2, dtype=jnp.float32)

'''
@partial(jax.jit, static_argnums=(5, 6))
def compute_omega_unweighted(
    pos: jnp.ndarray,
    ori: jnp.ndarray,
    weights: jnp.ndarray,
    i_idx: jnp.ndarray,
    j_idx: jnp.ndarray,
    r_bins: tuple,
    box_size: float = 250.0,
) -> jnp.ndarray:
    """Unbiased omega estimator with unit weights."""
    r_bins_arr = jnp.array(r_bins)
    n_bins = len(r_bins) - 1

    ori_norm = ori / (jnp.linalg.norm(ori, axis=-1, keepdims=True) + 1e-12)

    diff = pos[j_idx] - pos[i_idx]
    diff = jnp.where(diff > box_size / 2, diff - box_size, diff)
    diff = jnp.where(diff < -box_size / 2, diff + box_size, diff)

    r = jnp.linalg.norm(diff, axis=-1)
    r_hat = diff / (r[:, None] + 1e-12)

    cos_theta = jnp.sum(ori_norm[i_idx] * r_hat, axis=-1)
    alignment = cos_theta**2

    bin_idx = jnp.searchsorted(r_bins_arr, r) - 1
    bin_idx = jnp.clip(bin_idx, 0, n_bins - 1)

    DD = jnp.zeros(n_bins).at[bin_idx].add(1.0)
    DO = jnp.zeros(n_bins).at[bin_idx].add(alignment)

    omega = (DO / (DD + 1e-12)) - (1.0 / 3.0)
    return omega
'''


def setup_catalog(data, cat_idx):
    """Find positions, etc. for one target dataset."""

    cosmo = Cosmology.read(DIFFSKY_DATA_DIR + "cosmo.ecsv", format="ascii.ecsv")

    ra, dec, redshift = data['ra'][:], data['dec'][:], data['redshift'][:]
    r = cosmo.comoving_distance(redshift).to("Mpc").value
    is_central = data['central'] == 1
    x, y, z = data['x_nfw'][:], data['y_nfw'][:], data['z_nfw'][:]
    halo_x = data['x_host'][:]
    halo_y = data['y_host'][:]
    halo_z = data['z_host'][:]

    if MOCK == 'hlwas':
        # fixing bug in sat positions in hlwas
        # OFFSET between x, y, z and host halo xyz needs to be multiplied by 1+z in older mocks
        x = np.where(is_central, x, x + (x - halo_x)*(1+redshift)/0.67) 
        y = np.where(is_central, y, y + (y - halo_y)*(1+redshift)/0.67)
        z = np.where(is_central, z, z + (z - halo_z)*(1+redshift)/0.67)
        ra = (np.arctan2(y,x) * 180/np.pi) + 180
        r2 = np.sqrt(x**2 + y**2 + z**2)
        dec = np.arcsin(z/r2) * 180/np.pi
    
    n_gal = len(x)
    random_ra, random_dec, random_r = occupation_and_randoms(ra, dec, redshift, cosmo)
    pos = np.zeros((n_gal,3))
    pos[:,0], pos[:,1], pos[:,2] = x, y, z
    pos_rand = np.zeros((len(r),3))

    pos_rand[:,0] = random_r*np.cos(random_dec*np.pi/180)*np.cos(random_ra*np.pi/180)
    pos_rand[:,1] = random_r*np.cos(random_dec*np.pi/180)*np.sin(random_ra*np.pi/180)
    pos_rand[:,2] = random_r*np.sin(random_dec*np.pi/180)

    halo_axisA_x = data['top_host_infall_fof_halo_eigS3X'][:]
    halo_axisA_y = data['top_host_infall_fof_halo_eigS3Y'][:]
    halo_axisA_z = data['top_host_infall_fof_halo_eigS3Z'][:]

    # fix axes
    axes = np.stack([halo_axisA_x, halo_axisA_y, halo_axisA_z], axis=1).astype(np.float64)
    norm = np.linalg.norm(axes, axis=1)
    bad_axis = ~np.isfinite(norm) | (norm < 1e-6)
    print(f"  replacing {bad_axis.sum()} degenerate halo axes with random directions")

    rng = np.random.default_rng(SEED_OPT)
    rand = rng.normal(size=(bad_axis.sum(), 3))
    axes[bad_axis] = rand / np.linalg.norm(rand, axis=1, keepdims=True)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    halo_axisA_x, halo_axisA_y, halo_axisA_z = axes[:, 0], axes[:, 1], axes[:, 2]

    a = data['r50_disk_3d'][:]
    b = data['b_over_a_disk'][:] * a
    c = data['c_over_a_disk'][:] * a

    r_mag, z_mag, g_mag = data['lsst_r'][:], data['lsst_z'][:], data['lsst_g']
    colorrz = r_mag - z_mag
    colorgr = g_mag - r_mag
    log_L_over_L0 = luminosity_from_mag(redshift, r_mag, x, y, z)

    print(f"  N_galaxies = {n_gal}")
    print(f"  N_centrals = {int(np.sum(is_central))}")
    print(f"  N_satellites = {int(np.sum(~is_central))}")
    print(f"  N_randoms = {len(random_r)}")

    print(rp_bins[cat_idx][-1])
    r_max = np.sqrt(rp_bins[cat_idx][-1] ** 2 + PI_MAX[cat_idx] ** 2) # /2
    print(r_max)
    #THIS SHOULD NOT BE DIVIDED BY ANYTHING BUT I HAD /2 BC IT WAS RUNNING OUT OF MEMORY BC TOO MANY PAIRS
    # find W1, W2 in chunks instead ?


    # if cat_idx > 6:
    #     W1, W2 = build_W_chunked(pos, pos_rand, rp_bins[cat_idx], PI_BINS_TUPLE[cat_idx], r_max)
    # else:

    W_path = W_DIR + f"W_{dataset_names[cat_idx]}.npz"
    try:
        assert(Path(W_path).is_file()), "W matrix file not found"
        W_file = np.load(W_path)
        # assert np.array_equal(W_file["gal_id"], gal_id), "galaxy order differs from when W was built"
        assert (W_file["ngal"]==n_gal and W_file['nrand']==len(random_r)), "number of galaxies and randoms does not match"
        assert ((np.shape(W_file["rp_edges"]) == np.shape(rp_bins[cat_idx])) and (np.shape(W_file["pi_edges"])==np.shape(PI_BINS_TUPLE[cat_idx]))), "rp or pi bins do not match saved file"
        assert (np.allclose(W_file["rp_edges"], rp_bins[cat_idx]) and np.allclose(W_file["pi_edges"], PI_BINS_TUPLE[cat_idx])), "rp or pi bins do not match saved file"
        W1, W2 = jnp.asarray(W_file["W1"]), jnp.asarray(W_file["W2"])
        print("loaded W1, W2 from file")
    except AssertionError as e:
        print(f"Assertion failed: {e}")
        print('Computing W matrix now.')

        i_idx_opt, j_idx_opt = build_neighbor_pairs_numpy(
            pos, r_max, box_size=BOX_SIZE
        )
        i_rand_opt, j_shape_opt = build_cross_pairs(
            pos_rand, pos, r_max
        )
    
        print(f"  N_pairs = {len(i_idx_opt)}")
        print(f"  N_random-shape_pairs = {len(i_rand_opt)}")
        
        W1, W2 = build_W_numpy(pos, pos_rand, i_idx_opt, j_idx_opt, i_rand_opt, j_shape_opt, rp_bins[cat_idx], PI_BINS_TUPLE[cat_idx])
        np.savez(W_path, W1=W1.astype(np.float32), W2=W2.astype(np.float32),
                 rp_edges=rp_bins[cat_idx], pi_edges=PI_BINS_TUPLE[cat_idx], ngal=n_gal, nrand=len(random_r))


    # sep = separation_angle(pos[i_idx_opt], pos[j_idx_opt])
    # sep_rand = separation_angle(pos_rand[i_rand_opt], pos[j_shape_opt])

    # precomputing everything possible to make projection faster
    los = jnp.array([x, y, z]).T
    ncp, west = project_NCP(los)


    return {
        "pos": jnp.array(pos),
        "pos_rand": jnp.array(pos_rand),
        "halo_axisA_x": jnp.asarray(halo_axisA_x),
        "halo_axisA_y": jnp.asarray(halo_axisA_y),
        "halo_axisA_z": jnp.asarray(halo_axisA_z),
        "halo_x": jnp.asarray(halo_x),
        "halo_y": jnp.asarray(halo_y),
        "halo_z": jnp.asarray(halo_z),
        "a": jnp.asarray(a),
        "b": jnp.asarray(b),
        "c": jnp.asarray(c),
        "redshift": jnp.array(redshift),
        "colorrz": jnp.array(colorrz),
        "colorgr": jnp.array(colorgr),
        "luminosity": jnp.array(log_L_over_L0),
        "is_central": jnp.array(is_central),
        "cen_idx": jnp.asarray(np.where(is_central)[0]),
        "sat_idx": jnp.asarray(np.where(~is_central)[0]),
        # "n_gal": n_gal,
        # "n_cent": int(np.sum(is_central)),
        # "n_sat": int(np.sum(~is_central)),
        'W1': jnp.asarray(W1),
        'W2': jnp.asarray(W2),
        'ncp' : jnp.asarray(ncp),
        'west' : jnp.asarray(west),

        # "i_idx": np.array(i_idx_opt),
        # "j_idx": np.array(j_idx_opt),
        # "i_rand": np.array(i_rand_opt),
        # "j_shape": np.array(j_shape_opt),

        # "cos2": np.cos(2*sep),
        # "sin2": np.sin(2*sep),
        # "cos2_rand": np.cos(2*sep_rand),
        # "sin2_rand": np.sin(2*sep_rand)
    }


def get_pi_np(pos_i, pos_j):
    L = (pos_i + pos_j) / 2
    L_norm = np.linalg.norm(L, axis=-1)
    r_parallel = np.sum( (pos_j - pos_i) * L, axis=1) / L_norm
    return r_parallel

def xyz_to_radecr_np(x, y, z):
    r = np.sqrt(x**2 + y**2 + z**2)
    ra = np.arctan2( y, x)
    dec = np.arcsin( z/r )
    return ra, dec, r

def separation_angle_np(pos_i, pos_j):
    # angle from i to j
    rai, deci, ri = xyz_to_radecr_np(pos_i[:,0], pos_i[:,1], pos_i[:,2])
    raj, decj, rj = xyz_to_radecr_np(pos_j[:,0], pos_j[:,1], pos_j[:,2])

    phi_i = np.arctan2( np.sin(raj - rai)*np.cos(decj), 
                        np.cos(deci)*np.sin(decj) - np.sin(deci)*np.cos(decj)*np.cos(raj - rai) )
    return phi_i

def pair_bins_np(pos_i, pos_j, rp_edges, pi_edges):
    Pi = get_pi_np(pos_i, pos_j)
    d2 = np.sum((pos_j - pos_i) ** 2, axis=1)
    rp = np.sqrt(np.maximum(d2 - Pi ** 2, 0.0))          # guard against tiny negative values from rounding
    rb = np.searchsorted(rp_edges, rp, side="right") - 1
    pb = np.searchsorted(pi_edges, Pi, side="right") - 1
    valid = (rb >= 0) & (rb < len(rp_edges) - 1) & (pb >= 0) & (pb < len(pi_edges) - 1)
    return rb, pb, valid

def build_W_numpy(pos, pos_rand, i_dd, j_dd, i_dr, j_dr, rp_edges, pi_edges):
    n_gal, n_rp, n_pi = len(pos), len(rp_edges) - 1, len(pi_edges) - 1
    dpi = pi_edges[1] - pi_edges[0]
    W1 = np.zeros(n_gal * n_rp)
    W2 = np.zeros(n_gal * n_rp)

    for pos_i_all, i_idx, j_idx, sign in [(pos, i_dd, j_dd, +1.0), (pos_rand, i_dr, j_dr, -1.0)]:
        rb, pb, valid = pair_bins_np(pos_i_all[i_idx], pos[j_idx], rp_edges, pi_edges)
        i_idx, j_idx, rb, pb = i_idx[valid], j_idx[valid], rb[valid], pb[valid]   # drop out-of-range pairs now

        counts = np.bincount(rb * n_pi + pb, minlength=n_rp * n_pi).reshape(n_rp, n_pi)
        phi = separation_angle_np(pos_i_all[i_idx], pos[j_idx])
        ok = np.isfinite(phi)
        w = np.where(ok, sign * dpi / counts[rb, pb], 0.0)

        flat = j_idx * n_rp + rb
        W1 += np.bincount(flat, -w * np.cos(2 * phi), n_gal * n_rp)
        W2 += np.bincount(flat, -w * np.sin(2 * phi), n_gal * n_rp)

    return (jnp.asarray(W1.reshape(n_gal, n_rp), dtype=jnp.float32),
            jnp.asarray(W2.reshape(n_gal, n_rp), dtype=jnp.float32))


# build in chunks since some have too many pairs

def iter_blocks(tree, query_pos, r_max, block=50_000, exclude_self=False):
    """Yield (i, j) neighbor pairs, with j looping over query_pos in blocks and i from the full tree."""
    for start in range(0, len(query_pos), block):
        j_block = np.arange(start, min(start + block, len(query_pos)))
        nbrs = tree.query_ball_point(query_pos[j_block], r_max)
        n_per = np.array([len(n) for n in nbrs])
        if n_per.sum() == 0:
            continue
        j = np.repeat(j_block, n_per)
        i = np.concatenate([np.asarray(n, dtype=np.int64) for n in nbrs])
        if exclude_self:
            keep = i != j
            i, j = i[keep], j[keep]
        yield i, j

def build_W_chunked(pos, pos_rand, rp_edges, pi_edges, r_max, block=50_000):
    n_gal, n_rp, n_pi = len(pos), len(rp_edges) - 1, len(pi_edges) - 1
    dpi = pi_edges[1] - pi_edges[0]
    W1 = np.zeros(n_gal * n_rp)
    W2 = np.zeros(n_gal * n_rp)

    for tree, src, exclude_self, sign in [(cKDTree(pos), pos, True, +1.0),
                                          (cKDTree(pos_rand), pos_rand, False, -1.0)]:
        # pass 1: total pair counts per (r_p, Pi) bin
        counts = np.zeros(n_rp * n_pi)
        for i, j in iter_blocks(tree, pos, r_max, block, exclude_self):
            rb, pb, valid = pair_bins_np(src[i], pos[j], rp_edges, pi_edges)
            counts += np.bincount(rb[valid] * n_pi + pb[valid], minlength=n_rp * n_pi)
        counts = counts.reshape(n_rp, n_pi)

        # pass 2: weights, now that the counts are final
        for i, j in iter_blocks(tree, pos, r_max, block, exclude_self):
            rb, pb, valid = pair_bins_np(src[i], pos[j], rp_edges, pi_edges)
            i, j, rb, pb = i[valid], j[valid], rb[valid], pb[valid]
            phi = separation_angle_np(src[i], pos[j])
            w = np.where(np.isfinite(phi), sign * dpi / counts[rb, pb], 0.0)
            flat = j * n_rp + rb
            W1 += np.bincount(flat, -w * np.cos(2 * phi), n_gal * n_rp)
            W2 += np.bincount(flat, -w * np.sin(2 * phi), n_gal * n_rp)

    return (jnp.asarray(W1.reshape(n_gal, n_rp), dtype=jnp.float32),
            jnp.asarray(W2.reshape(n_gal, n_rp), dtype=jnp.float32))



# Setup inference catalog
print(f"\nSetting up INFERENCE catalog (seed={SEED_OPT})...")

data = [load_data(DIFFSKY_DATA_DIR, dataset_name) for dataset_name in dataset_names]

OPT_CATALOG = {}
i = 0
for dataset_name in dataset_names:
    print(dataset_name)
    OPT_CATALOG[dataset_name] = setup_catalog(data[i], i)

    '''
    # same bins for all mu values for one dataset
    print(f"\nFinding bins for " + dataset_name)
    rp_bin_idx, rp_bin_rand, pi_bin_idx, pi_bin_rand, valid_mask, valid_mask_rand, pair_counts, pair_counts_rand = binning(OPT_CATALOG[dataset_name]['pos'], OPT_CATALOG[dataset_name]['pos_rand'], 
                                                                                                                            OPT_CATALOG[dataset_name]['i_idx'], OPT_CATALOG[dataset_name]['j_idx'], 
                                                                                                                            OPT_CATALOG[dataset_name]['i_rand'], OPT_CATALOG[dataset_name]['j_shape'], 
                                                                                                                            RP_BINS_TUPLE[i], PI_BINS_TUPLE[i])
    # binning_vars = {'rp_bin_idx':rp_bin_idx, 'rp_bin_rand':rp_bin_rand, 'pi_bin_idx':pi_bin_idx, 'pi_bin_rand':pi_bin_rand, 
    #                 'valid_mask':valid_mask, 'valid_mask_rand':valid_mask_rand, 'pair_counts':pair_counts, 'pair_counts_rand':pair_counts_rand}

    # OPT_CATALOG[dataset_name]['binning_vars'] = binning_vars
    # W1, W2 = build_wgp_weights(OPT_CATALOG[dataset_name], rp_bins[i], PI_BINS_TUPLE[i])
    # print("none:", np.sum(np.isnan(W1)), np.sum(np.isnan(W2)))

    W1_v2, W2_v2 = build_W_numpy(OPT_CATALOG[dataset_name]['pos'], OPT_CATALOG[dataset_name]['pos_rand'], OPT_CATALOG[dataset_name]['i_idx'], 
                                 OPT_CATALOG[dataset_name]['j_idx'], OPT_CATALOG[dataset_name]['i_rand'], OPT_CATALOG[dataset_name]['j_shape'],
                                 np.asarray(rp_bins[i]), np.asarray(PI_BINS_TUPLE[i]))
    
    # np.testing.assert_allclose(W1, W1_v2, rtol=1e-5, atol=1e-8)
    # np.testing.assert_allclose(W2, W2_v2, rtol=1e-5, atol=1e-8)
    # print('good')

    OPT_CATALOG[dataset_name]['W1'] = W1_v2
    OPT_CATALOG[dataset_name]['W2'] = W2_v2

    # OPT_CATALOG[dataset_name].pop('binning_vars')
    OPT_CATALOG[dataset_name].pop('i_idx')
    OPT_CATALOG[dataset_name].pop('j_idx')
    OPT_CATALOG[dataset_name].pop('i_rand')
    OPT_CATALOG[dataset_name].pop('j_shape')
    '''

    i = i+1

    print(".")


# def single_wgplus_test(key, catalog, x0c, kc, low_c, high_c, x0L, kL, low_L, x0z, kz, low_z):
#     sigmoid_params_color = {"x0": x0c, "k": kc, "y_low": low_c, "y_high": high_c}
#     sigmoid_params_L = {"x0": x0L, "k": kL, "y_low": low_L, "y_high": 1.0}
#     sigmoid_params_z = {"x0": x0z, "k": kz, "y_low": low_z, "y_high": 1.0}
#     if RZ == True:
#         x_list = [catalog['colorrz'], catalog['luminosity'], catalog['redshift']]
#     else:
#         x_list = [catalog['colorgr'], catalog['luminosity'], catalog['redshift']]
#     params_list = [sigmoid_params_color, sigmoid_params_L, sigmoid_params_z]
#     mu = compound_sigmoid(x_list, params_list)

#     x, y, z = catalog['pos'][:,0], catalog['pos'][:,1], catalog['pos'][:,2]
#     a, b, c = catalog['a'], catalog['b'], catalog['c']

#     Lbox = jnp.asarray([1e10, 1e10, 1e10])
#     central_mask = catalog["is_central"]
#     # cen_axes = align_to_halo( key, OPT_CATALOG['halo_axisA_x'][central_mask], OPT_CATALOG['halo_axisA_y'][central_mask], 
#     #                          OPT_CATALOG['halo_axisA_z'][central_mask], mu[central_mask], prim_gal_axis="A" )
#     # sat_axes = align_radially( key, OPT_CATALOG['halo_x'][~central_mask], OPT_CATALOG['halo_y'][~central_mask], 
#     #                           OPT_CATALOG['halo_z'][~central_mask], x[~central_mask], y[~central_mask], z[~central_mask], 
#     #                                                  mu[central_mask], Lbox, prim_gal_axis="A" )
#     cen_axes = align_to_halo( key, catalog['halo_axisA_x'], catalog['halo_axisA_y'], 
#                                 catalog['halo_axisA_z'], mu, prim_gal_axis="A" )
#     sat_axes = align_radially( key, catalog['halo_x'], catalog['halo_y'], 
#                                 catalog['halo_z'], x, y, z, mu, Lbox, prim_gal_axis="A" )
#     # major = jnp.zeros((len(x), 3))
#     # inter = jnp.zeros((len(x), 3))
#     # minor = jnp.zeros((len(x), 3))
#     # major[central_mask], inter[central_mask], minor[central_mask] = cen_axes[0], cen_axes[1], cen_axes[2]
#     # major[~central_mask], inter[~central_mask], minor[~central_mask] = sat_axes[0], sat_axes[1], sat_axes[2]
#     central_mask_3d = jnp.repeat(central_mask[:, None], 3, axis=1)
#     major = jnp.where(central_mask_3d==True, cen_axes[0], sat_axes[0])
#     inter = jnp.where(central_mask_3d==True, cen_axes[1], sat_axes[1])
#     minor = jnp.where(central_mask_3d==True, cen_axes[2], sat_axes[2])

#     e1, e2 = project_shape_to_sky(x, y, z, major, inter, minor, a, b, c)

#     wgplus_v2 = e1 @ catalog['W1'] + e2 @ catalog['W2']

#     wgplus = compute_wgplus_diff(catalog['pos'], catalog['pos_rand'], catalog['i_idx'], 
#                                 catalog['j_idx'], catalog['i_rand'], catalog['j_shape'], 
#                                 RP_BINS_TUPLE, PI_BINS_TUPLE, e1, e2, catalog['cos2'], catalog['sin2'], 
#                                 catalog['cos2_rand'], catalog['sin2_rand'], **(catalog['binning_vars']))
    
#     return jnp.nan_to_num(wgplus, nan=0.0), jnp.nan_to_num(wgplus_v2, nan=0.0)


# Forward model functions
def compute_wgplus_at_params_multi_key(catalog, x0c, kc, low_c, high_c, x0L, kL, low_L, x0z, kz, low_z, base_seed):
# def compute_wgplus_at_params_multi_key(catalog, x0c, kc, low_c, high_c, x0L, kL, low_L, base_seed):
    """
    Compute wgplus averaged over multiple alignment samples
    using different random keys for variance reduction.
    """

    # Use multiple different seeds
    keys = jnp.array([jran.PRNGKey(base_seed + i) for i in range(N_SAMPLES_PER_STEP)])

    # for one dataset, it will have the same mu for each trial
    def get_mu(x0c, kc, low_c, high_c, x0L, kL, low_L, x0z, kz, low_z):
        '''Find mu from sigmoid functions for given parameters'''
    
        sigmoid_params_color = {"x0": x0c, "k": kc, "y_low": low_c, "y_high": high_c}
        sigmoid_params_L = {"x0": x0L, "k": kL, "y_low": low_L, "y_high": 1.0}
        sigmoid_params_z = {"x0": x0z, "k": kz, "y_low": low_z, "y_high": 1.0}
        if USE_REDSHIFT:
            if RZ == True:
                x_list = [catalog['colorrz'], catalog['luminosity'], catalog['redshift']]
            else:
                x_list = [catalog['colorgr'], catalog['luminosity'], catalog['redshift']]
            params_list = [sigmoid_params_color, sigmoid_params_L, sigmoid_params_z]
        elif USE_LUMINOSITY:
            if RZ == True:
                x_list = [catalog['colorrz'], catalog['luminosity']]
            else:
                x_list = [catalog['colorgr'], catalog['luminosity']]
            params_list = [sigmoid_params_color, sigmoid_params_L]
        else:
            if RZ == True:
                x_list = [catalog['colorrz']]
            else:
                x_list = [catalog['colorgr']]
            params_list = [sigmoid_params_color]
        mu = compound_sigmoid(x_list, params_list)
        return mu


    def single_wgplus(key):

        x, y, z = catalog['pos'][:,0], catalog['pos'][:,1], catalog['pos'][:,2]
        a, b, c = catalog['a'], catalog['b'], catalog['c']

        Lbox = jnp.asarray([1e10, 1e10, 1e10])
        # central_mask = catalog["is_central"]
        # cen_axes = align_to_halo( key, OPT_CATALOG['halo_axisA_x'][central_mask], OPT_CATALOG['halo_axisA_y'][central_mask], 
        #                          OPT_CATALOG['halo_axisA_z'][central_mask], mu[central_mask], prim_gal_axis="A" )
        # sat_axes = align_radially( key, OPT_CATALOG['halo_x'][~central_mask], OPT_CATALOG['halo_y'][~central_mask], 
        #                           OPT_CATALOG['halo_z'][~central_mask], x[~central_mask], y[~central_mask], z[~central_mask], 
        # #                                                  mu[central_mask], Lbox, prim_gal_axis="A" )
        
        # cen_axes = align_to_halo( key, catalog['halo_axisA_x'], catalog['halo_axisA_y'], 
        #                             catalog['halo_axisA_z'], mu, prim_gal_axis="A" )
        # sat_axes = align_radially( key, catalog['halo_x'], catalog['halo_y'], 
        #                             catalog['halo_z'], x, y, z, mu, Lbox, prim_gal_axis="A" )
        # central_mask_3d = jnp.repeat(central_mask[:, None], 3, axis=1)
        # major = jnp.where(central_mask_3d==True, cen_axes[0], sat_axes[0])
        # inter = jnp.where(central_mask_3d==True, cen_axes[1], sat_axes[1])
        # minor = jnp.where(central_mask_3d==True, cen_axes[2], sat_axes[2])

        ci, si = catalog["cen_idx"], catalog["sat_idx"]
        x, y, z = catalog["pos"][:, 0], catalog["pos"][:, 1], catalog["pos"][:, 2]
        k_cen, k_sat = jran.split(key)

        cen_axes = align_to_halo(k_cen, catalog["halo_axisA_x"][ci], catalog["halo_axisA_y"][ci],
                                catalog["halo_axisA_z"][ci], mu[ci], prim_gal_axis="A")
        sat_axes = align_radially(k_sat, catalog["halo_x"][si], catalog["halo_y"][si], catalog["halo_z"][si],
                                x[si], y[si], z[si], mu[si], Lbox, prim_gal_axis="A")

        n = x.shape[0]
        def assemble(c, s):
            return jnp.zeros((n, 3)).at[ci].set(c).at[si].set(s)
        major, inter, minor = (assemble(cen_axes[m], sat_axes[m]) for m in range(3))

        # e1_old, e2_old = project_shape_to_sky(x, y, z, major, inter, minor, a, b, c)
        e1, e2 = project_shape_fast(major, inter, catalog['west'], catalog['ncp'], a, b, c)
        # print(np.max(np.abs(e1_old - e1)), np.max(np.abs(e2_old - e2)))

        wgplus = e1 @ catalog['W1'] + e2 @ catalog['W2']
        
        return jnp.nan_to_num(wgplus, nan=0.0)

    mu = get_mu(x0c, kc, low_c, high_c, x0L, kL, low_L, x0z, kz, low_z)
    wgplus_list = jax.vmap(single_wgplus)(keys)
    # model_std = jnp.std(wgplus_list, axis=0)
    return jnp.mean(wgplus_list, axis=0)


def model_noise(params, catalogs, n_real=5):
    if "frac_c" in params:
        params["high_c"] = params["low_c"] + (0.99 - params["low_c"]) * params["frac_c"]

    # params is dict of parameters that includes x0c, log_kc, low_c, high_c, etc. for all sigmoids that are used
    # color and luminosity have log_k, redshift just k
    # but some parameters are not present if all are not used

    p = {}
    p['x0c'] = params['x0c']
    p['kc'] = np.exp(params['log_kc'])
    p['low_c'] = params['low_c']
    p['high_c'] = params['high_c']

    if USE_LUMINOSITY:
        p['x0L'] = params['x0L']
        p['low_L'] = params['low_L']
        if FIX_K:
            p['kL'] = 8.0
        else:
            p['kL'] = jnp.exp(params['log_kL'])
    else:
        p['x0L'] = 0.0
        p['low_L'] = 0.0
        p['kL'] = 0.0
    
    if USE_REDSHIFT:
        p['x0z'] = params['x0z']
        p['low_z'] = params['low_z']
        if FIX_K:
            p['kz'] = 8.0
        else:
            p['kz'] = params['kz']
    else:
        p['x0z'] = 0.0
        p['low_z'] = 0.0
        p['kz'] = 0.0   

    preds = np.stack([
        np.concatenate([np.asarray(compute_wgplus_at_params_multi_key(
            cat, p["x0c"], p["kc"], p["low_c"], p["high_c"],
            p["x0L"], p["kL"], p["low_L"],
            p["x0z"], p["kz"], p["low_z"], 1000 + 10 * s))
            for cat in catalogs])
        for s in range(n_real)])

    return preds.std(axis=0)

def model_test(catalogs, wgplus_obs, wgplus_cov):
    BASE_SEED = 12345
    wgplus_std = jnp.sqrt(jnp.diag(wgplus_cov))

    # force low_c < high_c
    x0c = numpyro.sample("x0c", dist.Uniform(MIN_X0C, MAX_X0C))
    low_c = numpyro.sample("low_c", dist.Uniform(-0.99, 0.99))
    frac_c = numpyro.sample("frac_c", dist.Uniform(0.0, 1.0))
    high_c = numpyro.deterministic("high_c", low_c + (0.99 - low_c) * frac_c)
    # numpyro.factor("uniform_triangle", jnp.log(0.99 - low_c))   # makes p(low_c, high_c) uniform on low_c < high_c
    # low_c = numpyro.sample("low_c", dist.Uniform(0.01, 0.99))
    # high_c = numpyro.sample("high_c", dist.Uniform(0.01, 0.99))
    if FIX_K == False:
        # kc = numpyro.sample("kc", dist.Uniform(MIN_KC, MAX_KC))
        log_kc = numpyro.sample("log_kc", dist.Uniform(jnp.log(MIN_KC), jnp.log(MAX_KC)))
        kc = numpyro.deterministic("kc", jnp.exp(log_kc))
    else:
        kc = 8.0

    if USE_LUMINOSITY:
        x0L = numpyro.sample("x0L", dist.Uniform(MIN_X0L, MAX_X0L))
        low_L = numpyro.sample("low_L", dist.Uniform(-0.99, 0.99))
        if FIX_K == False:
            # kL = numpyro.sample("kL", dist.Uniform(MIN_KL, MAX_KL))
            log_kL = numpyro.sample("log_kL", dist.Uniform(jnp.log(MIN_KL), jnp.log(MAX_KL)))
            kL = numpyro.deterministic("kL", jnp.exp(log_kL))
        else:
            kL = 8.0
    else:
        x0L, kL, low_L = 0.0, 0.0, 0.0

    if USE_REDSHIFT:
        x0z = numpyro.sample("x0z", dist.Uniform(MIN_X0Z, MAX_X0Z))
        low_z = numpyro.sample("low_z", dist.Uniform(-0.99, 0.99))
        if FIX_K == False:
            kz = numpyro.sample("kz", dist.Uniform(MIN_KZ, MAX_KZ))
        else:
            kz = 8.0
    else:
        x0z, kz, low_z = 0.0, 0.0, 0.0

    wgplus_pred = jnp.concatenate([
            compute_wgplus_at_params_multi_key(cat, x0c, kc, low_c, high_c, x0L, kL, low_L, x0z, kz, low_z, BASE_SEED)
            for cat in catalogs
        ])

    numpyro.sample("wgplus", dist.Normal(wgplus_pred, wgplus_std), obs=wgplus_obs)


# NumPyro model and MCMC
def run_mcmc(
    wgplus_obs,
    wgplus_cov,
    rng_key,
    map_params,
    num_warmup=500,
    num_samples=1000,
    num_chains=1,
    use_diagonal=False,
):
    """Run MCMC inference with forward model."""

    BASE_SEED = 12345

    if use_diagonal:
        wgplus_std = jnp.sqrt(jnp.diag(wgplus_cov))

        def model(catalogs, wgplus_obs, wgplus_cov):
            wgplus_std = jnp.sqrt(jnp.diag(wgplus_cov))

            # force low_c < high_c
            x0c = numpyro.sample("x0c", dist.Uniform(MIN_X0C, MAX_X0C))
            low_c = numpyro.sample("low_c", dist.Uniform(-0.99, 0.99))
            frac_c = numpyro.sample("frac_c", dist.Uniform(0.0, 1.0))
            high_c = numpyro.deterministic("high_c", low_c + (0.99 - low_c) * frac_c)
            numpyro.factor("uniform_triangle", jnp.log(0.99 - low_c))   # makes p(low_c, high_c) uniform on low_c < high_c
            # low_c = numpyro.sample("low_c", dist.Uniform(0.01, 0.99))
            # high_c = numpyro.sample("high_c", dist.Uniform(0.01, 0.99))
            if FIX_K == False:
                # kc = numpyro.sample("kc", dist.Uniform(MIN_KC, MAX_KC))
                log_kc = numpyro.sample("log_kc", dist.Uniform(jnp.log(MIN_KC), jnp.log(MAX_KC)))
                kc = numpyro.deterministic("kc", jnp.exp(log_kc))
            else:
                kc = 8.0

            if USE_LUMINOSITY:
                x0L = numpyro.sample("x0L", dist.Uniform(MIN_X0L, MAX_X0L))
                low_L = numpyro.sample("low_L", dist.Uniform(-0.99, 0.99))
                if FIX_K == False:
                    # kL = numpyro.sample("kL", dist.Uniform(MIN_KL, MAX_KL))
                    log_kL = numpyro.sample("log_kL", dist.Uniform(jnp.log(MIN_KL), jnp.log(MAX_KL)))
                    kL = numpyro.deterministic("kL", jnp.exp(log_kL))
                else:
                    kL = 8.0
            else:
                x0L, kL, low_L = 0.0, 0.0, 0.0

            if USE_REDSHIFT:
                x0z = numpyro.sample("x0z", dist.Uniform(MIN_X0Z, MAX_X0Z))
                if FIX_K == False:
                    kz = numpyro.sample("kz", dist.Uniform(MIN_KZ, MAX_KZ))
                else:
                    kz = 8.0
                low_z = numpyro.sample("low_z", dist.Uniform(-0.99, 0.99))
            else:
                x0z, kz, low_z = 0.0, 0.0, 0.0
                
            wgplus_pred = jnp.concatenate([
                    compute_wgplus_at_params_multi_key(cat, x0c, kc, low_c, high_c, x0L, kL, low_L, x0z, kz, low_z, BASE_SEED)
                    for cat in catalogs
                ])
        
            numpyro.sample("wgplus", dist.Normal(wgplus_pred, wgplus_std), obs=wgplus_obs)
    else:

        def model(catalogs, wgplus_obs, wgplus_cov):

            # force low_c < high_c
            x0c = numpyro.sample("x0c", dist.Uniform(MIN_X0C, MAX_X0C))
            low_c = numpyro.sample("low_c", dist.Uniform(-0.99, 0.99))
            frac_c = numpyro.sample("frac_c", dist.Uniform(0.0, 1.0))
            high_c = numpyro.deterministic("high_c", low_c + (0.99 - low_c) * frac_c)
            numpyro.factor("uniform_triangle", jnp.log(0.99 - low_c))   # makes p(low_c, high_c) uniform on low_c < high_c
            # low_c = numpyro.sample("low_c", dist.Uniform(0.01, 0.99))
            # high_c = numpyro.sample("high_c", dist.Uniform(0.01, 0.99))
            if FIX_K == False:
                # kc = numpyro.sample("kc", dist.Uniform(MIN_KC, MAX_KC))
                log_kc = numpyro.sample("log_kc", dist.Uniform(jnp.log(MIN_KC), jnp.log(MAX_KC)))
                kc = numpyro.deterministic("kc", jnp.exp(log_kc))
            else:
                kc = 8.0

            if USE_LUMINOSITY:
                x0L = numpyro.sample("x0L", dist.Uniform(MIN_X0L, MAX_X0L))
                low_L = numpyro.sample("low_L", dist.Uniform(-0.99, 0.99))
                if FIX_K == False:
                    # kL = numpyro.sample("kL", dist.Uniform(MIN_KL, MAX_KL))
                    log_kL = numpyro.sample("log_kL", dist.Uniform(jnp.log(MIN_KL), jnp.log(MAX_KL)))
                    kL = numpyro.deterministic("kL", jnp.exp(log_kL))
                else:
                    kL = 8.0
            else:
                x0L, kL, low_L = 0.0, 0.0, 0.0

            if USE_REDSHIFT:
                x0z = numpyro.sample("x0z", dist.Uniform(MIN_X0Z, MAX_X0Z))
                if FIX_K == False:
                    kz = numpyro.sample("kz", dist.Uniform(MIN_KZ, MAX_KZ))
                else:
                    kz = 8.0
                low_z = numpyro.sample("low_z", dist.Uniform(-0.99, 0.99))
            else:
                x0z, kz, low_z = 0.0, 0.0, 0.0
                
            wgplus_pred = jnp.concatenate([
                    compute_wgplus_at_params_multi_key(cat, x0c, kc, low_c, high_c, x0L, kL, low_L, x0z, kz, low_z, BASE_SEED)
                    for cat in catalogs
                ])

            numpyro.sample(
                "wgplus",
                dist.MultivariateNormal(wgplus_pred, covariance_matrix=wgplus_cov),
                obs=wgplus_obs,
            )

    nuts_kernel = NUTS(
        model,
        dense_mass=True,
        target_accept_prob=0.80,
        max_tree_depth=8,
        init_strategy=init_to_value(values=map_params)
    )

    mcmc = MCMC(
        nuts_kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=True,
        chain_method="vectorized", #"parallel",
        jit_model_args=True,
    )

    catalogs = [0]*len(dataset_names)
    for i, dataset_name in enumerate(dataset_names):
        catalogs[i] = OPT_CATALOG[dataset_name]

    mcmc.run(rng_key, catalogs, wgplus_obs, wgplus_cov,
             extra_fields=("diverging", "accept_prob", "num_steps",
                       "potential_energy", "adapt_state.step_size"))
    return mcmc


# Main execution
def main():
    USE_DIAGONAL = False

    print("\n" + "=" * 80)
    print("Hamiltonian Monte Carlo Inference using w_g+(r_p)")
    # print("Dataset:",dataset_name)
    # print(f"True parameters: μ_cen = {TRUE_MU_CEN:.4f}, μ_sat = {TRUE_MU_SAT:.4f}")
    print(f"N_SAMPLES_PER_STEP = {N_SAMPLES_PER_STEP} (variance reduction)")
    print(f"Covariance: {'Diagonal' if USE_DIAGONAL else 'Full Multivariate Normal'}")
    print(f"MCMC settings: {N_WARMUP} warmup, {N_SAMPLES} samples, {N_CHAINS} chains")
    print("=" * 80)

    # Run MCMC
    print("\nRunning MCMC...")
    start_time = time.time()

    rng_key = jran.PRNGKey(0)

    catalogs = [0]*len(dataset_names)
    i=0
    for dataset_name in dataset_names:
        catalogs[i] = OPT_CATALOG[dataset_name]
        i=i+1
    
    guide = AutoDelta(model_test, init_loc_fn=init_to_uniform)
    svi = SVI(model_test, guide, numpyro.optim.Adam(1e-2), Trace_ELBO())
    res = svi.run(jran.PRNGKey(1), 500, catalogs, WGP_TARGET_JAX, WGP_COV_JAX, stable_update=True)
    map_params = guide.median(res.params)
    print("final loss:", res.losses[-1])
    print("SVI fit:")
    print(map_params)

    # try adding model covariance
    seed = 12345
    model_std = model_noise(map_params, catalogs)
    WGP_COV_TOT = jnp.asarray(WGPLUS_COV + np.diag(model_std ** 2) + 1e-10 * np.eye(N_BINS))

    guide = AutoDelta(model_test, init_loc_fn=init_to_uniform)
    svi = SVI(model_test, guide, numpyro.optim.Adam(1e-2), Trace_ELBO())
    res = svi.run(jran.PRNGKey(1), 500, catalogs, WGP_TARGET_JAX, WGP_COV_TOT, stable_update=True)
    map_params = guide.median(res.params)
    print("final loss:", res.losses[-1])
    print("SVI fit:")
    print(map_params)

    mcmc = run_mcmc(
        WGP_TARGET_JAX,
        WGP_COV_TOT,
        rng_key,
        map_params,
        num_warmup=N_WARMUP,
        num_samples=N_SAMPLES,
        num_chains=N_CHAINS,
        use_diagonal=USE_DIAGONAL,
    )

    elapsed = time.time() - start_time
    print(f"\nMCMC completed in {elapsed / 60:.1f} minutes")

    # Get samples
    samples = mcmc.get_samples()
    vars_samples = []
    vars_names = []

    vars_samples.append(np.array(samples["x0c"]))
    vars_names.append('x0c')
    if FIX_K==False:
        vars_samples.append(np.array(samples["kc"]))
        vars_names.append('kc')
    vars_samples.append(np.array(samples["low_c"]))
    vars_names.append('low_c')
    vars_samples.append(np.array(samples["high_c"]))
    vars_names.append('high_c')

    if USE_LUMINOSITY:
        vars_samples.append(np.array(samples["x0L"]))
        vars_names.append('x0L')
        if FIX_K==False:
            vars_samples.append(np.array(samples["kL"]))
            vars_names.append('kL')
        vars_samples.append(np.array(samples["low_L"]))
        vars_names.append('low_L')

    if USE_REDSHIFT:
        vars_samples.append(np.array(samples["x0z"]))
        vars_names.append('x0z')
        if FIX_K==False:
            vars_samples.append(np.array(samples["kz"]))
            vars_names.append('kz')
        vars_samples.append(np.array(samples["low_z"]))
        vars_names.append('low_z')

    # Print summary
    mcmc.print_summary()

    ef = mcmc.get_extra_fields(group_by_chain=True)
    for c in range(ef["num_steps"].shape[0]):
        steps = np.asarray(ef["num_steps"][c])
        print(f"chain {c}: PE={np.mean(ef['potential_energy'][c]):9.2f}  "
            f"accept={np.mean(ef['accept_prob'][c]):.2f}  "
            f"step={float(ef['adapt_state.step_size'][c][-1]):.3g}  "
            f"steps mean={steps.mean():.0f}  at cap={np.mean(steps >= 255):.0%}  "
            f"div={int(np.sum(ef['diverging'][c]))}")

    # Compute statistics
    print("\n" + "=" * 80)
    print("Posterior Summary")
    print("=" * 80)
    
    means = [0]*len(vars_samples)
    stds = [0]*len(vars_samples)
    for i in range(len(vars_samples)):
        means[i] = np.mean(vars_samples[i])
        stds[i] = np.std(vars_samples[i])

    for i in range(len(vars_names)):
        print(vars_names[i] + f" Mean ± Std: {means[i]:.4f} ± {stds[i]:.4f}")

    nuts = mcmc.get_samples()

    # corner plot
    # arr_nuts = np.column_stack([np.asarray(nuts[k]) for k in vars_names])
    # fig = corner.corner(arr_nuts, labels=vars_names, color="C0", show_titles=True)
    # fig.savefig("corner_nuts.png", dpi=150)


    results = {
        "datasets": dataset_names,
        "samples": samples,
        "params": vars_names,
        "means": means,
        "stds": stds,
        # "posterior_correlation": correlation,
        # "posterior_cov": posterior_cov,
        "wgp_target": np.array(WGPLUS_TARGET),
        "wgp_cov": WGPLUS_COV,
        "rp_mids": RP_MIDS,
        "rp_bins": rp_bins,
        "n_warmup": N_WARMUP,
        "n_samples": N_SAMPLES,
        "n_chains": N_CHAINS,
        "n_samples_per_step": N_SAMPLES_PER_STEP,
        "use_diagonal": USE_DIAGONAL,
        "elapsed_minutes": elapsed / 60,
    }

    results_file = HMC_RESULTS_DIR + "hmc_results_11-12_fixedk.npy"
    i=0
    while Path(results_file).is_file(): # don't overwrite in case I forgot to change the file name
        results_file = HMC_RESULTS_DIR + "hmc_results" + "_test" + str(i) + ".npy" 
        i = i + 1

    np.save(results_file, results, allow_pickle=True)
    print(f"\nResults saved to {results_file}")

    print("\n" + "=" * 80)
    print("HMC inference complete!")
    print("=" * 80)





if __name__ == "__main__":
    # main()


    ### TESTING STUFF ###
    
    catalogs = [0]*len(dataset_names)
    for i, dataset_name in enumerate(dataset_names):
        catalogs[i] = OPT_CATALOG[dataset_name]



    #### LOOKING FOR NAN IN ALIGNMENT FUNCTIONS

    # jax.config.update("jax_debug_nans", True)

    # catalog = catalogs[0]
    # key = jran.PRNGKey(0)
    # ref = catalog["halo_axisA_x"][:1000]  # or build (N,3) ref dirs
    # ref_dirs = jnp.stack([catalog["halo_axisA_x"], catalog["halo_axisA_y"],
    #                     catalog["halo_axisA_z"]], -1)[:1000]

    # def f(mu):
    #     n = sample_watson_orientations(key, ref_dirs, mu)
    #     return jnp.sum(n[:, 0]**2)          # any smooth scalar of the output

    # for m in [-0.5, -0.1, 0.1, 0.5, 0.9, 0.95]:
    #     mu = jnp.full(ref_dirs.shape[0], m)
    #     print(m, jax.grad(f)(mu))

    # rng = np.random.default_rng()
    # mu = rng.uniform(low=-0.99, high=0.99, size=ref_dirs.shape[0])
    # print('random', jax.grad(f)(mu))


    jax.config.update("jax_debug_nans", False)

    N = 3000
    mu = jnp.linspace(-0.999, 0.999, N)
    ref_dirs = jnp.tile(jnp.array([0.0, 0.0, 1.0]), (N, 1))
    key = jran.PRNGKey(0)

    g = jax.grad(lambda m: jnp.sum(sample_watson_orientations(key, ref_dirs, m)[:, 2]**2))(mu)
    bad = ~jnp.isfinite(g)
    print("NaN/inf fraction:", bad.mean())
    print("mu values with bad grads:", mu[bad][:10], "...", mu[bad][-10:])






    # # for name in dataset_names:
    # #     c = OPT_CATALOG[name]
    # #     ug = np.asarray(c["pos"]).mean(0); ur = np.asarray(c["pos_rand"]).mean(0)
    # #     ang = np.degrees(np.arccos(ug @ ur / np.linalg.norm(ug) / np.linalg.norm(ur)))
    # #     print(f"{name:28s} angle between galaxy and random mean directions: {ang:.1f} deg")
        
    # guide = AutoDelta(model_test, init_loc_fn=init_to_uniform)
    # svi = SVI(model_test, guide, numpyro.optim.Adam(1e-2), Trace_ELBO())
    # res = svi.run(jran.PRNGKey(1), 500, catalogs, WGP_TARGET_JAX, WGP_COV_JAX, stable_update=True)
    # map_params = guide.median(res.params)
    # print("final loss:", res.losses[-1])
    # print("SVI fit:")
    # print(map_params)

    # # # try adding model covariance
    # seed = 12345
    # model_std = model_noise(map_params, catalogs)
    # WGP_COV_TOT = jnp.asarray(WGPLUS_COV + np.diag(model_std ** 2) + 1e-10 * np.eye(N_BINS))

    # guide = AutoDelta(model_test, init_loc_fn=init_to_uniform)
    # svi = SVI(model_test, guide, numpyro.optim.Adam(1e-2), Trace_ELBO())
    # res = svi.run(jran.PRNGKey(1), 800, catalogs, WGP_TARGET_JAX, WGP_COV_TOT, stable_update=True)
    # map_params = guide.median(res.params)
    # print("final loss:", res.losses[-1])
    # print("SVI fit:")
    # print(map_params)

    # sigma_tot = np.sqrt(np.diag(np.asarray(WGP_COV_TOT)))
    
    # def chi2_at(p, seed=12345):
    #     pred = np.concatenate([np.asarray(compute_wgplus_at_params_multi_key(
    #         cat, p["x0c"], p["kc"], p["low_c"], p["high_c"], p["x0L"], p["kL"], p["low_L"],
    #         p["x0z"], p["kz"], p["low_z"], seed)) for cat in catalogs])
    #     return pred, ((pred - WGPLUS_TARGET) / sigma_tot) ** 2

    # manual = dict(x0c=1.0, kc=5.87, low_c=0.349, high_c=0.99, x0L=-0.407, kL=6.66, low_L=0.31,
    #                x0z=0.0, kz=0.0, low_z=0.0)
    #             # x0z=0.85, kz=-8.06, low_z=0.416)           # hand-tuned values ("high")
    # fitted = dict(x0c=map_params['x0c'], kc=np.exp(map_params['log_kc']), low_c=map_params['low_c'], 
    #               high_c=(map_params["low_c"] + (0.99 - map_params["low_c"]) * map_params["frac_c"]), 
    #               x0L=map_params['x0L'], kL=np.exp(map_params['log_kL']), low_L=map_params['low_L'], 
    #               x0z=0.0, kz=0.0, low_z=0.0) 
    #             #   x0z=map_params['x0z'], kz=map_params['kz'], low_z=map_params['low_z'])              # SVI result

    # seeds = [12345]#, 22345, 32345, 42345]
    # preds = np.stack([chi2_at(manual, s)[0] for s in seeds])
    # preds_fit = np.stack([chi2_at(fitted, s)[0] for s in seeds])

    # fig, axes = plt.subplots(1, len(dataset_names), figsize=(4 * len(dataset_names), 3.5))
    # for d, ax in enumerate(axes):
    #     sl = slice(d * length, (d + 1) * length)
    #     ax.errorbar(RP_TARGET[sl], RP_TARGET[sl] * WGPLUS_TARGET[sl], RP_TARGET[sl] * sigma_tot[sl], lw=1, marker='o', label='survey')
    #     for k, s in enumerate(seeds):
    #         ax.plot(RP_TARGET[sl], RP_TARGET[sl] * preds[k, sl], lw=1, label='model-manual')
    #         ax.plot(RP_TARGET[sl], RP_TARGET[sl] * preds_fit[k, sl], lw=1, label='model-fit')
    #     # ax.plot(RP_TARGET[sl], RP_TARGET[sl] * preds[:, sl].mean(0), "k", lw=2, label="mean")
    #     ax.set_xscale("log"); ax.set_title(dataset_names[d])
    # axes[0].legend(fontsize=7); 
    # plt.tight_layout(); plt.savefig("check_n10.png", dpi=120)

    # for label, p in [("manual", manual), ("fitted", fitted)]:
    #     pred, r2 = chi2_at(p)
    #     np.save(label+'_pred_wgp.npy', pred)
    #     np.save(label+'_pred_sigma_tot.npy', sigma_tot)
    #     np.save('pred_rp.npy', RP_TARGET)
    #     per_ds = [r2[d * length:(d + 1) * length].sum() for d in range(len(dataset_names))]
    #     other_seeds = [np.sum(chi2_at(p, s)[1]) for s in (1000, 2000, 3000)]
    #     print(f"{label}: chi2 = {r2.sum():.1f}   per dataset: {np.round(per_ds, 1)}   "
    #         f"other seeds: {np.round(other_seeds, 1)}")
        




        

    # def predict(p):
    #     return jnp.concatenate([
    #         compute_wgplus_at_params_multi_key(cat, p["x0c"], np.exp(p["log_kc"]), p["low_c"], p["high_c"],
    #                                         p["x0L"], np.exp(p["log_kL"]), p["low_L"], p["x0z"], p["kz"], p["low_z"], 12345)
    #         for cat in catalogs])

    # sigma = np.sqrt(np.diag(WGPLUS_COV))
    # sigma_model = np.sqrt(np.diag(WGP_COV_TOT))
    # pred = np.asarray(predict(map_params))
    # print(f" chi2 = {np.sum(((pred - WGPLUS_TARGET) / sigma) ** 2):.4g}")

    # fig, axes = plt.subplots(1, len(dataset_names), figsize=(4 * len(dataset_names), 3.5))
    # for d, ax in enumerate(axes):
    #     s = slice(d * length, (d + 1) * length)
    #     ax.errorbar(RP_TARGET[s], RP_TARGET[s]*WGPLUS_TARGET[s], RP_TARGET[s]*sigma[s], fmt="ko", label="data")
    #     ax.errorbar(RP_TARGET[s], RP_TARGET[s]*pred[s], RP_TARGET[s]*sigma_model[s], label="max align")
    #     ax.set_xscale("log"); ax.set_title(dataset_names[d])
    # axes[0].legend()
    # plt.tight_layout(); plt.savefig("wgp_check_10_15.png")

    # init = initialize_model(jran.PRNGKey(0), model_test, model_args=(catalogs, WGP_TARGET_JAX, WGP_COV_JAX))  # expose `model` from run_mcmc to do this
    # args = (catalogs, WGP_TARGET_JAX, WGP_COV_JAX)
    # pe = lambda z: potential_energy(model_test, args, {}, z)

    # z_center = {k: jnp.zeros_like(v) for k, v in init.param_info.z.items()}
    # print("PE:", pe(z_center))
    # print("grad:", jax.grad(pe)(z_center))

    # args = (catalogs, WGP_TARGET_JAX, WGP_COV_JAX)
    # names = ["x0c", "log_kc", "low_c", "high_c", "x0L", "log_kL", "low_L"]
    # pe = lambda z: potential_energy(model_test, args, {}, z)

    # print("targets finite:", bool(np.all(np.isfinite(WGPLUS_TARGET))),
    #     " sigma range:", np.sqrt(np.diag(WGPLUS_COV)).min(), np.sqrt(np.diag(WGPLUS_COV)).max())

    # rng = np.random.default_rng(0)
    # for t in range(3):
    #     z = {k: jnp.float32(rng.uniform(-2, 2)) for k in names}   # same range init_to_uniform uses
    #     v, g = jax.value_and_grad(pe)(z)
    #     print(t, "PE =", float(v), {k: float(x) for k, x in g.items()})

    # p = dict(x0c=1.0, kc=2.0, low_c=0.3, high_c=0.8, x0L=-2.0, kL=2.0, low_L=0.3)
    # key = jran.PRNGKey(12345)
    # Lbox = jnp.asarray([1e10, 1e10, 1e10])

    # for name, cat in zip(dataset_names, catalogs):
    #     mu = compound_sigmoid([cat["colorrz"], cat["luminosity"]],
    #                         [{"x0": p["x0c"], "k": p["kc"], "y_low": p["low_c"], "y_high": p["high_c"]},
    #                         {"x0": p["x0L"], "k": p["kL"], "y_low": p["low_L"], "y_high": 1.0}])
    #     ci, si = cat["cen_idx"], cat["sat_idx"]
    #     x, y, z = cat["pos"][:, 0], cat["pos"][:, 1], cat["pos"][:, 2]
    #     a, b, c = cat["a"], cat["b"], cat["c"]

    #     def axes_cen(m):
    #         A, B, C = align_to_halo(key, cat["halo_axisA_x"][ci], cat["halo_axisA_y"][ci],
    #                                 cat["halo_axisA_z"][ci], m, prim_gal_axis="A")
    #         return jnp.sum(A + B + C)
    #     def e_cen(m):
    #         A, B, C = align_to_halo(key, cat["halo_axisA_x"][ci], cat["halo_axisA_y"][ci],
    #                                 cat["halo_axisA_z"][ci], m, prim_gal_axis="A")
    #         e1, e2 = shapes_proj_2d_diff(x[ci], y[ci], z[ci], A, B, C, a[ci], b[ci], c[ci])
    #         return jnp.sum(e1 + e2)
    #     def e_sat(m):
    #         A, B, C = align_radially(key, cat["halo_x"][si], cat["halo_y"][si], cat["halo_z"][si],
    #                                 x[si], y[si], z[si], m, Lbox, prim_gal_axis="A")
    #         e1, e2 = shapes_proj_2d_diff(x[si], y[si], z[si], A, B, C, a[si], b[si], c[si])
    #         return jnp.sum(e1 + e2)

    #     bad_ax = ~np.isfinite(np.asarray(jax.grad(axes_cen)(mu[ci])))
    #     bad_ec = ~np.isfinite(np.asarray(jax.grad(e_cen)(mu[ci])))
    #     bad_es = ~np.isfinite(np.asarray(jax.grad(e_sat)(mu[si])))
    #     print(f"{name}: centrals bad in alignment={bad_ax.sum()}, after projection={bad_ec.sum()}; "
    #         f"satellites bad after projection={bad_es.sum()}")
    #     for k in ["a", "b", "c"]:
    #         v = np.asarray(cat[k])
    #         print(f"   {k}: <=0: {(v <= 0).sum()}, non-finite: {(~np.isfinite(v)).sum()}")
    #     if bad_ec.any():
    #         idx = np.where(bad_ec)[0][:5]
    #         print("   bad centrals a,b,c:", np.asarray(a[ci])[idx], np.asarray(b[ci])[idx], np.asarray(c[ci])[idx])

    # # below: finding best fit, had to use random initial positions. (without init_loc_fn=init_to_uniform 
    # # it gave the error "Cannot find valid initial parameters. Please check your model again.")
    # #  some issue with inf gradients probably. checking above
    ## I think it's fixed now

    # guide = AutoDelta(model_test, init_loc_fn=init_to_uniform)
    # svi = SVI(model_test, guide, numpyro.optim.Adam(1e-2), Trace_ELBO())
    # res = svi.run(jran.PRNGKey(1), 500, catalogs, WGP_TARGET_JAX, WGP_COV_JAX, stable_update=True)

    # map_params = guide.median(res.params)
    # print("final loss:", res.losses[-1])
    # print("SVI fit:")
    # print(map_params)

    # # try adding model covariance
    # seed = 12345
    # model_std = model_noise(map_params, catalogs)
    # WGP_COV_TOT = jnp.asarray(WGPLUS_COV + np.diag(model_std ** 2) + 1e-10 * np.eye(N_BINS))

    # guide = AutoDelta(model_test, init_loc_fn=init_to_uniform)
    # svi = SVI(model_test, guide, numpyro.optim.Adam(1e-2), Trace_ELBO())
    # res = svi.run(jran.PRNGKey(1), 1000, catalogs, WGP_TARGET_JAX, WGP_COV_TOT, stable_update=True)
    # map_params = guide.median(res.params)
    # print("final loss:", res.losses[-1])
    # print("SVI fit:")
    # print(map_params)

    # trying to plot

    # guide_lap = AutoLaplaceApproximation(model_test, init_loc_fn=init_to_value(values=map_params))
    # svi_lap = SVI(model_test, guide_lap, numpyro.optim.Adam(1e-3), Trace_ELBO())
    # res_lap = svi_lap.run(jran.PRNGKey(1), 300, catalogs, WGP_TARGET_JAX, WGP_COV_TOT, stable_update=True)

    # post = guide_lap.sample_posterior(jran.PRNGKey(2), res_lap.params, sample_shape=(5000,))

    # names = ["x0c", "log_kc", "low_c", "high_c", "x0L", "log_kL", "low_L"]
    # arr = np.column_stack([np.asarray(post[k]) for k in names])

    # fig = corner.corner(arr, labels=names, show_titles=True, quantiles=[0.16, 0.5, 0.84],
    #                     truths=[float(map_params[k]) for k in names], truth_color="C3")
    # fig.savefig("svi_laplace_corner.png", dpi=150)

    # guide_mvn = AutoMultivariateNormal(model_test, init_loc_fn=init_to_value(values=map_params), init_scale=0.05)
    # svi_mvn = SVI(model_test, guide_mvn, numpyro.optim.Adam(5e-3), Trace_ELBO(num_particles=4))
    # res_mvn = svi_mvn.run(jran.PRNGKey(3), 2000, catalogs, WGP_TARGET_JAX, WGP_COV_TOT, stable_update=True)

    # plt.figure(); plt.plot(res_mvn.losses); plt.yscale("symlog"); plt.savefig("mvn_loss.png")
    # post = guide_mvn.sample_posterior(jran.PRNGKey(4), res_mvn.params, sample_shape=(5000,))


    # test fit compared to zero or perfect alignment

    # def predict(p):
    #     return jnp.concatenate([
    #         compute_wgplus_at_params_multi_key(cat, p["x0c"], p["kc"], p["low_c"], p["high_c"],
    #                                         p["x0L"], p["kL"], p["low_L"], 12345)
    #         for cat in catalogs])

    # p_hi = dict(x0c=1.0, kc=1.0, low_c=0.99, high_c=0.99, x0L=-2.0, kL=1.0, low_L=0.99)        # mu ≈ 1 everywhere
    # p_lo = {**p_hi, "low_c": 0.01, "high_c": 0.01}        # mu ≈ 0 everywhere

    # sigma = np.sqrt(np.diag(WGPLUS_COV))
    # pred_hi, pred_lo = np.asarray(predict(p_hi)), np.asarray(predict(p_lo))
    # pred_map = np.asarray(predict(dict(x0c=1.1, kc=4.5, low_c=0.0, high_c=0.95, x0L=-1.7, kL=1.5, low_L=0.3)))

    # for name, pr in [("max align", pred_hi), ("no align", pred_lo), ("SVI result", pred_map)]:
    #     print(f"{name:10s} chi2 = {np.sum(((pr - WGPLUS_TARGET) / sigma) ** 2):.4g}")

    # fig, axes = plt.subplots(1, len(dataset_names), figsize=(4 * len(dataset_names), 3.5))
    # for d, ax in enumerate(axes):
    #     s = slice(d * length, (d + 1) * length)
    #     ax.errorbar(RP_TARGET[s], RP_TARGET[s]*WGPLUS_TARGET[s], sigma[s], fmt="ko", label="data")
    #     ax.plot(RP_TARGET[s], RP_TARGET[s]*pred_hi[s], label="max align")
    #     ax.plot(RP_TARGET[s], RP_TARGET[s]*pred_lo[s], label="no align")
    #     ax.plot(RP_TARGET[s], RP_TARGET[s]*pred_map[s], "--", label="SVI")
    #     ax.set_xscale("log"); ax.set_title(dataset_names[d])
    # axes[0].legend()
    # plt.tight_layout(); plt.savefig("wgp_check.png")

    # check if the axes orthonormal error happens outside vmap

    # cat = catalogs[0]
    # mu = jnp.full(cat["a"].shape, 0.5)
    # A, B, C = align_to_halo(jran.PRNGKey(0), cat["halo_axisA_x"], cat["halo_axisA_y"],
    #                         cat["halo_axisA_z"], mu, prim_gal_axis="A")

    # print("max |A·B|      :", jnp.max(jnp.abs(jnp.sum(A * B, -1))))
    # print("max |A·C|      :", jnp.max(jnp.abs(jnp.sum(A * C, -1))))
    # print("max |B·C|      :", jnp.max(jnp.abs(jnp.sum(B * C, -1))))
    # print("max ||A|-1|    :", jnp.max(jnp.abs(jnp.linalg.norm(A, axis=-1) - 1)))
    # print("max |AxB - C|  :", jnp.max(jnp.linalg.norm(jnp.cross(A, B) - C, axis=-1)))

    # checking the gradient values directly

    # init = initialize_model(jran.PRNGKey(0), model_test, model_args=(catalogs, WGP_TARGET_JAX, WGP_COV_JAX))  # expose `model` from run_mcmc to do this
    # g = jax.jit(jax.grad(init.potential_fn))
    # for s in range(10):
    #     init_s = initialize_model(jran.PRNGKey(s), model_test, model_args=(catalogs, WGP_TARGET_JAX, WGP_COV_JAX))
    #     grad = g(init_s.param_info.z)
    #     print(s, {k: float(v) for k, v in grad.items()})

    # wgp, wgp_v2 = single_wgplus_test(jran.PRNGKey(12345), OPT_CATALOG[dataset_names[0]], 0.0, 3.0, 0.1, 0.9, -1.0, 6.0, 0.3)
    # print(wgp)
    # print(wgp_v2)
    # print(wgp / wgp_v2)
