"""
Hamiltonian Monte Carlo inference of intrinsic alignment parameters using w_g+(r_p).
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
from intrinsic_alignment_jax_JX import align_to_halo, align_radially
from projection_jax import shapes_proj_2d_diff

from numpyro.infer.util import initialize_model

absl.logging.set_verbosity(absl.logging.ERROR)

print(f"devices: {jax.devices()}")


# Configuration
PI_MAX = 100

# TARGET_PARAMS = np.asarray([0.79, 0.30, 12.54, 0.26, 12.68, 13.48, 1.0])
# HOD_PARAMS_FIXED = TARGET_PARAMS[2:]
# TRUE_MU_CEN = 0.79
# TRUE_MU_SAT = 0.30

MIN_X0C = -1.0
MAX_X0C = 4.0
MIN_KC = 0.01
MAX_KC = 20.0
MIN_X0L = -6.0
MAX_X0L = 2.0
MIN_KL = 0.01
MAX_KL = 20.0

MAX_MU = 0.95
BOX_SIZE = 250.0 # this is not actually used

# Increase samples per step for variance reduction
N_SAMPLES_PER_STEP = 2 #5

# Seed for inference catalog
SEED_OPT = 999

# MCMC settings
N_WARMUP = 10
N_SAMPLES = 10
N_CHAINS = 4
# numpyro.set_host_device_count(N_CHAINS)


# Load target omega and covariance
print("\nLoading target w_g+(r_p) and covariance...")

DIFFSKY_DATA_DIR = "/home/i.reed/diffsky_hlwas_cuts/"
HMC_RESULTS_DIR = "/home/i.reed/HMC/results/"

## TARGET ARRAYS MUST ALL HAVE THE SAME LENGTH OR JAX VMAP LATER WILL NOT WORK
dataset_names = ['eBOSS_lrg_SMALL', 'eBOSS_elg_SMALL']
dataset_idxs = list(range(0, len(dataset_names)))

### MULTIPLE DATASETS
# this only works with diagonal 
WGPLUS_TARGET = np.array([])
RP_TARGET = np.array([])
WGPLUS_DWGP = np.array([])
length = 11
start = 4
for dataset_name in dataset_names:
    WGPLUS_TARGET = np.append(WGPLUS_TARGET, np.load("/home/i.reed/HMC/survey_" + dataset_name + "_wgp.npy")[start:start+length])
    WGPLUS_DWGP = np.append(WGPLUS_DWGP, np.load("/home/i.reed/HMC/survey_" + dataset_name + "_dwgp.npy")[start:start+length])
    RP_TARGET = np.append(RP_TARGET, np.load("/home/i.reed/HMC/survey_" + dataset_name + "_rp.npy")[start:start+length])
WGPLUS_COV = np.diag(WGPLUS_DWGP)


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

rp_bins = np.logspace(np.log10(np.min(RP_TARGET[0:length])), np.log10(np.max(RP_TARGET[0:length])), length + 1)
RP_BINS_TUPLE = tuple(rp_bins.tolist())
RP_MIDS = np.sqrt(rp_bins[:-1] * rp_bins[1:])
PI_BINS_TUPLE = tuple(np.linspace(-PI_MAX, PI_MAX, 21))


# Helper functions
def load_data(data_dir, dataset_name):
    data = {}
    with h5py.File(data_dir + dataset_name + '.hdf5') as file:
        for key in file:
            data[key] = file[key][:]
    return data

def luminosity_from_mag(r_mag, x, y, z):
    '''
    returns log(L/L0)
        Where L is the luminosity in units of L_solar, defined as 10**((mag_sun - r_abs_mag) / 2.5).
        r_abs_mag is the absolute magnitude in the LSST r band.
        And L0 is a reference value defined as the luminosity (using the equation above) of a galaxy with r_abs_mag = -22.
    '''
    d = np.sqrt(x**2 + y**2 + z**2)
    r_abs_mag = r_mag - 5*np.log10(d* 10**6) + 5

    L_over_L0 = 10**((22 - r_abs_mag) / 2.5)

    return np.log10(L_over_L0)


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
        return -w * np.cos(2 * phi), -w * np.sin(2 * phi)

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

## replace with loading in my saved catalog + adding alignment according to params?
## returns pos, ref_dirs (I think this is halo axis for centrals, vector from halo center to galaxy for sats), 
#  is_central, and no. of gals, cens, and sats
# DONT NEED REF_DIRS because this is done in alignment functions
def setup_catalog(data):
    """Find positions, etc. for one target dataset."""

    # sub_halo_id = np.array(meta["sub_halo_id_per_gal"])
    # host_idx = np.array(meta["host_idx_per_gal"])

    cosmo = Cosmology.read(DIFFSKY_DATA_DIR + "cosmo.ecsv", format="ascii.ecsv")
    ra, dec, redshift = data['ra_obs'][:], data['dec_obs'][:], data['redshift'][:]
    r = cosmo.comoving_distance(redshift).to("Mpc").value
    is_central = data['central'] == 1
    x, y, z = data['x'][:], data['y'][:], data['z'][:]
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
    halo_x = data['x_host'][:]
    halo_y = data['y_host'][:]
    halo_z = data['z_host'][:]
    a = data['r50_disk'][:]
    b = data['b_over_a_disk'][:] * a
    c = data['c_over_a_disk'][:] * a

    r_mag, z_mag = data['lsst_r'][:], data['lsst_z'][:]
    colorrz = r_mag - z_mag
    log_L_over_L0 = luminosity_from_mag(r_mag, x, y, z)

    print(f"  N_galaxies = {n_gal}")
    print(f"  N_centrals = {int(np.sum(is_central))}")
    print(f"  N_satellites = {int(np.sum(~is_central))}")

    i_idx_opt, j_idx_opt = build_neighbor_pairs_numpy(
        pos, rp_bins[-1], box_size=BOX_SIZE
    )
    i_rand_opt, j_shape_opt = build_cross_pairs(
        pos, pos_rand, rp_bins[-1]
    )

    print(f"  N_pairs = {len(i_idx_opt)}")

    sep = separation_angle(pos[i_idx_opt], pos[j_idx_opt])
    sep_rand = separation_angle(pos_rand[i_rand_opt], pos[j_shape_opt])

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
        "colorrz": jnp.array(colorrz),
        "luminosity": jnp.array(log_L_over_L0),
        "is_central": jnp.array(is_central),
        # "n_gal": n_gal,
        # "n_cent": int(np.sum(is_central)),
        # "n_sat": int(np.sum(~is_central)),
        "i_idx": jnp.array(i_idx_opt),
        "j_idx": jnp.array(j_idx_opt),
        "i_rand": jnp.array(i_rand_opt),
        "j_shape": jnp.array(j_shape_opt),
        "cos2": jnp.cos(2*sep),
        "sin2": jnp.sin(2*sep),
        "cos2_rand": jnp.cos(2*sep_rand),
        "sin2_rand": jnp.sin(2*sep_rand)
    }



# Setup inference catalog
print(f"\nSetting up INFERENCE catalog (seed={SEED_OPT})...")

data = [load_data(DIFFSKY_DATA_DIR, dataset_name) for dataset_name in dataset_names]

OPT_CATALOG = {}
i = 0
for dataset_name in dataset_names:
    print(dataset_name)
    OPT_CATALOG[dataset_name] = setup_catalog(data[i])
    i = i+1

    # same bins for all mu values for one dataset
    print(f"\nFinding bins for " + dataset_name)
    rp_bin_idx, rp_bin_rand, pi_bin_idx, pi_bin_rand, valid_mask, valid_mask_rand, pair_counts, pair_counts_rand = binning(OPT_CATALOG[dataset_name]['pos'], OPT_CATALOG[dataset_name]['pos_rand'], 
                                                                                                                            OPT_CATALOG[dataset_name]['i_idx'], OPT_CATALOG[dataset_name]['j_idx'], 
                                                                                                                            OPT_CATALOG[dataset_name]['i_rand'], OPT_CATALOG[dataset_name]['j_shape'], 
                                                                                                                            RP_BINS_TUPLE, PI_BINS_TUPLE)
    binning_vars = {'rp_bin_idx':rp_bin_idx, 'rp_bin_rand':rp_bin_rand, 'pi_bin_idx':pi_bin_idx, 'pi_bin_rand':pi_bin_rand, 
                    'valid_mask':valid_mask, 'valid_mask_rand':valid_mask_rand, 'pair_counts':pair_counts, 'pair_counts_rand':pair_counts_rand}
    OPT_CATALOG[dataset_name]['binning_vars'] = binning_vars

    W1, W2 = build_wgp_weights(OPT_CATALOG[dataset_name], rp_bins, PI_BINS_TUPLE)
    OPT_CATALOG[dataset_name]['W1'] = W1
    OPT_CATALOG[dataset_name]['W2'] = W2

    print(".")


def single_wgplus_test(key, catalog, x0c, kc, low_c, high_c, x0L, kL, low_L):
    sigmoid_params_colorrz = {"x0": x0c, "k": kc, "y_low": low_c, "y_high": high_c}
    sigmoid_params_L = {"x0": x0L, "k": kL, "y_low": low_L, "y_high": 1.0}
    x_list = [catalog['colorrz'], catalog['luminosity']]
    params_list = [sigmoid_params_colorrz, sigmoid_params_L]
    mu = compound_sigmoid(x_list, params_list)

    x, y, z = catalog['pos'][:,0], catalog['pos'][:,1], catalog['pos'][:,2]
    a, b, c = catalog['a'], catalog['b'], catalog['c']

    Lbox = jnp.asarray([1e10, 1e10, 1e10])
    central_mask = catalog["is_central"]
    # cen_axes = align_to_halo( key, OPT_CATALOG['halo_axisA_x'][central_mask], OPT_CATALOG['halo_axisA_y'][central_mask], 
    #                          OPT_CATALOG['halo_axisA_z'][central_mask], mu[central_mask], prim_gal_axis="A" )
    # sat_axes = align_radially( key, OPT_CATALOG['halo_x'][~central_mask], OPT_CATALOG['halo_y'][~central_mask], 
    #                           OPT_CATALOG['halo_z'][~central_mask], x[~central_mask], y[~central_mask], z[~central_mask], 
    #                                                  mu[central_mask], Lbox, prim_gal_axis="A" )
    cen_axes = align_to_halo( key, catalog['halo_axisA_x'], catalog['halo_axisA_y'], 
                                catalog['halo_axisA_z'], mu, prim_gal_axis="A" )
    sat_axes = align_radially( key, catalog['halo_x'], catalog['halo_y'], 
                                catalog['halo_z'], x, y, z, mu, Lbox, prim_gal_axis="A" )
    # major = jnp.zeros((len(x), 3))
    # inter = jnp.zeros((len(x), 3))
    # minor = jnp.zeros((len(x), 3))
    # major[central_mask], inter[central_mask], minor[central_mask] = cen_axes[0], cen_axes[1], cen_axes[2]
    # major[~central_mask], inter[~central_mask], minor[~central_mask] = sat_axes[0], sat_axes[1], sat_axes[2]
    central_mask_3d = jnp.repeat(central_mask[:, None], 3, axis=1)
    major = jnp.where(central_mask_3d==True, cen_axes[0], sat_axes[0])
    inter = jnp.where(central_mask_3d==True, cen_axes[1], sat_axes[1])
    minor = jnp.where(central_mask_3d==True, cen_axes[2], sat_axes[2])

    e1, e2 = shapes_proj_2d_diff(x, y, z, major, inter, minor, a, b, c)

    wgplus_v2 = e1 @ catalog['W1'] + e2 @ catalog['W2']

    wgplus = compute_wgplus_diff(catalog['pos'], catalog['pos_rand'], catalog['i_idx'], 
                                catalog['j_idx'], catalog['i_rand'], catalog['j_shape'], 
                                RP_BINS_TUPLE, PI_BINS_TUPLE, e1, e2, catalog['cos2'], catalog['sin2'], 
                                catalog['cos2_rand'], catalog['sin2_rand'], **(catalog['binning_vars']))
    
    return jnp.nan_to_num(wgplus, nan=0.0), jnp.nan_to_num(wgplus_v2, nan=0.0)

# Forward model functions
def compute_wgplus_at_params_multi_key(catalog, x0c, kc, low_c, high_c, x0L, kL, low_L, base_seed):
    """
    Compute wgplus averaged over multiple alignment samples
    using different random keys for variance reduction.
    """

    # Use multiple different seeds
    keys = jnp.array([jran.PRNGKey(base_seed + i) for i in range(N_SAMPLES_PER_STEP)])

    # for one dataset, it will have the same mu for each trial
    def get_mu(x0c, kc, low_c, high_c, x0L, kL, low_L):
        '''Find mu from sigmoid functions for given parameters'''
    
        sigmoid_params_colorrz = {"x0": x0c, "k": kc, "y_low": low_c, "y_high": high_c}
        sigmoid_params_L = {"x0": x0L, "k": kL, "y_low": low_L, "y_high": 1.0}
        x_list = [catalog['colorrz'], catalog['luminosity']]
        params_list = [sigmoid_params_colorrz, sigmoid_params_L]
        mu = compound_sigmoid(x_list, params_list)
        return mu


    def single_wgplus(key):
        # mu_per_gal = jnp.where(OPT_CATALOG["is_central"], mu_cen, mu_sat)
        # ori = sample_watson_orientations(key, OPT_CATALOG["ref_dirs"], mu_per_gal)
        # ori = jnp.where(jnp.isnan(ori), OPT_CATALOG["ref_dirs"], ori)

        x, y, z = catalog['pos'][:,0], catalog['pos'][:,1], catalog['pos'][:,2]
        a, b, c = catalog['a'], catalog['b'], catalog['c']

        Lbox = jnp.asarray([1e10, 1e10, 1e10])
        central_mask = catalog["is_central"]
        # cen_axes = align_to_halo( key, OPT_CATALOG['halo_axisA_x'][central_mask], OPT_CATALOG['halo_axisA_y'][central_mask], 
        #                          OPT_CATALOG['halo_axisA_z'][central_mask], mu[central_mask], prim_gal_axis="A" )
        # sat_axes = align_radially( key, OPT_CATALOG['halo_x'][~central_mask], OPT_CATALOG['halo_y'][~central_mask], 
        #                           OPT_CATALOG['halo_z'][~central_mask], x[~central_mask], y[~central_mask], z[~central_mask], 
        #                                                  mu[central_mask], Lbox, prim_gal_axis="A" )
        cen_axes = align_to_halo( key, catalog['halo_axisA_x'], catalog['halo_axisA_y'], 
                                    catalog['halo_axisA_z'], mu, prim_gal_axis="A" )
        sat_axes = align_radially( key, catalog['halo_x'], catalog['halo_y'], 
                                    catalog['halo_z'], x, y, z, mu, Lbox, prim_gal_axis="A" )
        # major = jnp.zeros((len(x), 3))
        # inter = jnp.zeros((len(x), 3))
        # minor = jnp.zeros((len(x), 3))
        # major[central_mask], inter[central_mask], minor[central_mask] = cen_axes[0], cen_axes[1], cen_axes[2]
        # major[~central_mask], inter[~central_mask], minor[~central_mask] = sat_axes[0], sat_axes[1], sat_axes[2]
        central_mask_3d = jnp.repeat(central_mask[:, None], 3, axis=1)
        major = jnp.where(central_mask_3d==True, cen_axes[0], sat_axes[0])
        inter = jnp.where(central_mask_3d==True, cen_axes[1], sat_axes[1])
        minor = jnp.where(central_mask_3d==True, cen_axes[2], sat_axes[2])

        e1, e2 = shapes_proj_2d_diff(x, y, z, major, inter, minor, a, b, c)

        wgplus = e1 @ catalog['W1'] + e2 @ catalog['W2']

        # wgplus = compute_wgplus_diff(catalog['pos'], catalog['pos_rand'], catalog['i_idx'], 
        #                             catalog['j_idx'], catalog['i_rand'], catalog['j_shape'], 
        #                             RP_BINS_TUPLE, PI_BINS_TUPLE, e1, e2, catalog['cos2'], catalog['sin2'], 
        #                             catalog['cos2_rand'], catalog['sin2_rand'], **(catalog['binning_vars']))
        
        return jnp.nan_to_num(wgplus, nan=0.0)

    mu = get_mu(x0c, kc, low_c, high_c, x0L, kL, low_L)
    wgplus_list = jax.vmap(single_wgplus)(keys)
    return jnp.mean(wgplus_list, axis=0)


def model_test(catalogs, wgplus_obs, wgplus_cov):
    BASE_SEED = 12345
    wgplus_std = jnp.sqrt(jnp.diag(wgplus_cov))

    wgplus_std = jnp.sqrt(jnp.diag(wgplus_cov))
    # mu_cen = numpyro.sample("mu_cen", dist.Uniform(-MAX_MU, MAX_MU))
    # mu_sat = numpyro.sample("mu_sat", dist.Uniform(-MAX_MU, MAX_MU))
    # omega_pred = compute_wgplus_at_params_multi_key(mu_cen, mu_sat, BASE_SEED)

    x0c = numpyro.sample("x0c", dist.Uniform(MIN_X0C, MAX_X0C))
    # kc = numpyro.sample("kc", dist.Uniform(MIN_KC, MAX_KC))
    log_kc = numpyro.sample("log_kc", dist.Uniform(jnp.log(MIN_KC), jnp.log(MAX_KC)))
    kc = numpyro.deterministic("kc", jnp.exp(log_kc))
    low_c = numpyro.sample("low_c", dist.Uniform(0.0, 1.0))
    high_c = numpyro.sample("high_c", dist.Uniform(0.0, 1.0))
    x0L = numpyro.sample("x0L", dist.Uniform(MIN_X0L, MAX_X0L))
    kL = numpyro.sample("kL", dist.Uniform(MIN_KL, MAX_KL))
    low_L = numpyro.sample("low_L", dist.Uniform(0.0, 1.0))

    wgplus_pred = jnp.concatenate([
        compute_wgplus_at_params_multi_key(cat, x0c, kc, low_c, high_c, x0L, kL, low_L, BASE_SEED)
        for cat in catalogs
    ])

    numpyro.sample("wgplus", dist.Normal(wgplus_pred, wgplus_std), obs=wgplus_obs)


# NumPyro model and MCMC
def run_mcmc(
    wgplus_obs,
    wgplus_cov,
    rng_key,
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
            # mu_cen = numpyro.sample("mu_cen", dist.Uniform(-MAX_MU, MAX_MU))
            # mu_sat = numpyro.sample("mu_sat", dist.Uniform(-MAX_MU, MAX_MU))
            # omega_pred = compute_wgplus_at_params_multi_key(mu_cen, mu_sat, BASE_SEED)

            x0c = numpyro.sample("x0c", dist.Uniform(MIN_X0C, MAX_X0C))
            # kc = numpyro.sample("kc", dist.Uniform(MIN_KC, MAX_KC))
            log_kc = numpyro.sample("log_kc", dist.Uniform(jnp.log(MIN_KC), jnp.log(MAX_KC)))
            kc = numpyro.deterministic("kc", jnp.exp(log_kc))
            low_c = numpyro.sample("low_c", dist.Uniform(0.01, 0.99))
            high_c = numpyro.sample("high_c", dist.Uniform(0.01, 0.99))
            x0L = numpyro.sample("x0L", dist.Uniform(MIN_X0L, MAX_X0L))
            # kL = numpyro.sample("kL", dist.Uniform(MIN_KL, MAX_KL))
            log_kL = numpyro.sample("log_kL", dist.Uniform(jnp.log(MIN_KL), jnp.log(MAX_KL)))
            kL = numpyro.deterministic("kL", jnp.exp(log_kL))
            low_L = numpyro.sample("low_L", dist.Uniform(0.01, 0.99))

            wgplus_pred = jnp.concatenate([
                compute_wgplus_at_params_multi_key(cat, x0c, kc, low_c, high_c, x0L, kL, low_L, BASE_SEED)
                for cat in catalogs
            ])

            numpyro.sample("wgplus", dist.Normal(wgplus_pred, wgplus_std), obs=wgplus_obs)
    else:

        def model():
            x0c = numpyro.sample("x0c", dist.Uniform(MIN_X0C, MAX_X0C))
            kc = numpyro.sample("kc", dist.Uniform(MIN_KC, MAX_KC))
            low_c = numpyro.sample("low_c", dist.Uniform(0.0, 1.0))
            high_c = numpyro.sample("high_c", dist.Uniform(0.0, 1.0))
            x0L = numpyro.sample("x0L", dist.Uniform(MIN_X0L, MAX_X0L))
            kL = numpyro.sample("kL", dist.Uniform(MIN_KL, MAX_KL))
            low_L = numpyro.sample("low_L", dist.Uniform(0.0, 1.0))

            wgplus_pred_list = jnp.zeros((len(dataset_names), length))
            for idx in range(len(dataset_names)):
                wgplus_pred_list = wgplus_pred_list.at[idx, :].set(compute_wgplus_at_params_multi_key(x0c, kc, low_c, high_c, x0L, kL, low_L, BASE_SEED, idx))

            # wgplus_pred_multi_datasets = jax.vmap(compute_wgplus_at_params_multi_key, in_axes=(None, None, None, None, None, None, None, None, 0))
            # wgplus_pred_list = wgplus_pred_multi_datasets(x0c, kc, low_c, high_c, x0L, kL, low_L, BASE_SEED, jnp.array(dataset_idxs))
            wgplus_pred = jnp.ravel(wgplus_pred_list)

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
    )

    mcmc = MCMC(
        nuts_kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=True,
        chain_method="vectorized",
        jit_model_args=True,
    )

    catalogs = [0]*len(dataset_names)
    i=0
    for dataset_name in dataset_names:
        catalogs[i] = OPT_CATALOG[dataset_name]
        i=i+1

    mcmc.run(rng_key, catalogs, wgplus_obs, wgplus_cov)
    return mcmc


# Main execution
def main():
    USE_DIAGONAL = True

    print("\n" + "=" * 80)
    print("Hamiltonian Monte Carlo Inference using w_g+(r_p)")
    print("Dataset:",dataset_name)
    # print(f"True parameters: μ_cen = {TRUE_MU_CEN:.4f}, μ_sat = {TRUE_MU_SAT:.4f}")
    print(f"N_SAMPLES_PER_STEP = {N_SAMPLES_PER_STEP} (variance reduction)")
    print(f"Covariance: {'Diagonal' if USE_DIAGONAL else 'Full Multivariate Normal'}")
    print(f"MCMC settings: {N_WARMUP} warmup, {N_SAMPLES} samples, {N_CHAINS} chains")
    print("=" * 80)

    # Run MCMC
    print("\nRunning MCMC...")
    start_time = time.time()

    rng_key = jran.PRNGKey(0)

    mcmc = run_mcmc(
        WGP_TARGET_JAX,
        WGP_COV_JAX,
        rng_key,
        num_warmup=N_WARMUP,
        num_samples=N_SAMPLES,
        num_chains=N_CHAINS,
        use_diagonal=USE_DIAGONAL,
    )

    elapsed = time.time() - start_time
    print(f"\nMCMC completed in {elapsed / 60:.1f} minutes")

    # Get samples
    samples = mcmc.get_samples()
    x0c_samples = np.array(samples["x0c"])
    kc_samples = np.array(samples["kc"])
    low_c_samples = np.array(samples["low_c"])
    high_c_samples = np.array(samples["high_c"])
    x0L_samples = np.array(samples["x0L"])
    kL_samples = np.array(samples["kL"])
    low_L_samples = np.array(samples["low_L"])

    # Print summary
    mcmc.print_summary()

    # Compute statistics
    print("\n" + "=" * 80)
    print("Posterior Summary")
    print("=" * 80)

    vars_samples = [x0c_samples, kc_samples, low_c_samples, high_c_samples, x0L_samples, kL_samples, low_L_samples]
    means = [0]*len(vars_samples)
    stds = [0]*len(vars_samples)
    for i in range(len(vars_samples)):
        means[i] = np.mean(vars_samples[i])
        stds[i] = np.std(vars_samples[i])

    vars_names = ['x0c', 'kc', 'low_c', 'high_c', 'x0L', 'kL', 'low_L']
    for i in range(len(vars_names)):
        print(vars_names[i] + f" Mean ± Std: {means[i]:.4f} ± {stds[i]:.4f}")

    # # Compare to halotools
    # print("\nComparison to halotools-IA posterior:")
    # print("  halotools: μ_cen = 0.7925, μ_sat = 0.2937")
    # print(f"  diffHOD:   μ_cen = {mu_cen_mean:.4f}, μ_sat = {mu_sat_mean:.4f}")
    # print(
    #     f"  Δμ_cen = {mu_cen_mean - 0.7925:.4f} ({(mu_cen_mean - 0.7925) / mu_cen_std:.2f}σ)"
    # )
    # print(
    #     f"  Δμ_sat = {mu_sat_mean - 0.2937:.4f} ({(mu_sat_mean - 0.2937) / mu_sat_std:.2f}σ)"
    # )

    # # Compute correlation
    # posterior_cov = np.cov(mu_cen_samples, mu_sat_samples)
    # correlation = posterior_cov[0, 1] / np.sqrt(
    #     posterior_cov[0, 0] * posterior_cov[1, 1]
    # )
    # print(f"\nPosterior Correlation(μ_cen, μ_sat): {correlation:.4f}")

    # # Save results
    # output_dir = HMC_RESULTS_DIR
    # output_dir.mkdir(exist_ok=True)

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

    results_file = HMC_RESULTS_DIR + "hmc_results_9-30.npy"
    np.save(results_file, results, allow_pickle=True)
    print(f"\nResults saved to {results_file}")

    print("\n" + "=" * 80)
    print("HMC inference complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()


    ### TESTING STUFF

    # catalogs = [0]*len(dataset_names)
    # i=0
    # for dataset_name in dataset_names:
    #     catalogs[i] = OPT_CATALOG[dataset_name]
    #     i=i+1
    # cat = catalogs[0]
    # mu = jnp.full(cat["a"].shape, 0.5)
    # A, B, C = align_to_halo(jran.PRNGKey(0), cat["halo_axisA_x"], cat["halo_axisA_y"],
    #                         cat["halo_axisA_z"], mu, prim_gal_axis="A")

    # print("max |A·B|      :", jnp.max(jnp.abs(jnp.sum(A * B, -1))))
    # print("max |A·C|      :", jnp.max(jnp.abs(jnp.sum(A * C, -1))))
    # print("max |B·C|      :", jnp.max(jnp.abs(jnp.sum(B * C, -1))))
    # print("max ||A|-1|    :", jnp.max(jnp.abs(jnp.linalg.norm(A, axis=-1) - 1)))
    # print("max |AxB - C|  :", jnp.max(jnp.linalg.norm(jnp.cross(A, B) - C, axis=-1)))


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
