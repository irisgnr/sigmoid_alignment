from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jran
import numpy as np
from scipy.spatial import cKDTree
from jax import jit as jjit

import treecorr
import h5py
from modular_alignment import get_galaxy_positions, project_alignments_with_NCP, get_position_angle #, align_to_halo, align_radially
from modular_alignment import to_cartesian
from pathlib import Path
import opencosmo as oc
import matplotlib.pyplot as plt
from randoms_coords_fns import get_randoms, get_randoms_v1, radecz_to_xyz, xyz_to_radecr
from projection import shapes_proj_2d
from alignment_strengths import compound_sigmoid
from astropy.cosmology import Cosmology
from astropy.io import fits
from multiprocessing import Pool
from model import load_data, single_model, occupation_and_randoms #align_and_project, 
import time
# from projection_jax import shapes_proj_2d_diff
# from diff_correlations_sneh import compute_wgplus_sneh, compute_wgplus_with_randoms

from intrinsic_alignment_jax_JX import align_to_halo, align_radially
from projection_jax import project_shape_to_sky, project_shape_fast, project_NCP

def align_and_project(key, data, central_alignment_strength, satellite_alignment_strength):
    central_mask = data['central'] == 1
    
    halo_axisA_x = data['top_host_infall_fof_halo_eigS3X'][:]
    halo_axisA_y = data['top_host_infall_fof_halo_eigS3Y'][:]
    halo_axisA_z = data['top_host_infall_fof_halo_eigS3Z'][:]
    halo_x = data['x_host'][:]
    halo_y = data['y_host'][:]
    halo_z = data['z_host'][:]
    x, y, z = data['x'][:], data['y'][:], data['z'][:]

    # halo alignment for central and radial for sat
    cen_axes = align_to_halo( key, halo_axisA_x[central_mask], halo_axisA_y[central_mask], halo_axisA_z[central_mask],
                                                 central_alignment_strength, prim_gal_axis="A" )
    # cen_major, cen_inter, cen_minor

    Lbox = np.asarray([1e10, 1e10, 1e10])
    sat_axes = align_radially( key, halo_x[~central_mask], halo_y[~central_mask], halo_z[~central_mask], 
                                                     x[~central_mask], y[~central_mask], z[~central_mask], 
                                                     satellite_alignment_strength, Lbox, prim_gal_axis="A" )

    cen_coords = np.array( [x[central_mask], y[central_mask], z[central_mask]] ).T
    sat_coords = np.array( [x[~central_mask], y[~central_mask], z[~central_mask]] ).T
    

    a = data['r50_disk'][:]
    b = data['b_over_a_disk'][:] * a
    c = data['c_over_a_disk'][:] * a

    major = np.zeros((len(x), 3))
    inter = np.zeros((len(x), 3))
    minor = np.zeros((len(x), 3))
    major[central_mask], inter[central_mask], minor[central_mask] = cen_axes[0], cen_axes[1], cen_axes[2]
    major[~central_mask], inter[~central_mask], minor[~central_mask] = sat_axes[0], sat_axes[1], sat_axes[2]
    g_coords = np.array([ x, y, z ]).T
    
    e1, e2 = shapes_proj_2d(x, y, z, major, inter, minor, a, b, c)
    
    return e1, e2


def align_and_project_jax(key, data, mu, west, ncp):
    central_mask = data['central'] == 1
        
    halo_axisA_x = data['top_host_infall_fof_halo_eigS3X'][:]
    halo_axisA_y = data['top_host_infall_fof_halo_eigS3Y'][:]
    halo_axisA_z = data['top_host_infall_fof_halo_eigS3Z'][:]
    halo_x = data['x_host'][:]
    halo_y = data['y_host'][:]
    halo_z = data['z_host'][:]
    x, y, z = data['x_nfw'][:], data['y_nfw'][:], data['z_nfw'][:]
    a = data['r50_disk'][:]
    b = data['b_over_a_disk'][:] * a
    c = data['c_over_a_disk'][:] * a

    Lbox = jnp.asarray([1e10, 1e10, 1e10])
    ci = jnp.asarray(np.where(central_mask)[0])
    si = jnp.asarray(np.where(~central_mask)[0])

    k_cen, k_sat = jran.split(key)

    start = time.time()
    cen_axes = align_to_halo(k_cen, halo_axisA_x[ci], halo_axisA_y[ci],
                            halo_axisA_z[ci], mu[ci], prim_gal_axis="A")
    sat_axes = align_radially(k_sat, halo_x[si], halo_y[si], halo_z[si],
                            x[si], y[si], z[si], mu[si], Lbox, prim_gal_axis="A")
    sat_axes.block_until_ready()
    cen_axes.block_until_ready()
    print("align time: {0:.3f} seconds".format(time.time() - start))

    n = x.shape[0]
    def assemble(c, s):
        return jnp.zeros((n, 3)).at[ci].set(c).at[si].set(s)
    major, inter, minor = (assemble(cen_axes[m], sat_axes[m]) for m in range(3))

    start = time.time()
    e1_old, e2_old = project_shape_to_sky(x, y, z, major, inter, minor, a, b, c)
    e1_old.block_until_ready()
    print("project time: {0:.3f} seconds".format(time.time() - start))

    start = time.time()
    e1, e2 = project_shape_fast(major, inter, west, ncp, a, b, c)
    e1.block_until_ready()
    print("fast project time: {0:.3f} seconds".format(time.time() - start))
    print(np.max(np.abs(e1_old - e1)), np.max(np.abs(e2_old - e2)))

    return e1, e2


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
    tree = cKDTree(pos, boxsize=None)
    pairs = tree.query_pairs(r_max, output_type="ndarray")

    if len(pairs) == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    # Include both (i,j) and (j,i) pairs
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


@jjit
def normalized_vectors(vectors):
    # from halotools vector_utilities
    
    vectors = jnp.atleast_2d(vectors)
    npts = vectors.shape[0]
    elementwise_norm = jnp.sqrt(jnp.sum(vectors ** 2, axis=1))
    return vectors / elementwise_norm.reshape((npts, -1))

# @jjit
# def project_NCP(LOS):
#     # Nick's project_NCP function
#     ncp = jnp.array([0,0,1])
#     ncp = jnp.tile( ncp, len(LOS) ).reshape( len(LOS), 3 )
#     mags = jnp.linalg.norm( LOS, axis=1 )
#     ncp = ncp * mags[:, jnp.newaxis]

#     n = normalized_vectors(LOS)
#     d = jnp.sum(ncp * n, axis=1)
#     projected_ncp = ncp - d[:, jnp.newaxis] * n  #project_onto_plane( ncp, LOS )
    
#     # the project ncp is the new vertical axis, get the new horizontal axis
#     west = jnp.cross(LOS, projected_ncp)
    
#     return normalized_vectors(projected_ncp), normalized_vectors(west)


@jjit
def project_onto_plane(x1, x2):
    n = normalized_vectors(x2)
    d = jnp.sum(x1 * n, axis=1)

    return x1 - d[:, jnp.newaxis] * n


def project_alignments_with_NCP(axes, lines_of_sight):
    """
    Projects a 3D alignment onto a 2D plane perpendicular to the line of sight. For use projecting a 3D snapshot onto a lightcone.
    The main functionality of projecting comes from halotools.utils.vector_utilities project_onto_plane.
    This function uses that result (which gives a 3D vector on the plane), and flattens it into 2D, using the North Celestial Pole (NCP) as the verical axis

    Parameters
    ----------
    axes : ndarray
        Numpy array of shape (npts, 3) storing a collection of 3d points.
        The axes in 3D cartesian coordinates to be projected.

    lines_of_sight : ndarray
        Numpy array of shape (npts, 3) storing a collection of 3d points.
        The 3D positions of the object in cartesian coordinates with the observer as the origin.

    Returns
    -------
    projecyions_2d : ndarray
        Numpy array of shape (npts, 2) storing a collection of 2d projected axes.
        These are the x,y coordinates in the frame of the plane perpendicular to the line of sight
    
    ncp : ndarray
        Numpy array of shape (npts, 3) storing a collection of 3d axes
        These axes are the unit vectors pointing towards the ncp on the plane perpendicular to the line of sight for each object.
        Note that these vectors are still represented in 3D, and the planes are defined in 3D cartesian space.
        Also note that the ncp is the vertical axis and west is the horizontal axis ("up" and right respectively)
    """
    
    # projections = project_onto_plane( axes, lines_of_sight )                        # These projections are still in the same 3D cartesian space as the plane
    n = normalized_vectors(lines_of_sight)
    d = jnp.sum(axes * n, axis=1)
    projections = axes - d[:, jnp.newaxis] * n

    ncp, west = project_NCP(lines_of_sight)                                         # vertical and horizontal axes for the basis of this new 2D plane

    # Get new x and y coordinates in the basis of the plane (for each projection)
    xp = jnp.sum( projections * west, axis=1)
    yp = jnp.sum( projections * ncp, axis=1)
    projections_2d = jnp.vstack( [ xp, yp ] ).T

    return projections_2d, ncp, west

# @jjit
# def separation_angle(shape_pos, diff):
#     # project vectors onto NCP and get angle
#     ncp, west = project_NCP(shape_pos)
#     ncp_coord = jnp.sum(ncp * diff, axis=1)
#     west_coord = jnp.sum(west * diff, axis=1)
#     separation_angle = jnp.arctan2(west_coord, ncp_coord)
#     return separation_angle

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
    
# def separation_angle(pos, j_idx, diff):
#     # project vectors onto NCP and get angle
#     x, y, z = pos[:,0], pos[:,1], pos[:,2]
#     LOS = np.array([ x, y, z] ).T
#     ncp, west = project_NCP(LOS)
#     ncp_coord = np.sum(ncp[j_idx] * diff, axis=1)
#     west_coord = np.sum(west[j_idx] * diff, axis=1)
#     separation_angle = np.arctan2(west_coord, ncp_coord)
#     return separation_angle

@jjit
def get_r_p(pos_i, pos_j, Pi):
    diff = pos_j - pos_i
    xd, yd, zd = diff[:,0], diff[:,1], diff[:,2]
    d_tot = jnp.sqrt(xd**2 + yd**2 + zd**2)
    r_p = jnp.sqrt(d_tot**2 - Pi**2)
    return r_p

def get_r_p_np(pos_i, pos_j, Pi):
    diff = pos_j - pos_i
    xd, yd, zd = diff[:,0], diff[:,1], diff[:,2]
    d_tot = np.sqrt(xd**2 + yd**2 + zd**2)
    r_p = np.sqrt(d_tot**2 - Pi**2)
    return r_p

@jjit
def get_pi(pos_i, pos_j):
    L = (pos_i + pos_j) / 2
    L_norm = jnp.linalg.norm(L, axis=-1)
    r_parallel = jnp.sum( (pos_j - pos_i) * L, axis=1) / L_norm
    return r_parallel

def get_pi_np(pos_i, pos_j):
    L = (pos_i + pos_j) / 2
    L_norm = np.linalg.norm(L, axis=-1)
    r_parallel = np.sum( (pos_j - pos_i) * L, axis=1) / L_norm
    return r_parallel


def alignment_only(data, central_alignment_strength, satellite_alignment_strength):
    # find e1 and e2 for galaxies j, with diff = LOS vector = vector from galaxies i to j.
    # e_plus = e from these e1 and e2

    # everything is the same for alignment, the projection step is the only difference because the 
    # LOS used to project should be the vector between galaxy pairs.
    
    central_mask = data['central'] == 1
    
    halo_axisA_x = data['top_host_infall_fof_halo_eigS3X'][:]
    halo_axisA_y = data['top_host_infall_fof_halo_eigS3Y'][:]
    halo_axisA_z = data['top_host_infall_fof_halo_eigS3Z'][:]
    halo_x = data['x_host'][:]
    halo_y = data['y_host'][:]
    halo_z = data['z_host'][:]
    x, y, z = data['x'][:], data['y'][:], data['z'][:]

    # halo alignment for central and radial for sat
    cen_axes = align_to_halo( halo_axisA_x[central_mask], halo_axisA_y[central_mask], halo_axisA_z[central_mask],
                                                 central_alignment_strength, prim_gal_axis="A" )
    # cen_major, cen_inter, cen_minor

    Lbox = [1e10, 1e10, 1e10]
    sat_axes = align_radially( halo_x[~central_mask], halo_y[~central_mask], halo_z[~central_mask], 
                                                     x[~central_mask], y[~central_mask], z[~central_mask], 
                                                     Lbox, satellite_alignment_strength, prim_gal_axis="A" )

    cen_coords = np.array( [x[central_mask], y[central_mask], z[central_mask]] ).T
    sat_coords = np.array( [x[~central_mask], y[~central_mask], z[~central_mask]] ).T
    

    a = data['r50_disk'][:]
    b = data['b_over_a_disk'][:] * a
    c = data['c_over_a_disk'][:] * a

    major = np.zeros((len(x), 3))
    inter = np.zeros((len(x), 3))
    minor = np.zeros((len(x), 3))
    major[central_mask], inter[central_mask], minor[central_mask] = cen_axes[0], cen_axes[1], cen_axes[2]
    major[~central_mask], inter[~central_mask], minor[~central_mask] = sat_axes[0], sat_axes[1], sat_axes[2]
    
    return major, inter, minor, a, b, c

@jjit
def shapes_proj_2d_diff(x, y, z, major, inter, minor, a, b, c):
    '''
    Project 3D ellipsoids to 2D and find their 2D ellipticity, using the method described in section 3.1,
    https://arxiv.org/pdf/1203.6833 (Joachimi et al 2013)
    The 3D ellipsoids are projected onto the 2D plane perpendicular to the line of sight.
    
    Reduced ellipticity definition from the projected 2D matrix is given in equation 4.1 of Bartlemann 1999
    https://doi.org/10.1016/S0370-1573(00)00082-X
    
    inputs:
    x, y, z: positions of galaxies in cartesian coordinates
    major, inter, minor: unit vectors describing the orientations of the major, intermediate, and minor axes of the 
        ellipsoid. (in cartesian coordinates).
    a, b, c: half-lengths of the major, intermediate, and minor axes of the ellipsoid, respectively.

    returns:
    e1, e2: the two components of the reduced ellipticity, also defined as
    e = (alpha - beta) / (alpha + beta)
    e1 = e cos(2 phi)
    e2 = e sin(2 phi)
        Where alpha and beta are the half-lengths of the projected 2D major and minor axes.
        Half-lengths of the axes are = 1/sqrt(lambda), where lambda are the eigenvalues of the 2D matrix.
        And phi is the angle between the major axis of the projected ellipse and a reference vector 
        (the projected NCP axis).
    '''
    
    LOS = jnp.array([ x, y, z] ).T
    LOS_mag = jnp.sqrt(jnp.sum(LOS * LOS, axis=1))

    Aperp, proj_ncp, proj_west = project_alignments_with_NCP(major, LOS)
    Bperp, _, _ = project_alignments_with_NCP(inter, LOS)
    Cperp, _, _ = project_alignments_with_NCP(minor, LOS)

    Apar = jnp.sum(major * LOS, axis=1) / LOS_mag
    Bpar = jnp.sum(inter * LOS, axis=1) / LOS_mag
    Cpar = jnp.sum(minor * LOS, axis=1) / LOS_mag

    asq = (Apar/a)**2 + (Bpar/b)**2 + (Cpar/c)**2
    k0 = (Apar * Aperp[:,0] / a**2) + (Bpar * Bperp[:,0] / b**2) + (Cpar * Cperp[:,0] / c**2)
    k1 = (Apar * Aperp[:,1] / a**2) + (Bpar * Bperp[:,1] / b**2) + (Cpar * Cperp[:,1] / c**2)

    W00 = (Aperp[:,0]**2 / a**2) + (Bperp[:,0]**2 / b**2) + (Cperp[:,0]**2 / c**2)
    W11 = (Aperp[:,1]**2 / a**2) + (Bperp[:,1]**2 / b**2) + (Cperp[:,1]**2 / c**2)
    W01 = (Aperp[:,0] * Aperp[:,1] / a**2) + (Bperp[:,0] * Bperp[:,1] / b**2) + (Cperp[:,0] * Cperp[:,1] / c**2)
    W = jnp.zeros((len(a), 2, 2))
    W = W.at[:,0,0].set( W00 - k0*k0/asq )
    W = W.at[:,1,0].set( W01 - k0*k1/asq )
    W = W.at[:,0,1].set( W01 - k0*k1/asq )
    W = W.at[:,1,1].set( W11 - k1*k1/asq )

    W = jnp.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
    is_singular = jnp.linalg.matrix_rank(W) < W.shape[-1]
    is_singular = is_singular[:, None, None]
    W = jnp.where(is_singular, jnp.linalg.pinv(W), jnp.linalg.inv(W))
    # W.at[is_singular].set( jnp.linalg.pinv(W[is_singular]) )     # use pseudo inverse if matrices are singular
    # W.at[~is_singular].set( jnp.linalg.inv(W[~is_singular]) )
    
    denom = W[:,0,0] + W[:,1,1] + 2*jnp.sqrt(W[:,0,0] * W[:,1,1] - W[:,0,1]**2)
    e1 = (W[:,0,0] - W[:,1,1]) / denom
    e2 = (2 * W[:,0,1]) / denom

    return e1, e2

@jjit
def get_e_plus(major, inter, minor, a, b, c, j_idx, diff):
    # find e1 and e2 for galaxies j, with diff = LOS vector = vector from galaxies i to j.
    # e_plus = e from these e1 and e2

    # everything is the same for alignment, the projection step is the only difference because the 
    # LOS used to project should be the vector between galaxy pairs.

    x_ij, y_ij, z_ij = diff[:,0], diff[:,1], diff[:,2]
    e1_j, e2_j = shapes_proj_2d_diff(x_ij, y_ij, z_ij, major[j_idx], inter[j_idx], minor[j_idx], a[j_idx], b[j_idx], c[j_idx])

    phi = 0.5 * jnp.arctan2(e2_j, e1_j)
    e_plus = e1_j / jnp.cos(2*phi)
    
    return e_plus



def align_and_get_e_plus(data, central_alignment_strength, satellite_alignment_strength, j_idx, diff):
    # find e1 and e2 for galaxies j, with diff = LOS vector = vector from galaxies i to j.
    # e_plus = e from these e1 and e2

    # everything is the same for alignment, the projection step is the only difference because the 
    # LOS used to project should be the vector between galaxy pairs.

    central_mask = data['central'] == 1
    
    halo_axisA_x = data['top_host_infall_fof_halo_eigS3X'][:]
    halo_axisA_y = data['top_host_infall_fof_halo_eigS3Y'][:]
    halo_axisA_z = data['top_host_infall_fof_halo_eigS3Z'][:]
    halo_x = data['x_host'][:]
    halo_y = data['y_host'][:]
    halo_z = data['z_host'][:]
    x, y, z = data['x'][:], data['y'][:], data['z'][:]

    # halo alignment for central and radial for sat
    cen_axes = align_to_halo( halo_axisA_x[central_mask], halo_axisA_y[central_mask], halo_axisA_z[central_mask],
                                                    central_alignment_strength, prim_gal_axis="A" )
    # cen_major, cen_inter, cen_minor

    Lbox = [1e10, 1e10, 1e10]
    sat_axes = align_radially( halo_x[~central_mask], halo_y[~central_mask], halo_z[~central_mask], 
                                                        x[~central_mask], y[~central_mask], z[~central_mask], 
                                                        Lbox, satellite_alignment_strength, prim_gal_axis="A" )
    

    a = data['r50_disk'][:]
    b = data['b_over_a_disk'][:] * a
    c = data['c_over_a_disk'][:] * a

    major = np.zeros((len(x), 3))
    inter = np.zeros((len(x), 3))
    minor = np.zeros((len(x), 3))
    major[central_mask], inter[central_mask], minor[central_mask] = cen_axes[0], cen_axes[1], cen_axes[2]
    major[~central_mask], inter[~central_mask], minor[~central_mask] = sat_axes[0], sat_axes[1], sat_axes[2]

    x_ij, y_ij, z_ij = diff[:,0], diff[:,1], diff[:,2]
    e1_j, e2_j = shapes_proj_2d(x_ij, y_ij, z_ij, major[j_idx], inter[j_idx], minor[j_idx], a[j_idx], b[j_idx], c[j_idx])

    phi = 0.5 * np.arctan2(e2_j, e1_j)
    e_plus = e1_j / np.cos(2*phi)
    
    return e_plus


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
    i_RR: jnp.ndarray,
    j_RR: jnp.ndarray,
):
    # find PI and r_p distances
    Pi = get_pi(pos[i_idx], pos[j_idx])
    r_p = get_r_p(pos[i_idx], pos[j_idx], Pi)
    Pi_rand = get_pi(pos_rand[i_rand], pos[j_shape])
    r_p_rand = get_r_p(pos_rand[i_rand], pos[j_shape], Pi_rand)
    pi_RR = get_pi(pos_rand[i_RR], pos_rand[j_RR])
    r_p_RR = get_r_p(pos_rand[i_RR], pos_rand[j_RR], pi_RR)

    # Bin assignment
    rp_bins_arr = jnp.array(rp_bins)
    n_rp_bins = len(rp_bins) - 1

    pi_bins_arr = jnp.array(pi_bins)
    n_pi_bins = len(pi_bins) - 1
    
    rp_bin_idx = jnp.searchsorted(rp_bins_arr, r_p, side="right") - 1
    rp_bin_idx = jnp.clip(rp_bin_idx, 0, n_rp_bins - 1)
    rp_bin_rand = jnp.searchsorted(rp_bins_arr, r_p_rand, side="right") - 1
    rp_bin_rand = jnp.clip(rp_bin_rand, 0, n_rp_bins - 1)
    rp_bin_RR = jnp.searchsorted(rp_bins_arr, r_p_RR, side="right") - 1
    rp_bin_RR = jnp.clip(rp_bin_RR, 0, n_rp_bins - 1)

    pi_bin_idx = jnp.searchsorted(pi_bins_arr, Pi, side="right") - 1
    pi_bin_idx = jnp.clip(pi_bin_idx, 0, n_pi_bins - 1)
    pi_bin_rand = jnp.searchsorted(pi_bins_arr, Pi_rand, side="right") - 1
    pi_bin_rand = jnp.clip(pi_bin_rand, 0, n_pi_bins - 1)
    pi_bin_RR = jnp.searchsorted(pi_bins_arr, pi_RR, side="right") - 1
    pi_bin_RR = jnp.clip(pi_bin_RR, 0, n_pi_bins - 1)

    valid_mask = (r_p >= rp_bins_arr[0]) & (r_p < rp_bins_arr[-1]) & (Pi >= pi_bins_arr[0]) & (Pi < pi_bins_arr[-1])
    valid_mask_rand = (r_p_rand >= rp_bins_arr[0]) & (r_p_rand < rp_bins_arr[-1]) & (Pi_rand >= pi_bins_arr[0]) & (Pi_rand < pi_bins_arr[-1])
    valid_mask_RR = (r_p_RR >= rp_bins_arr[0]) & (r_p_RR < rp_bins_arr[-1]) & (pi_RR >= pi_bins_arr[0]) & (pi_RR < pi_bins_arr[-1])
    valid_count = valid_mask.astype(jnp.float32)
    valid_count_rand = valid_mask_rand.astype(jnp.float32)
    valid_count_RR = valid_mask_RR.astype(jnp.float32)

    pair_counts = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(valid_count)
    pair_counts_rand = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_rand, pi_bin_rand].add(valid_count_rand)
    pair_counts_RR = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_RR, pi_bin_RR].add(valid_count_RR)

    return rp_bin_idx, rp_bin_rand, rp_bin_RR, pi_bin_idx, pi_bin_rand, pi_bin_RR, valid_mask, valid_mask_rand, pair_counts, pair_counts_rand, pair_counts_RR
    
    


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
    i_RR: jnp.ndarray,
    j_RR: jnp.ndarray,
    rp_bin_idx, rp_bin_rand, rp_bin_RR, pi_bin_idx, pi_bin_rand, pi_bin_RR, valid_mask, valid_mask_rand, pair_counts, pair_counts_rand, pair_counts_RR
) -> jnp.ndarray:
    # pos is [N, 3] array with each row the xyz positions of galaxies
    # rand_pos is [N, 3] of the same thing for random catalog
    # i_idx and j_idx are data-data position pairs
    # i_rand and j_shape are pairs of random positions (i) with data positions (j). 
        # (called j_shape because the j positions are from data with shapes, and shapes are used later)

    # get vectors between two galaxies in cartesian coordinates
    diff = pos[j_idx] - pos[i_idx]
    diff_rand = pos[j_shape] - pos_rand[i_rand]

    sep_angle = separation_angle(pos[i_idx], pos[j_idx])
    e_plus = - e1[j_idx] * jnp.cos(2 * sep_angle) - e2[j_idx] * jnp.sin(2 * sep_angle)
    # e_plus = get_e_plus(major, inter, minor, a, c, c, j_idx, diff)

    sep_angle_rand = separation_angle(pos_rand[i_rand], pos[j_shape])
    e_plus_rand = - e1[j_shape] * jnp.cos(2 * sep_angle_rand) - e2[j_shape] * jnp.sin(2 * sep_angle_rand)
    # e_plus_rand = get_e_plus(major, inter, minor, a, b, c, j_shape, diff_rand)

    # 3d correlation fn using estimator
    # SpD_minus_SpR = e_plus - e_plus_rand
    # do all three separately, subtract and divide by RR last

    # find PI and r_p distances

    rp_bins_arr = jnp.array(rp_bins)
    n_rp_bins = len(rp_bins) - 1
    
    pi_bins_arr = jnp.array(pi_bins)
    n_pi_bins = len(pi_bins) - 1
    '''
    Pi = get_pi(pos[i_idx], pos[j_idx])
    r_p = get_r_p(pos[i_idx], pos[j_idx], Pi)
    Pi_rand = get_pi(pos_rand[i_rand], pos[j_shape])
    r_p_rand = get_r_p(pos_rand[i_rand], pos[j_shape], Pi_rand)
    pi_RR = get_pi(pos_rand[i_RR], pos_rand[j_RR])
    r_p_RR = get_r_p(pos_rand[i_RR], pos_rand[j_RR], pi_RR)

    # Bin assignment
    rp_bins_arr = jnp.array(rp_bins)
    n_rp_bins = len(rp_bins) - 1

    pi_bins_arr = jnp.array(pi_bins)
    n_pi_bins = len(pi_bins) - 1
    
    rp_bin_idx = jnp.searchsorted(rp_bins_arr, r_p, side="right") - 1
    rp_bin_idx = jnp.clip(rp_bin_idx, 0, n_rp_bins - 1)
    rp_bin_rand = jnp.searchsorted(rp_bins_arr, r_p_rand, side="right") - 1
    rp_bin_rand = jnp.clip(rp_bin_rand, 0, n_rp_bins - 1)
    rp_bin_RR = jnp.searchsorted(rp_bins_arr, r_p_RR, side="right") - 1
    rp_bin_RR = jnp.clip(rp_bin_RR, 0, n_rp_bins - 1)

    pi_bin_idx = jnp.searchsorted(pi_bins_arr, Pi, side="right") - 1
    pi_bin_idx = jnp.clip(pi_bin_idx, 0, n_pi_bins - 1)
    pi_bin_rand = jnp.searchsorted(pi_bins_arr, Pi_rand, side="right") - 1
    pi_bin_rand = jnp.clip(pi_bin_rand, 0, n_pi_bins - 1)
    pi_bin_RR = jnp.searchsorted(pi_bins_arr, pi_RR, side="right") - 1
    pi_bin_RR = jnp.clip(pi_bin_RR, 0, n_pi_bins - 1)

    # correlation function
    
    # Mask out pairs outside bin range
    valid_mask = (r_p >= rp_bins_arr[0]) & (r_p < rp_bins_arr[-1]) & (Pi >= pi_bins_arr[0]) & (Pi < pi_bins_arr[-1])
    valid_mask_rand = (r_p_rand >= rp_bins_arr[0]) & (r_p_rand < rp_bins_arr[-1]) & (Pi_rand >= pi_bins_arr[0]) & (Pi_rand < pi_bins_arr[-1])
    valid_mask_RR = (r_p_RR >= rp_bins_arr[0]) & (r_p_RR < rp_bins_arr[-1]) & (pi_RR >= pi_bins_arr[0]) & (pi_RR < pi_bins_arr[-1])
    '''
    SpD = jnp.where(valid_mask, e_plus, 0.0)
    SpR = jnp.where(valid_mask_rand, e_plus_rand, 0.0)
    '''
    valid_count = valid_mask.astype(jnp.float32)
    valid_count_rand = valid_mask_rand.astype(jnp.float32)
    valid_count_RR = valid_mask_RR.astype(jnp.float32)
    '''

    # Sum alignments and counts per bin
    # for each element of the array xi_numerator or valid_count, add it to the running total in its bin in the array

    SpD_sum = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(SpD)
    SpR_sum = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_rand, pi_bin_rand].add(SpR)
    '''
    pair_counts = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(valid_count)
    pair_counts_rand = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_rand, pi_bin_rand].add(valid_count_rand)
    pair_counts_RR = jnp.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_RR, pi_bin_RR].add(valid_count_RR)
    '''

    # xi_g+(rp, pi) = (S+D - S+R) / RR
    xi_gplus = (SpD_sum / (pair_counts + 1e-30)) - (SpR_sum / (pair_counts_rand + 1e-30))
    # xi_gplus = (SpD_sum / (pair_counts_RR + 1e-12)) - (SpR_sum / (pair_counts_RR + 1e-12))

    # integrate to get w_g+
    delta_pi = pi_bins_arr[1] - pi_bins_arr[0] 
    # trapezoidal rule
    # w_g_plus = jnp.trapezoid(xi_gplus, dx=delta_pi, axis=1)

    w_g_plus = jnp.sum(xi_gplus, axis=1) * delta_pi

    # THIS GIVES EXACT SAME RESULT AS FUNCTION BELOW, weighted avg integral approx.
    # w_g_plus_v2 = (jnp.sum(SpD_sum, axis=1)/jnp.sum(pair_counts, axis=1) - jnp.sum(SpR_sum, axis=1)/jnp.sum(pair_counts_rand, axis=1)) * 200
    w_g_plus_v2 = (jnp.sum(SpD_sum, axis=1)/jnp.sum(pair_counts_RR, axis=1) - jnp.sum(SpR_sum, axis=1)/jnp.sum(pair_counts_RR, axis=1)) * 200

    return w_g_plus, w_g_plus_v2


def compute_wgplus_np(pos, pos_rand, i_idx, j_idx, i_rand, j_shape, rp_bins, pi_bins, e1, e2):
    # pos is [N, 3] array with each row the xyz positions of galaxies
    # rand_pos is [N, 3] of the same thing for random catalog
    # i_idx and j_idx are data-data position pairs
    # i_rand and j_shape are pairs of random positions (i) with data positions (j). 
        # (called j_shape because the j positions are from data with shapes, and shapes are used later)

    # get vectors between two galaxies in cartesian coordinates
    diff = pos[j_idx] - pos[i_idx]
    diff_rand = pos[j_shape] - pos_rand[i_rand]

    sep_angle = separation_angle_np(pos[i_idx], pos[j_idx])
    e_plus = - e1[j_idx] * np.cos(2 * sep_angle) - e2[j_idx] * np.sin(2 * sep_angle)

    sep_angle_rand = separation_angle_np(pos_rand[i_rand], pos[j_shape])
    e_plus_rand = - e1[j_shape] * np.cos(2 * sep_angle_rand) - e2[j_shape] * np.sin(2 * sep_angle_rand)

    # 3d correlation fn using estimator
    # SpD_minus_SpR = e_plus - e_plus_rand
    # do all three separately, subtract and divide by RR last

    # find PI and r_p distances
    Pi = get_pi_np(pos[i_idx], pos[j_idx])
    r_p = get_r_p_np(pos[i_idx], pos[j_idx], Pi)
    Pi_rand = get_pi_np(pos_rand[i_rand], pos[j_shape])
    r_p_rand = get_r_p_np(pos_rand[i_rand], pos[j_shape], Pi_rand)

    # Bin assignment
    rp_bins_arr = np.array(rp_bins)
    n_rp_bins = len(rp_bins) - 1

    pi_bins_arr = np.array(pi_bins)
    n_pi_bins = len(pi_bins) - 1
    
    rp_bin_idx = np.searchsorted(rp_bins_arr, r_p, side="right") - 1
    rp_bin_idx = np.clip(rp_bin_idx, 0, n_rp_bins - 1)
    rp_bin_rand = np.searchsorted(rp_bins_arr, r_p_rand, side="right") - 1
    rp_bin_rand = np.clip(rp_bin_rand, 0, n_rp_bins - 1)

    pi_bin_idx = np.searchsorted(pi_bins_arr, Pi, side="right") - 1
    pi_bin_idx = np.clip(pi_bin_idx, 0, n_pi_bins - 1)
    pi_bin_rand = np.searchsorted(pi_bins_arr, Pi_rand, side="right") - 1
    pi_bin_rand = np.clip(pi_bin_rand, 0, n_pi_bins - 1)

    # correlation function
    
    # Mask out pairs outside bin range
    valid_mask = (r_p >= rp_bins_arr[0]) & (r_p < rp_bins_arr[-1]) & (Pi >= pi_bins_arr[0]) & (Pi < pi_bins_arr[-1])
    valid_mask_rand = (r_p_rand >= rp_bins_arr[0]) & (r_p_rand < rp_bins_arr[-1]) & (Pi_rand >= pi_bins_arr[0]) & (Pi_rand < pi_bins_arr[-1])
    SpD = np.where(valid_mask, e_plus, 0.0)
    SpR = np.where(valid_mask_rand, e_plus_rand, 0.0)
    valid_count = valid_mask.astype(np.float32)
    valid_count_rand = valid_mask_rand.astype(np.float32)

    # Sum alignments and counts per bin
    # for each element of the array xi_numerator or valid_count, add it to the running total in its bin in the array

    SpD_sum = np.zeros((n_rp_bins, n_pi_bins))
    SpR_sum = np.zeros((n_rp_bins, n_pi_bins))
    pair_counts = np.zeros((n_rp_bins, n_pi_bins))
    pair_counts_rand = np.zeros((n_rp_bins, n_pi_bins))
    
    _ = np.add.at(SpD_sum, (rp_bin_idx, pi_bin_idx), SpD)
    _ = np.add.at(SpR_sum, (rp_bin_rand, pi_bin_rand), SpR)
    _ = np.add.at(pair_counts, (rp_bin_idx, pi_bin_idx), valid_count)
    _ = np.add.at(pair_counts_rand, (rp_bin_rand, pi_bin_rand), valid_count_rand)

    # xi_g+(rp, pi) = (S+D - S+R) / RR
    xi_gplus = (SpD_sum / (pair_counts + 1e-30)) - (SpR_sum / (pair_counts_rand + 1e-30))
    # xi_gplus = (SpD_sum / (pair_counts_RR + 1e-12)) - (SpR_sum / (pair_counts_RR + 1e-12))

    # integrate to get w_g+
    delta_pi = pi_bins_arr[1] - pi_bins_arr[0] 
    # trapezoidal rule
    # w_g_plus = jnp.trapezoid(xi_gplus, dx=delta_pi, axis=1)

    w_g_plus = np.sum(xi_gplus, axis=1) * delta_pi

    # THIS GIVES EXACT SAME RESULT AS FUNCTION BELOW, weighted avg integral approx.
    # w_g_plus_v2 = (jnp.sum(SpD_sum, axis=1)/jnp.sum(pair_counts, axis=1) - jnp.sum(SpR_sum, axis=1)/jnp.sum(pair_counts_rand, axis=1)) * 200
    # w_g_plus_v2 = (jnp.sum(SpD_sum, axis=1)/jnp.sum(pair_counts_RR, axis=1) - jnp.sum(SpR_sum, axis=1)/jnp.sum(pair_counts_RR, axis=1)) * 200

    return w_g_plus
    
'''
def compute_wgplus_single_window(e1, e2, pos, pos_rand, i_idx, j_idx, i_rand, j_shape,
                                   rp_bins, pi_min=-100.0, pi_max=100.0):

    # pos is [N, 3] array with each row the xyz positions of a galaxy
    # i_idx and j_idx are data-data position pairs
    # i_rand and j_shape are pairs of random positions (i) with data positions (j). 
        # (called j_shape because the j positions are from data with shapes, and shapes are used later)

    # get vectors between two galaxies in cartesian coordinates
    diff = pos[j_idx] - pos[i_idx]
    diff_rand = pos[j_shape] - pos_rand[i_rand]

    sep_angle = separation_angle(pos[j_idx], diff)
    e_plus = - e1[j_idx] * np.cos(2 * sep_angle) - e2[j_idx] * np.sin(2 * sep_angle)

    sep_angle_rand = separation_angle(pos[j_shape], diff_rand)
    e_plus_rand = - e1[j_shape] * np.cos(2 * sep_angle_rand) - e2[j_shape] * np.sin(2 * sep_angle_rand)

    # 3d correlation fn using estimator
    # do a weighted average over Pi instead of binning in Pi

    # find PI and r_p distances
    Pi = get_pi(pos[i_idx], pos[j_idx])
    r_p = get_r_p(pos[i_idx], pos[j_idx], Pi)
    Pi_rand = get_pi(pos_rand[i_rand], pos[j_shape])
    r_p_rand = get_r_p(pos_rand[i_rand], pos[j_shape], Pi_rand)

    # Bin assignment
    rp_bins_arr = np.array(rp_bins)
    n_rp_bins = len(rp_bins) - 1
    
    rp_bin_idx = np.searchsorted(rp_bins_arr, r_p, side="right") - 1
    rp_bin_idx = np.clip(rp_bin_idx, 0, n_rp_bins - 1)
    rp_bin_rand = np.searchsorted(rp_bins_arr, r_p_rand, side="right") - 1
    rp_bin_rand = np.clip(rp_bin_rand, 0, n_rp_bins - 1)

    # correlation function
    
    # Mask out pairs outside bin range
    valid_mask = (r_p >= rp_bins_arr[0]) & (r_p < rp_bins_arr[-1]) & (Pi >= pi_min) & (Pi < pi_max)
    valid_mask_rand = (r_p_rand >= rp_bins_arr[0]) & (r_p_rand < rp_bins_arr[-1]) & (Pi_rand >= pi_min) & (Pi_rand < pi_max)
    SpD = np.where(valid_mask, e_plus, 0.0)
    SpR = np.where(valid_mask_rand, e_plus_rand, 0.0)
    valid_count = valid_mask.astype(np.float64)
    valid_count_rand = valid_mask_rand.astype(np.float64)

    # Sum alignments and counts per bin
    # for each element of the array xi_numerator or valid_count, add it to the running total in its bin in the array
    SpD_sum = np.zeros(n_rp_bins)
    SpR_sum = np.zeros(n_rp_bins)
    pair_counts = np.zeros(n_rp_bins)
    pair_counts_rand = np.zeros(n_rp_bins)
    
    _ = np.add.at(SpD_sum, rp_bin_idx, SpD)
    _ = np.add.at(SpR_sum, rp_bin_rand, SpR)
    _ = np.add.at(pair_counts, rp_bin_idx, valid_count)
    _ = np.add.at(pair_counts_rand, rp_bin_rand, valid_count_rand)
    
    # SpD_sum = np.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(SpD)
    # SpR_sum = np.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_rand, pi_bin_rand].add(SpR)
    # pair_counts = np.zeros((n_rp_bins, n_pi_bins)).at[rp_bin_idx, pi_bin_idx].add(valid_count)

    # pair-count-weighted mean e+ per rp bin, over the ENTIRE Pi window at once
    xi_gplus_mean = (SpD_sum / (pair_counts + 1e-30)) - (SpR_sum / (pair_counts_rand + 1e-30))

    # single-rectangle integration: mean * full Pi width, matching xi * 2 * 100
    pi_width = pi_max - pi_min
    w_g_plus = xi_gplus_mean * pi_width

    return w_g_plus
'''

def pair_bins_np(pos_i, pos_j, rp_edges, pi_edges):
    Pi = get_pi_np(pos_i, pos_j)
    d2 = np.sum((pos_j - pos_i) ** 2, axis=1)
    rp = np.sqrt(np.maximum(d2 - Pi ** 2, 0.0))          # guard against tiny negative values from rounding
    rb = np.searchsorted(rp_edges, rp, side="right") - 1
    pb = np.searchsorted(pi_edges, Pi, side="right") - 1
    valid = (rb >= 0) & (rb < len(rp_edges) - 1) & (pb >= 0) & (pb < len(pi_edges) - 1)
    return rb, pb, valid

def compute_RR(pos_rand, rp_edges, pi_edges, r_max, n_sub=None, block=50_000, seed=0):
    """Ordered random-random pair counts per (r_p, Pi) cell, plus the number of randoms used."""
    rng = np.random.default_rng(seed)
    if n_sub is not None and n_sub < len(pos_rand):
        pos_rr = pos_rand[rng.choice(len(pos_rand), n_sub, replace=False)]
    else:
        pos_rr = pos_rand

    n_rp, n_pi = len(rp_edges) - 1, len(pi_edges) - 1
    tree = cKDTree(pos_rr)
    RR = np.zeros(n_rp * n_pi)
    for i, j in iter_blocks(tree, pos_rr, r_max, block, exclude_self=True):
        rb, pb, valid = pair_bins_np(pos_rr[i], pos_rr[j], rp_edges, pi_edges)
        RR += np.bincount(rb[valid] * n_pi + pb[valid], minlength=n_rp * n_pi)
    return RR.reshape(n_rp, n_pi), len(pos_rr)

def build_W_window(pos, pos_rand, i_dd, j_dd, i_dr, j_dr, rp_edges, pi_edges):
    n_gal, n_rp = len(pos), len(rp_edges) - 1
    pi_width = pi_edges[-1] - pi_edges[0]
    W1 = np.zeros(n_gal * n_rp); W2 = np.zeros(n_gal * n_rp)
    for src, i_idx, j_idx, sign in [(pos, i_dd, j_dd, 1.0), (pos_rand, i_dr, j_dr, -1.0)]:
        rb, pb, valid = pair_bins_np(src[i_idx], pos[j_idx], rp_edges, pi_edges)
        i_idx, j_idx, rb = i_idx[valid], j_idx[valid], rb[valid]
        counts = np.bincount(rb, minlength=n_rp)               # per r_p bin, whole window
        phi = separation_angle_np(pos[j_idx], src[i_idx])      # angle at the shape galaxy (see 3)
        w = np.where(np.isfinite(phi), sign * pi_width / counts[rb], 0.0)
        flat = j_idx * n_rp + rb
        W1 += np.bincount(flat, -w * np.cos(2 * phi), n_gal * n_rp)
        W2 += np.bincount(flat, -w * np.sin(2 * phi), n_gal * n_rp)
    return (jnp.asarray(W1.reshape(n_gal, n_rp), jnp.float32),
            jnp.asarray(W2.reshape(n_gal, n_rp), jnp.float32))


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

# def build_W_numpy(pos, pos_rand, i_dd, j_dd, i_dr, j_dr, rp_edges, pi_edges, r_max, n_sub=None):
#     n_gal, n_rp, n_pi = len(pos), len(rp_edges) - 1, len(pi_edges) - 1
#     dpi = pi_edges[1] - pi_edges[0]
#     N_g, N_r = len(pos), len(pos_rand)

#     # RR once, normalized by the number of randoms actually used
#     RR, N_rr = compute_RR(pos_rand, rp_edges, pi_edges, r_max, n_sub=n_sub)
#     rr_norm = RR / (N_rr * (N_rr - 1))
#     inv_rr = np.where(rr_norm > 0, 1.0 / np.where(rr_norm > 0, rr_norm, 1.0), 0.0)

#     W1 = np.zeros(n_gal * n_rp); W2 = np.zeros(n_gal * n_rp)          # old estimator
#     W1_rr = np.zeros(n_gal * n_rp); W2_rr = np.zeros(n_gal * n_rp)    # RR estimator

#     for pos_i_all, i_idx, j_idx, kind in [(pos, i_dd, j_dd, "dd"), (pos_rand, i_dr, j_dr, "dr")]:
#         rb, pb, valid = pair_bins_np(pos_i_all[i_idx], pos[j_idx], rp_edges, pi_edges)
#         i_idx, j_idx, rb, pb = i_idx[valid], j_idx[valid], rb[valid], pb[valid]
#         phi = separation_angle_np(pos_i_all[i_idx], pos[j_idx])
#         ok = np.isfinite(phi)
#         flat = j_idx * n_rp + rb
#         c2, s2 = np.cos(2 * phi), np.sin(2 * phi)

#         # old estimator: per-cell normalization by this term's own pair counts
#         counts = np.bincount(rb * n_pi + pb, minlength=n_rp * n_pi).reshape(n_rp, n_pi)
#         sign = 1.0 if kind == "dd" else -1.0
#         w_old = np.where(ok, sign * dpi / counts[rb, pb], 0.0)
#         W1 += np.bincount(flat, -w_old * c2, n_gal * n_rp)
#         W2 += np.bincount(flat, -w_old * s2, n_gal * n_rp)

#         # RR estimator: each term normalized by its total pair count, divided by normalized RR
#         norm = 1.0 / (N_g * (N_g - 1)) if kind == "dd" else -1.0 / (N_r * N_g)
#         w_rr = np.where(ok, dpi * norm * inv_rr[rb, pb], 0.0)
#         W1_rr += np.bincount(flat, -w_rr * c2, n_gal * n_rp)
#         W2_rr += np.bincount(flat, -w_rr * s2, n_gal * n_rp)

#     out = lambda a: jnp.asarray(a.reshape(n_gal, n_rp), dtype=jnp.float32)
#     return out(W1), out(W2), out(W1_rr), out(W2_rr)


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

def measure_wgp(data_pos, data_shape, rand_pos, num_threads=0):
    
    pi_max = 100.0
    config = dict(
        min_sep = 0.1, # 0.1/np.sqrt(bin_sep),
        max_sep = 84.13, # 200*np.sqrt(bin_sep),
        nbins = 20, 
        bin_slop = 0.0, 
        metric = 'Rperp',
        min_rpar = -pi_max,
        max_rpar = pi_max
    )
    # config = dict(
    #     min_sep = 0.26,
    #     max_sep = 158.5,
    #     nbins = 12, 
    #     bin_slop = 0.0, 
    #     metric = 'Rperp',
    #     min_rpar = -100.0,
    #     max_rpar = 100.0
    # )

    ng = treecorr.NGCorrelation(**config)
    ng.process(data_pos, data_shape, num_threads=num_threads)
    rg = treecorr.NGCorrelation(**config)
    rg.process(rand_pos, data_shape, num_threads=num_threads)

    xi, xi_im, varxi = ng.calculateXi(rg=rg)
    xi = - xi * 2*pi_max 
    # REMEMBER NEGATIVE SIGN
    sig = np.sqrt(varxi) * 2 * pi_max
    rp = ng.rnom
    
    return xi, sig, rp

def treecorr_model(theta, data, cosmo, num_threads):
    '''
    theta is the vector/list of parameters to fit
    data is a dict with data (cut of HLWAS corresponding to a survey)
    
    1. Find mu using nested sigmoid (color and luminosity)
    2. align using the mu values from step 1, project, and measure wg+
    3. return wg+ for each dataset
    '''

    x0c, kc, low_c, high_c, x0L, kL, low_L = theta
    # no high_L needed because y_high_L will be the output of the color sigmoid

    r_mag, z_mag = data['lsst_r'][:], data['lsst_z'][:]
    redshift = data['redshift'][:]
    x, y, z = data['x_nfw'][:], data['y_nfw'][:], data['z_nfw'][:]
    ra = data['ra'][:]
    dec = data['dec'][:]

    color_r_z = r_mag - z_mag
    log_lum = luminosity_from_mag(redshift, r_mag, x, y, z)
    sigmoid_params_colorrz = {"x0": x0c, "k": kc, "y_low": low_c, "y_high": high_c}
    sigmoid_params_L = {"x0": x0L, "k": kL, "y_low": low_L, "y_high": 1}
    mu_color_logL = compound_sigmoid([color_r_z, log_lum], [sigmoid_params_colorrz, sigmoid_params_L])

    central_mask = data['central'] == 1
    e1, e2 = align_and_project(data, mu_color_logL[central_mask], mu_color_logL[~central_mask])

    random_ra, random_dec, random_r = occupation_and_randoms(ra, dec, redshift, cosmo)
    
    data_pos = treecorr.Catalog(ra = ra*np.pi/180, dec = dec*np.pi/180, r=r, ra_units='rad', dec_units='rad')
    rand_pos = treecorr.Catalog(ra=random_ra*np.pi/180, dec=random_dec*np.pi/180, r=random_r, ra_units='rad', dec_units='rad')
    data_shape = treecorr.Catalog(ra = ra*np.pi/180, dec = dec*np.pi/180, r=r, ra_units='rad', dec_units='rad', g1 = e1, g2 = e2)

    wgp, dwgp, rp = measure_wgp(data_pos, data_shape, rand_pos, num_threads)

    return wgp, dwgp, rp


if __name__ == "__main__":
    dataset_names = ['eBOSS_lrg_SMALL', 'eBOSS_elg_SMALL', 'DESy3_redmagic_lowz_SMALL']#, 'DESy3_redmagic_highz_SMALL', ]
                #  'DESI_ELG_lowz_SMALL', 'DESI_LRG_lowz_faint', 'DESI_LRG_highz_bright', 'DESI_LRG_highz_faint_SMALL', 
                #  'DESI_BGS_bright_blue', 'DESI_BGS_faint_red']

    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    j=0
    
    for dataset_name in dataset_names:

        niter = 10
        diffsky_data_dir = "/scratch/i.reed/diffsky_sdss_catalogs/sdss_new_catalogs/"
        survey_results_dir = '/home/i.reed/wgplus_frompapers/'

        cosmo = Cosmology.read(diffsky_data_dir + "cosmo.ecsv", format="ascii.ecsv")

        print(dataset_name)
        data = load_data(dataset_name)
        initial = np.array([1.1, 4.5, 0.0, 1.0, -0.85, 10.0, 0.3])

        central_mask = data['central'] == 1
        x0c, kc, low_c, high_c, x0L, kL, low_L = initial
        
        r_mag, z_mag, g_mag = data['lsst_r'][:], data['lsst_z'][:], data['lsst_g']
        redshift = data['redshift'][:]
        halo_axisA_x = data['top_host_infall_fof_halo_eigS3X'][:]
        halo_axisA_y = data['top_host_infall_fof_halo_eigS3Y'][:]
        halo_axisA_z = data['top_host_infall_fof_halo_eigS3Z'][:]
        halo_x = data['x_host'][:]
        halo_y = data['y_host'][:]
        halo_z = data['z_host'][:]
        x, y, z = data['x_nfw'][:], data['y_nfw'][:], data['z_nfw'][:]
        ra = data['ra'][:]
        dec = data['dec'][:]

         # fixing bug in sat positions in hlwas
        # OFFSET between x, y, z and host halo xyz needs to be multiplied by 1+z in older mocks
        # x = np.where(central_mask, x, x + (x - halo_x)*(1+redshift)/0.67) 
        # y = np.where(central_mask, y, y + (y - halo_y)*(1+redshift)/0.67)
        # z = np.where(central_mask, z, z + (z - halo_z)*(1+redshift)/0.67)
        # ra = (np.arctan2(y,x) * 180/np.pi) + 180
        # r2 = np.sqrt(x**2 + y**2 + z**2)
        # dec = np.arcsin(z/r2) * 180/np.pi

        r = cosmo.comoving_distance(redshift).to("Mpc").value

        color_r_z = r_mag - z_mag
        # colorgr = g_mag - r_mag
        log_lum = luminosity_from_mag(redshift, r_mag, x, y, z)
        
        sigmoid_params_colorrz = {"x0": x0c, "k": kc, "y_low": low_c, "y_high": high_c}
        sigmoid_params_L = {"x0": x0L, "k": kL, "y_low": low_L, "y_high": 1}
        mu_color_logL = compound_sigmoid([color_r_z, log_lum], [sigmoid_params_colorrz, sigmoid_params_L])
        central_alignment_strength, satellite_alignment_strength = mu_color_logL[central_mask], mu_color_logL[~central_mask]
        central_alignment_strength = jnp.asarray(central_alignment_strength)
        satellite_alignment_strength = jnp.asarray(satellite_alignment_strength)

        random_ra, random_dec, random_r = occupation_and_randoms(ra, dec, redshift, cosmo)

        pos = np.zeros((len(r),3))
        pos[:,0], pos[:,1], pos[:,2] = x, y, z

        pos_rand = np.zeros((len(random_r),3))
        pos_rand[:,0] = random_r*np.cos(random_dec*np.pi/180)*np.cos(random_ra*np.pi/180)
        pos_rand[:,1] = random_r*np.cos(random_dec*np.pi/180)*np.sin(random_ra*np.pi/180)
        pos_rand[:,2] = random_r*np.sin(random_dec*np.pi/180)

        start = time.time()
        # if bins are defined as below, max rp is around 84 mpc and pi max is 100 mpc so r_max ~ 131 mpc
        i_idx, j_idx = build_neighbor_pairs( pos, 131.0 )
        i_rand, j_shape = build_cross_pairs( pos_rand, pos, 131.0 )
        i_RR, j_RR = build_neighbor_pairs( pos_rand, 131.0 )
        end = time.time()
        total_time = end - start
        print("pair counting time: {0:.3f} seconds".format(total_time))

        rp_bins = tuple(np.logspace(-1, 2, 21))
        pi_bins = tuple(np.linspace(-100, 100, 21))

        start = time.time()
        # rp_bin_idx, rp_bin_rand, rp_bin_RR, pi_bin_idx, pi_bin_rand, pi_bin_RR, valid_mask, valid_mask_rand, pair_counts, pair_counts_rand, pair_counts_RR = binning(pos, pos_rand, i_idx, 
        #                                             j_idx, i_rand, j_shape, rp_bins, pi_bins, i_RR, j_RR)
        
        W1, W2 = build_W_numpy(pos, pos_rand, i_idx, j_idx, i_rand, j_shape, rp_bins, pi_bins)
        W1_v2, W2_v2 = build_W_window(pos, pos_rand, i_idx, j_idx, i_rand, j_shape, rp_bins, pi_bins)
        
        # W1, W2 = build_W_chunked(pos, pos_rand, rp_bins, pi_bins, 150.0)
        # np.testing.assert_allclose(W1, W1_v2, rtol=1e-5, atol=1e-8)
        # np.testing.assert_allclose(W2, W2_v2, rtol=1e-5, atol=1e-8)
        end = time.time()
        total_time = end - start
        print("build W time: {0:.3f} seconds".format(total_time))

        wgplus_list = jnp.zeros((niter, 20)) # [0]*niter
        wgplus_list_v2 = jnp.zeros((niter, 20)) # [0]*niter

        wgp_treecorr_list, dwgp_treecorr_list, rp_treecorr_list = [0]*niter, [0]*niter, [0]*niter

        key = jax.random.PRNGKey(123)
        for idx in range(niter):
            ## SNEH

            # cen_major, cen_inter, cen_minor = align_to_halo( halo_axisA_x[central_mask], halo_axisA_y[central_mask], halo_axisA_z[central_mask],
            #                                         central_alignment_strength, prim_gal_axis="A" )

            # Lbox = [1e10, 1e10, 1e10]
            # sat_major, sat_inter, sat_minor = align_radially( halo_x[~central_mask], halo_y[~central_mask], halo_z[~central_mask], 
            #                                                 x[~central_mask], y[~central_mask], z[~central_mask], 
            #                                                 Lbox, satellite_alignment_strength, prim_gal_axis="A" )

            # # pos_radecr = np.zeros((len(central_mask), 3))
            # # pos_radecr[:,0], pos_radecr[:,1], pos_radecr[:,2] = ra, dec, r
            # orientations = np.zeros((len(central_mask), 3))
            # orientations[central_mask], orientations[~central_mask] = cen_major, sat_major
            # orienations = jnp.asarray(orientations)
            # pos_radecr = jnp.asarray(pos_radecr)

            # start = time.time()
            # wgplus = compute_wgplus_with_randoms(pos, pos_rand, orientations, i_idx, j_idx, i_rand, j_shape, rp_bins, pi_bins)
            # wgplus.block_until_ready()
            # end = time.time()
            # total_time = end - start
            # print("correlation function time: {0:.3f} seconds".format(total_time))
            # wgplus_list_v2 = wgplus_list_v2.at[idx].set(wgplus)


            ## NEW

            # major, inter, minor, a, b, c = alignment_only(data, mu_color_logL[central_mask], mu_color_logL[~central_mask])
            # major, inter, minor = jnp.asarray(major), jnp.asarray(inter), jnp.asarray(minor)
            # a, b, c = jnp.asarray(a), jnp.asarray(b), jnp.asarray(c)

            # diff = pos[j_idx] - pos[i_idx]
            # diff_rand = pos[j_shape] - pos_rand[i_rand]

            # e_plus = get_e_plus(major, inter, minor, a, b, c, j_idx, diff)
            # e_plus_rand = get_e_plus(major, inter, minor, a, b, c, j_shape, diff_rand)

            # e_plus = align_and_get_e_plus(data, mu_color_logL[central_mask], mu_color_logL[~central_mask], j_idx, diff)
            # e_plus_rand = align_and_get_e_plus(data, mu_color_logL[central_mask], mu_color_logL[~central_mask], j_shape, diff_rand)

            key, subkey = jran.split(key)
            start = time.time()
            # e1, e2 = align_and_project(subkey, data, central_alignment_strength, satellite_alignment_strength)
            los = jnp.array([x, y, z]).T
            ncp, west = project_NCP(los)
            e1, e2 = align_and_project_jax(subkey, data, jnp.asarray(mu_color_logL), west, ncp)

            end = time.time()
            total_time = end - start
            print("align and project time: {0:.3f} seconds".format(total_time))


            # TREECORR
            start = time.time()
            data_pos = treecorr.Catalog(ra = ra*np.pi/180, dec = dec*np.pi/180, r=r, ra_units='rad', dec_units='rad')
            rand_pos = treecorr.Catalog(ra=random_ra*np.pi/180, dec=random_dec*np.pi/180, r=random_r, ra_units='rad', dec_units='rad')
            data_shape = treecorr.Catalog(ra = ra*np.pi/180, dec = dec*np.pi/180, r=r, ra_units='rad', dec_units='rad', g1 = e1, g2 = e2)
            wgp_treecorr_list[idx], dwgp_treecorr_list[idx], rp_treecorr_list[idx] = measure_wgp(data_pos, data_shape, rand_pos)
            end = time.time()
            total_time = end - start
            print("treecorr time: {0:.3f} seconds".format(total_time))

            # start = time.time()
            # wgplus, _ = compute_wgplus_diff(pos, pos_rand, i_idx, 
            #                                         j_idx, i_rand, j_shape, rp_bins, pi_bins, e1, e2, i_RR, j_RR,
            #                                         rp_bin_idx, rp_bin_rand, rp_bin_RR, pi_bin_idx, pi_bin_rand, pi_bin_RR, 
            #                                         valid_mask, valid_mask_rand, pair_counts, pair_counts_rand, pair_counts_RR)
            # wgplus.block_until_ready()
            # wgplus_list = wgplus_list.at[idx].set(wgplus)
            # end = time.time()
            # total_time = end - start
            # print("correlation function time: {0:.3f} seconds".format(total_time))

            # NEW

            start = time.time()
            wgplus = e1 @ W1 + e2 @ W2
            wgplus.block_until_ready()
            wgplus_list = wgplus_list.at[idx].set(wgplus)
            wgplus_v2 = e1 @ W1_v2 + e2 @ W2_v2
            wgplus_v2.block_until_ready()
            wgplus_list_v2 = wgplus_list_v2.at[idx].set(wgplus_v2)
            end = time.time()
            total_time = end - start
            print("correlation function time: {0:.3f} seconds".format(total_time))


        wgp_treecorr = np.sum(wgp_treecorr_list, axis=0)/niter
        dwgp_treecorr = np.sum(dwgp_treecorr_list, axis=0)/niter
        rp_treecorr = np.sum(rp_treecorr_list, axis=0)/niter

        wgplus = np.sum(wgplus_list, axis=0)/niter
        err_v1 = np.std(wgplus_list, axis=0)#/np.sqrt(niter)
        wgplus_v2 = np.sum(wgplus_list_v2, axis=0)/niter
        err_v2 = np.std(wgplus_list_v2, axis=0)#/np.sqrt(niter)

        rp_edges = np.logspace(-1, 2, 21)
        rp_bin_centers = np.sqrt(rp_edges[:-1] * rp_edges[1:])
        print('.')

        ax[j].errorbar(rp_treecorr, wgp_treecorr*rp_treecorr, yerr=rp_treecorr*dwgp_treecorr, label='treecorr')
        ax[j].set_ylabel(r'$w_{g+} (r_p) x r_p $')
        ax[j].set_title(dataset_name)
        ax[j].errorbar(rp_bin_centers, wgplus*rp_bin_centers, err_v1*rp_bin_centers, label='diff wgplus v2', color='C1')
        # for n in range(niter):
        #     plt.plot(rp_bin_centers, wgplus_list[n]*rp_bin_centers, color='C1', alpha=0.15)
        #     plt.plot(rp_bin_centers, wgplus_list_v2[n]*rp_bin_centers, color='C2', alpha=0.15)
        ax[j].errorbar(rp_bin_centers, wgplus_v2*rp_bin_centers, err_v2*rp_bin_centers, label='diff wgplus window', color='C2')
        # plt.plot(rp_bin_centers, -wgplus*rp_bin_centers, linestyle='--', label='- new (pi bins, riemann sum integral)', color='C1')
        # plt.plot(rp_bin_centers, -wgplus_v2*rp_bin_centers, linestyle='--', label='- new (weighted avg over pi), / RR', color='C2')
        ax[j].set_xscale('log')
        ax[j].set_xlabel('r (Mpc)')
        ax[j].legend()

        j = j+1
    filepath = Path('test_comparison_des_sdss' + '.png')
    i=0
    while filepath.is_file():
        filepath = Path('test_comparison_des_sdss' + str(i) + '.png')
        i = i + 1
    plt.savefig(filepath)



