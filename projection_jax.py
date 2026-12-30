from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import jit as jjit


@jjit
def elementwise_dot(x, y):
    x = jnp.atleast_2d(x)
    y = jnp.atleast_2d(y)
    return jnp.sum(x * y, axis=1)

@jjit
def elementwise_norm(x):
    x = jnp.atleast_2d(x)
    return jnp.sqrt(jnp.sum(x ** 2, axis=1))

@jjit
def normalized_vectors(vectors):
    vectors = jnp.atleast_2d(vectors)
    npts = vectors.shape[0]

    return vectors / elementwise_norm(vectors).reshape((npts, -1))

@jjit
def project_onto_plane(x1, x2):
    n = normalized_vectors(x2)
    d = elementwise_dot(x1, n)

    return x1 - d[:, jnp.newaxis] * n


def project_NCP(lines_of_sight):
    """
    Project the unit vector to the North Celestial Pole (NCP), which is [0,0,1] in 3D cartesian, to the plane perpendicular to the line of sight
    This projection will give the unit vector (after normalization) towards North in the frame of the plane, which will become the vertical basis axis

    Parameters
    ----------
    lines_of_sight : np.ndarray
        an array of shape (npts, 3) conatining npts different lines of sight to npts number of objects.
        This is the vector perpendicular to the plane upon which that object's projection will lie

    Returns
    -------
    projected_ncp : np.ndarray
        An array of shape (npts, 3) containing the normalized projections of the NCP onto the plane of interest

    west : np.ndarray
        An array of shape (npts, 3) containing the axis pointing west. This must point "right" from the NCP
        i.e. making the line of sight our x, and the projected NCP our z, west is our y axis (using the traditional x,y,z coordinate system of x out of the board, y to the right, and z up)
        In this case, the line of sight is going into the board, the projected NCP goes up from the point where it hits the galaxy, then we cross in that order to get west
    """
    ncp = jnp.array([0,0,1])
    ncp = jnp.tile( ncp, len(lines_of_sight) ).reshape( len(lines_of_sight), 3 )
    mags = jnp.linalg.norm( lines_of_sight, axis=1 )
    ncp = ncp * mags[:, jnp.newaxis]

    projected_ncp = project_onto_plane( ncp, lines_of_sight )
    
    # the project ncp is the new vertical axis, get the new horizontal axis
    west = jnp.cross(lines_of_sight, projected_ncp)

    return normalized_vectors(projected_ncp), normalized_vectors(west)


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
    projections_2d : ndarray
        Numpy array of shape (npts, 2) storing a collection of 2d projected axes.
        These are the x,y coordinates in the frame of the plane perpendicular to the line of sight
    
    ncp : ndarray
        Numpy array of shape (npts, 3) storing a collection of 3d axes
        These axes are the unit vectors pointing towards the ncp on the plane perpendicular to the line of sight for each object.
        Note that these vectors are still represented in 3D, and the planes are defined in 3D cartesian space.
        Also note that the ncp is the vertical axis and west is the horizontal axis ("up" and right respectively)
    """
    
    projections = project_onto_plane( axes, lines_of_sight )                        # These projections are still in the same 3D cartesian space as the plane

    ncp, west = project_NCP(lines_of_sight)                                         # vertical and horizontal axes for the basis of this new 2D plane

    # Get new x and y coordinates in the basis of the plane (for each projection)
    xp = elementwise_dot( projections, west )
    yp = elementwise_dot( projections, ncp )
    projections_2d = jnp.vstack( [ xp, yp ] ).T

    return projections_2d, ncp, west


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

    is_singular = jnp.linalg.matrix_rank(W) < W.shape[-1]
    is_singular = is_singular[:, None, None]
    W = jnp.where(is_singular, jnp.linalg.pinv(W), jnp.linalg.inv(W))
    # W.at[is_singular].set( jnp.linalg.pinv(W[is_singular]) )     # use pseudo inverse if matrices are singular
    # W.at[~is_singular].set( jnp.linalg.inv(W[~is_singular]) )
    
    denom = W[:,0,0] + W[:,1,1] + 2*jnp.sqrt(W[:,0,0] * W[:,1,1] - W[:,0,1]**2)
    e1 = (W[:,0,0] - W[:,1,1]) / denom
    e2 = (2 * W[:,0,1]) / denom

    return e1, e2


def project_shape_to_sky(x, y, z, A, B, C, a, b, c):
    """Project the 3D shape tensor onto the (west, NCP) tangent plane.

    S_3D = a^2 A A^T + b^2 B B^T + c^2 C C^T
    Q_2D[i,j] = e_i . S_3D . e_j  for {e_i} = (west, NCP).

    Returns epsilon-form (e1, e2): e1 = (Qxx-Qyy)/(Qxx+Qyy+2*sqrt(det)),
    e2 = 2 Qxy/(Qxx+Qyy+2*sqrt(det)), with det = Qxx*Qyy - Qxy**2. This is the
    reduced-shear (ellipticity) convention, |e| = (1-q)/(1+q). Done for Treecorr purposes
    """

    los = jnp.array([x, y, z]).T

    # project_alignments_with_NCP
    A2d, _ncp, _west = project_alignments_with_NCP(A, los)
    B2d, _,   _      = project_alignments_with_NCP(B, los)
    C2d, _,   _      = project_alignments_with_NCP(C, los)

    Wxx = a**2 * A2d[:, 0]**2 + b**2 * B2d[:, 0]**2 + c**2 * C2d[:, 0]**2
    Wyy = a**2 * A2d[:, 1]**2 + b**2 * B2d[:, 1]**2 + c**2 * C2d[:, 1]**2
    Wxy = (a**2 * A2d[:, 0] * A2d[:, 1]
         + b**2 * B2d[:, 0] * B2d[:, 1]
         + c**2 * C2d[:, 0] * C2d[:, 1])

    T   = Wxx + Wyy
    det = Wxx * Wyy - Wxy**2
    sd  = 2.0 * jnp.sqrt(jnp.clip(det, 0.0, None))
    e1  = (Wxx - Wyy) / (T+sd)
    e2  = 2.0 * Wxy   / (T+sd)
    return e1, e2
    

def project_shape_fast(A, B, west, ncp, a, b, c):
    # A, B, C are orthonormal so A A^T + B B^T + C C^T = I.
    # S_3d = c^2 I + (a^2 - c^2) A A^T + (b^2 - c^2) B B^T

    Ax, Ay = jnp.sum(A * west, -1), jnp.sum(A * ncp, -1)
    Bx, By = jnp.sum(B * west, -1), jnp.sum(B * ncp, -1)

    Wxx = c**2 + (a**2 - c**2) * Ax**2 + (b**2 - c**2) * Bx**2
    Wyy = c**2 + (a**2 - c**2) * Ay**2 + (b**2 - c**2) * By**2
    Wxy = (a**2 - c**2) * Ax * Ay + (b**2 - c**2) * Bx * By

    T = Wxx + Wyy
    det = Wxx * Wyy - Wxy**2
    sd = 2.0 * jnp.sqrt(jnp.maximum(det, 1e-12))
    return (Wxx - Wyy) / (T + sd), 2.0 * Wxy / (T + sd)