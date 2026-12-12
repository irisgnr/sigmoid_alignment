'''Adapted from Nick Van Alfen's alignment_strengths.py'''

import jax
from jax import jit as jjit
from jax import numpy as jnp

# sigmoid parameter list for current version with color, luminosity, and redshift
# x0c, kc, low_c, high_c, x0L, kL, low_L, x0z, kz, low_z
low = [1.0, 7.87, 0.149, 0.99, -0.407, 8.66, 0.11, 0.85, -8.06, 0.316]
high = [1.0, 5.87, 0.349, 0.99, -0.407, 6.66, 0.31, 0.85, -8.06, 0.416]


@jjit
def sigmoid(x, x0, k, y_low, y_high):
    """
    Generic function for sigmoid.

    Parameters
    ----------
    x : jax.numpy.ndarray
        The input values.
    x0 : float
        The x-value of the sigmoid's midpoint.
    k : float
        The steepness of the sigmoid.
    y_low : float
        The lower asymptote of the sigmoid.
    y_high : float
        The upper asymptote of the sigmoid.
    """
    return y_low + (y_high - y_low) * jax.nn.sigmoid(k * (x - x0))


def compound_sigmoid(x, params_list):
    """
    Use a series of sigmoids to build a more complex alignment strength.
    The result of one sigmoid will be used as y_high for the next sigmoid in line.

    Parameters
    ----------
    x : list of jax.numpy arrays
        The input values to the various sigmoids.
        List should be in order from lowest level to highest level
        (e.g. the first element uses its full params_list, while the second uses the result of the first as it's y_high value)
    params_list : list of dicts from str to numerical. This holds the parameters for each sigmoid.
        The key for the layered param may omitted.

    Returns
    -------
    jnp.ndarray
        The output of the final sigmoid in the series.
    """
                  
    # Do the first as normal
    results = sigmoid(x[0], **params_list[0])

    # Iterate through the rest,using previous values as a parameter in the next sigmoid
    for i in range(len(x) - 1):
        p = params_list[i+1]
        results = sigmoid(x[i+1], x0=p['x0'], k=p['k'], y_low=p['y_low'], y_high=results)
    
    return results


@jjit
def luminosity_from_mag(redshift, r_mag, x, y, z):
    '''
    returns log(L/L0)
        Where L is the luminosity in units of L_solar, defined as 10**((mag_sun - r_abs_mag) / 2.5).
        r_abs_mag is the absolute magnitude in the LSST r band.
        And L0 is a reference value defined as the luminosity (using the equation above) of a galaxy with r_abs_mag = -22.
    '''
    cd = jnp.sqrt(x**2 + y**2 + z**2) # comoving distance
    d = (1 + redshift)*cd # luminosity distance
    r_abs_mag = r_mag - 5*jnp.log10(d* 10**6) + 5

    L_over_L0 = 10**((-22 - r_abs_mag) / 2.5)

    return jnp.log10(jnp.asarray(L_over_L0))


def mu_color_luminosity_redshift(x, y, z, r_mag, z_mag, redshift, params=low):
    """
    Find the alignment strength based on r-z color, luminosity, & redshift.

    Parameters
    ----------
    x, y, z: positions of galaxies in the sample.
    r_mag, z_mag: apparent magnitudes of galaxies from the r and z LSST bands.
    redshift: redshift
    params: array of sigmoid paramters, in order: x0, k, y_low, y_high for the first sigmoid, followed by 
            x0, k, y_low for the second, etc.

    Returns
    -------
    jnp.ndarray
        The output of the compound sigmoid for these properties.
    """

    log_luminosity = luminosity_from_mag(redshift, r_mag, x, y, z)
    colorrz = r_mag - z_mag

    x0c, kc, low_c, high_c, x0L, kL, low_L, x0z, kz, low_z = params

    sigmoid_params_colorrz = {"x0": x0c, "k": kc, "y_low": low_c, "y_high": high_c}
    sigmoid_params_L = {"x0": x0L, "k": kL, "y_low": low_L, "y_high": 1.0}
    sigmoid_params_z = {"x0": x0z, "k": kz, "y_low": low_z, "y_high": 1.0}
    
    x_data = [colorrz, log_luminosity, redshift]
    params_list = [sigmoid_params_colorrz, sigmoid_params_L, sigmoid_params_z]

    return compound_sigmoid(x_data, params_list)





'''
no redshift

# params = np.array([1.1, 4.5, 0.0, 1.0, -1.7, 1.5, 0.3, 1.0])
def mu_color_luminosity(x, y, z, r_mag, z_mag, params=params):
    """
    Find the alignment strength based on r-z color & luminosity.

    Parameters
    ----------
    x, y, z: positions of galaxies in the sample.
    mag_r, mag_z: apparent magnitudes of galaxies from the r and z LSST bands.
    params: array of sigmoid paramters, in order: x0, k, y_low, y_high for the first sigmoid, followed by 
            x0, k, y_low for the second

    Returns
    -------
    np.ndarray
        The output of the compound sigmoid for these properties.
    """

    log_luminosity = luminosity_from_mag(r_mag, redshift, x, y, z)
    colorrz = r_mag - z_mag

    x0c, kc, low_c, high_c, x0L, kL, low_L = params

    sigmoid_params_colorrz = {"x0": x0c, "k": kc, "y_low": low_c, "y_high": high_c}
    sigmoid_params_L = {"x0": x0L, "k": kL, "y_low": low_L, "y_high": 1.0}
    
    x_data = [colorrz, log_luminosity]
    params_list = [sigmoid_params_colorrz, sigmoid_params_L]

    return compound_sigmoid(x_data, params_list)
'''