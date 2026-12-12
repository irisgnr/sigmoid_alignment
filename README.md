Insert IA to Diffsky galaxies using nested sigmoid fuctions based on color, luminosity, and redshift to determine the alignment strength, and compare to DES & DESI survey results https://arxiv.org/pdf/2507.11530, https://academic.oup.com/mnras/article/524/2/2195/7220722#411124475


**The file sigmoid_alignment_strength_jax.py contains the sigmoid functions to calculate mu and the current list of parameters at the top.**

parameters are called "x0c, kc, low_c, high_c, x0L, kL, low_L, x0z, kz, low_z"
- x0c = r-z value of the r-z color sigmoid's midpoint
- kc = steepness of the color sigmoid
- low_c = lowest value of mu from the color sigmoid
- high_c = highest value
- same for the other parameters for luminosity and redshift, except high is the value of the previous sigmoid

<img width="1372" height="728" alt="image" src="https://github.com/user-attachments/assets/06643536-7882-419d-9b58-44c691e0ede6" />








To be added:
- Fit to recents UNIONS & SHEREx results with blue galaxies https://arxiv.org/html/2611.26593v1, https://arxiv.org/pdf/2610.40411
- HMC and covariance
- Run on most recent mock & try ellipsoidal nfw positions
