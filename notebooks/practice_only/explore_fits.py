from astropy.io import fits
from astropy.utils.data import download_file
from astropy.wcs import WCS
from astropy.visualization import LogNormalization
import matplotlib.pyplot as plt
import numpy as np

# Download the FITS file (only downloads the first time)
fits_path = download_file(
    "https://astropy.stsci.edu/data/tutorials/FITS-images/HorseHead.fits",
    cache=True
)

print(f"Downloaded to: {fits_path}")

# Open the FITS file
hdul = fits.open(fits_path)



# Get the image and header
data = hdul[0].data
header = hdul[0].header

vmin = np.percentile(data, 5)
vmax = np.percentile(data, 99)

plt.imshow(data, vmin=vmin, vmax=vmax)
plt.colorbar()
plt.show()


# Display the image
plt.imshow(data, norm=LogNormalization(), cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
plt.colorbar()
plt.show()

hdul.close()