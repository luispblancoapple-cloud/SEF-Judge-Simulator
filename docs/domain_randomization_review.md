# Does the current simulation match published HSC-based lens simulations?

**Short answer: partly.** The blur and some noise settings come from real HSC measurements. The complete simulation is not yet calibrated to the HSC lens population.

## What matches established practice

- The simulator applies measured HSC PSF images to simulated lens scenes. It keeps the PSF image, rather than replacing every blur with a circular Gaussian width. In this cutout sample, 107 PSFs have equivalent circular widths from **0.81 to 1.33 arcsec**, with a median of **1.05 arcsec**. These widths come from unweighted second moments of the full PSF image.
- The noise sampler reads HSC variance maps and measures a two-dimensional pattern of how nearby blank-sky pixels move together. HSC coadds have correlated noise from image resampling, so measuring that pattern is appropriate.
- When blur and noise both vary, the generator samples them from the same HSC cutout row when possible. This keeps the two observing conditions paired.

These choices are consistent with HSC simulation methods that use coadd PSFs and empirical blank-sky noise correlations. See [Mandelbaum et al. (2018), HSC weak-lensing simulations](https://academic.oup.com/mnras/article/481/3/3170/5091815).

The measured median noise standard deviation from the variance maps is **0.061 DN/pixel** in `i` (48 cutouts) and **0.064 DN/pixel** in `i2` (67 cutouts). The full ranges are **0.048–0.142** and **0.046–0.176 DN/pixel**, respectively. These are measurements from the current selected cutouts, not recommended universal HSC settings.

For context, HSC describes its Wide-layer `i`-band median seeing as about **0.6 arcsec**. That is a different survey summary and may use a different PSF-size definition than our unweighted full-kernel moment width. So the numbers do not prove an error, but the gap is large enough that we should compare both methods on the same PSF files before calling our blur range validated. The cutouts also come from selected objects, not random survey locations. [HSC PDR3 survey information](https://hsc-release.mtk.nao.ac.jp/doc/index.php/survey__pdr3/)

## What still differs or needs checking

1. **The observing-condition pool is small and selected.** It has 107 PSFs and 115 variance maps from the project's chosen cutouts, rather than random positions across the full HSC survey. Some cutouts use `i` and others `i2`; the current Step 6 sampler pools them together. This may not represent the seeing and depth distribution for either filter separately.
2. **The stored variance may already account partly for correlated noise.** HSC documentation and simulation papers say the coadd variance values are scaled because the full pixel covariance is not stored in the variance plane. This generator uses the delivered variance map and then adds measured pixel correlations. The `variance_scale` header is recorded but not applied. We need compare blank-sky pixel scatter to the variance plane and confirm the header's meaning before deciding whether the simulated noise is too high or too low.
3. **The noise recipe is not yet fully checked.** Our generator draws correlated Gaussian noise using HSC variance maps. HSC's coadd pipeline scales stored variance values, and HSC simulation work explicitly accounts for that scale while modeling pixel correlations. Our code records the `variance_scale` header but uses a scale of 1 until the exact data handling is checked. Also, we have not independently modeled the lensed source's photon-counting noise; whether an extra term is needed depends on what the delivered variance map already includes. [Mandelbaum et al. (2018)](https://academic.oup.com/mnras/article/481/3/3170/5091815) explain the variance scaling and correlation treatment. Published lens simulations do not all use the same Poisson-noise choice: for example, [HOLISMOKES IV](https://doi.org/10.1051/0004-6361/202039574) says it neglects an additional lensed-arc Poisson term.
4. **Foregrounds and background sources are simple models.** Current scenes use a single analytic foreground profile, an SIS lens-mass model, and a single analytic source profile. Published HSC lens simulations have also used real HSC foreground-galaxy images and more varied source-galaxy morphologies. Our current images therefore do not cover all the real shape, color, and blending differences.
5. **Foreground-to-arc brightness remains uncalibrated.** The Step 6 range `[0.5, 2.0]` is explicitly exploratory. It must not be described as HSC-measured.

## Recommended next checks

- Keep `i` and `i2` observing-condition pools separate, or use one filter consistently.
- Compare our PSF width estimator with HSC's own reported size measure on the exact same PSF files. If possible, also sample PSFs from random HSC sky positions instead of only the selected project objects.
- Measure noise on random blank-sky positions and compare the measured pixel scatter with `sqrt(VARIANCE)` and the `variance_scale` header. Then decide how to combine the variance map and correlation pattern without counting covariance twice.
- Check whether the delivered variance map already includes the source's photon-counting noise before deciding if another Poisson term belongs in the simulator.
- Add real HSC foregrounds and more varied source morphologies as separate realism conditions.
- Calibrate foreground/arc ratios from reviewed component fits before changing the exploratory bounds.

Until those checks are complete, describe this as **HSC-observing-condition-informed simulation**, not a fully HSC-calibrated lens population.

## HSC data credit and use

The included cutouts and PSF models are processed HSC PDR3 products, not raw exposures. The HSC archive restricts data use to non-commercial scientific/educational purposes and asks users to credit **NAOJ / HSC Collaboration**. See the [HSC PDR3 data-access page](https://hsc-release.mtk.nao.ac.jp/doc/index.php/data-access__pdr3/) and [PDR3 usage note](https://hsc-release.mtk.nao.ac.jp/doc/index.php/faq__pdr3/). HSC says actual raw data must be obtained separately through STARS or SMOKA.
