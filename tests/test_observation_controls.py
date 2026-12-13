"""Small repeatable checks for the Step 4/5 observation controls.

Run from the repository root with ``python -m unittest discover -s tests``.
The FITS integration check needs Astropy, which is listed in requirements.txt.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from step_4a_psf_control import (
    gaussian_psf_placeholder,
    normalize_psf_kernel,
    observe_with_psf,
    render_lenstronomy_sis_scene,
)
from step_4b_noise_control import (
    add_gaussian_noise,
    center_crop_or_pad,
    estimate_blank_sky_correlation_kernel,
    observe_simulated_scene,
    valid_pixel_mask,
    valid_variance_pixel_mask,
)
from step_5a_psf_sampler import DevelopmentPSFSampler
from step_5b_noise_sampler import DevelopmentNoiseSampler


class PSFControlTests(unittest.TestCase):
    def test_lenstronomy_renders_a_lensed_scene_with_separate_components(self):
        components, parameters = render_lenstronomy_sis_scene(
            num_pixels=32, supersampling_factor=2
        )
        self.assertEqual(set(components), {"foreground", "lensed_source", "scene"})
        for image in components.values():
            self.assertEqual(image.shape, (32, 32))
            self.assertTrue(np.all(np.isfinite(image)))
            self.assertTrue(np.all(image >= 0))
        np.testing.assert_allclose(
            components["scene"],
            components["foreground"] + components["lensed_source"],
        )
        self.assertEqual(parameters["renderer"], "Lenstronomy")
        self.assertGreater(parameters["lens_magnification_in_cutout"], 1.0)

    def test_kernel_is_normalized_and_fwhm_is_in_arcseconds(self):
        kernel = gaussian_psf_placeholder(0.7, 0.168)
        normalized, original_sum = normalize_psf_kernel(kernel)
        self.assertAlmostEqual(float(normalized.sum()), 1.0, places=12)
        self.assertAlmostEqual(original_sum, 1.0, places=12)

    def test_different_psfs_preserve_scene_input_and_grid(self):
        yy, xx = np.indices((32, 33))
        scene = np.exp(-((xx - 15) ** 2 + (yy - 16) ** 2) / 12.0)
        scene_before = scene.copy()
        parameters = {"mass_model": "SIS", "source_position": [0.1, -0.2],
                      "source_geometry": {"radius": 0.2, "ellipticity": 0.3}}
        parameters_before = repr(parameters)
        a, _ = observe_with_psf(
            scene, gaussian_psf_placeholder(0.5, 0.168),
            pixel_scale_arcsec_per_pixel=0.168, is_placeholder=True,
        )
        b, _ = observe_with_psf(
            scene, gaussian_psf_placeholder(0.9, 0.168),
            pixel_scale_arcsec_per_pixel=0.168, is_placeholder=True,
        )
        self.assertEqual(a.shape, scene.shape)
        self.assertEqual(b.shape, scene.shape)
        self.assertFalse(np.allclose(a, b))
        np.testing.assert_array_equal(scene, scene_before)
        self.assertEqual(repr(parameters), parameters_before)


class NoiseControlTests(unittest.TestCase):
    def test_noise_is_reproducible_and_records_units(self):
        image = np.zeros((12, 13))
        variance = np.full_like(image, 0.04)
        one, metadata = add_gaussian_noise(image, variance, seed=9001)
        two, _ = add_gaussian_noise(image, variance, seed=9001)
        np.testing.assert_array_equal(one, two)
        self.assertEqual(metadata["image_unit"], "DN/pixel")
        self.assertEqual(metadata["variance_unit"], "(DN/pixel)^2")
        self.assertEqual(metadata["seed"], 9001)

    def test_correlated_noise_matches_requested_neighbor_correlation(self):
        image = np.zeros((128, 128))
        variance = np.ones_like(image)
        correlation = np.array([
            [0.0, 0.0, 0.0],
            [0.30, 1.0, 0.30],
            [0.0, 0.0, 0.0],
        ])
        noise, metadata = add_gaussian_noise(
            image, variance, seed=54, correlation_kernel=correlation
        )
        measured = np.corrcoef(noise[:, :-1].ravel(), noise[:, 1:].ravel())[0, 1]
        self.assertAlmostEqual(measured, 0.30, delta=0.06)
        self.assertEqual(metadata["correlation_model"]["method"],
                         "Fourier filtering from measured 2-D autocorrelation")

    def test_combined_observation_saves_psf_and_noise_settings(self):
        scene = np.ones((10, 10))
        original_parameters = {"mass_model": "fixed", "source_position": [0.1, 0.0]}
        output, metadata = observe_simulated_scene(
            scene, gaussian_psf_placeholder(0.6, 0.168), np.full((10, 10), 0.03),
            pixel_scale_arcsec_per_pixel=0.168,
            psf_id="TEST-ONLY", psf_file="placeholder", noise_seed=7,
            scene_parameters=original_parameters, psf_is_placeholder=True,
        )
        self.assertEqual(output.shape, scene.shape)
        self.assertTrue(metadata["psf"]["is_placeholder"])
        self.assertEqual(metadata["noise"]["seed"], 7)
        self.assertEqual(metadata["scene_parameters"], original_parameters)

    def test_shape_and_invalid_variance_are_rejected(self):
        with self.assertRaises(ValueError):
            add_gaussian_noise(np.zeros((2, 3)), np.ones((3, 2)), seed=1)
        with self.assertRaises(ValueError):
            add_gaussian_noise(np.zeros((2, 3)), np.zeros((2, 3)), seed=1)

    def test_mask_uses_decoded_bits_not_all_nonzero_pixels(self):
        # Bit 3 is deliberately not named in the reject map: it remains usable.
        mask = np.array([[0, 1, 4, 32, 8, 8192]], dtype=np.int32)
        valid = valid_pixel_mask(mask, {
            "BAD": 0, "EDGE": 2, "DETECTED": 5, "REJECTED": 13,
        })
        np.testing.assert_array_equal(valid, [[True, False, False, False, True, True]])

    def test_variance_mask_keeps_rejected_visits_and_bright_object_regions(self):
        mask = np.array([[1 << 13, 1 << 9, 1 << 8, 1]], dtype=np.int32)
        valid = valid_variance_pixel_mask(mask, {
            "REJECTED": 13, "BRIGHT_OBJECT": 9, "NO_DATA": 8, "BAD": 0,
        })
        np.testing.assert_array_equal(valid, [[True, True, False, False]])

    def test_crop_and_pad_rule_preserves_scale_and_target_shape(self):
        cropped, crop_info = center_crop_or_pad(np.ones((181, 179)), (180, 180), pad_value=0.5)
        self.assertEqual(cropped.shape, (180, 180))
        self.assertFalse(crop_info["pixel_scale_changed"])
        self.assertEqual(crop_info["crop_top_bottom"], [0, 1])
        padded, pad_info = center_crop_or_pad(np.ones((179, 180)), (180, 180), pad_value=0.5)
        self.assertEqual(padded.shape, (180, 180))
        self.assertEqual(padded[-1].mean(), 0.5)
        self.assertEqual(pad_info["pad_top_bottom"], [0, 1])

    def test_noise_sampler_repeats_for_same_seed_across_both_classes(self):
        records = [
            {"manifest_row": 1, "object_id": "lens", "filter": "i2",
             "variance_median_dn2": 0.01, "variance_p16_dn2": 0.008,
             "variance_p84_dn2": 0.012, "noise_sigma_median_dn": 0.1,
             "file": "lens.fits", "blank_sky_correlation_kernel": [[1.0]],
             "blank_sky_correlation_kernel_radius_pixels": 0},
            {"manifest_row": 2, "object_id": "negative", "filter": "i",
             "variance_median_dn2": 0.02, "variance_p16_dn2": 0.018,
             "variance_p84_dn2": 0.022, "noise_sigma_median_dn": 0.14,
             "file": "negative.fits", "blank_sky_correlation_kernel": [[1.0]],
             "blank_sky_correlation_kernel_radius_pixels": 0},
        ]
        a = DevelopmentNoiseSampler(records, seed=20261102)
        b = DevelopmentNoiseSampler(records, seed=20261102)
        self.assertEqual([a.sample() for _ in range(20)], [b.sample() for _ in range(20)])

    def test_psf_placeholder_sampler_is_reproducible_and_labeled(self):
        a = DevelopmentPSFSampler([], seed=42, allow_placeholder=True)
        b = DevelopmentPSFSampler([], seed=42, allow_placeholder=True)
        samples_a = [a.sample() for _ in range(8)]
        samples_b = [b.sample() for _ in range(8)]
        self.assertEqual([s.fwhm_arcsec for s in samples_a],
                         [s.fwhm_arcsec for s in samples_b])
        self.assertTrue(all(s.is_placeholder for s in samples_a))


class FitsIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from astropy.io import fits  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("Astropy is required for FITS integration tests.")

    def test_planes_are_discovered_by_labels_and_shapes(self):
        from astropy.io import fits
        from step_4b_noise_control import load_hsc_image_product, summarize_hsc_noise

        image = np.arange(20, dtype=np.float32).reshape(4, 5)
        mask = np.zeros((4, 5), dtype=np.int32)
        mask[0, 0] = 1 << 5  # DETECTED bit, excluded by the decoded plane name
        variance = np.full((4, 5), 0.04, dtype=np.float32)
        primary = fits.PrimaryHDU()
        primary.header["FILTER"] = "i2"
        primary.header["FLUXMAG0"] = 10 ** (27 / 2.5)
        primary.header["PSF_ID"] = 123
        primary.header["variance_scale"] = 1.15
        # Deliberately shuffled order; no code should depend on HDU numbers.
        var_hdu = fits.ImageHDU(variance, name="VARIANCE")
        mask_hdu = fits.ImageHDU(mask, name="MASK")
        mask_hdu.header["MP_DETECTED"] = 5
        image_hdu = fits.ImageHDU(image, name="IMAGE")
        image_hdu.header["CD1_1"] = -0.168 / 3600
        image_hdu.header["CD2_2"] = 0.168 / 3600
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.fits"
            fits.HDUList([primary, var_hdu, mask_hdu, image_hdu]).writeto(path)
            product = load_hsc_image_product(path)
        self.assertEqual(product.image.shape, product.variance.shape)
        self.assertEqual(product.metadata["filter"], "i2")
        self.assertAlmostEqual(product.metadata["derived_zero_point_mag_per_dn"], 27.0)
        summary = summarize_hsc_noise(product)
        self.assertEqual(summary["valid_variance_pixel_count"], 20)
        # One DETECTED pixel is excluded, then the brightest 20% of the
        # remaining blank-sky candidates are removed by the robust cut.
        self.assertEqual(summary["blank_sky_candidate_count"], 15)
        self.assertEqual(summary["variance_scale_header_unapplied"], 1.15)
        self.assertEqual(summary["blank_sky_correlation_kernel"][4][4], 1.0)

    def test_sampler_uses_cropped_full_variance_map_and_repairs_bad_pixels(self):
        from astropy.io import fits
        from step_5b_noise_sampler import DevelopmentNoiseSampler

        image = np.zeros((6, 6), dtype=np.float32)
        mask = np.zeros((6, 6), dtype=np.int32)
        mask[2, 2] = 1  # BAD
        variance = np.arange(1, 37, dtype=np.float32).reshape(6, 6) / 100.0
        variance[2, 2] = 0.0
        primary = fits.PrimaryHDU()
        mask_hdu = fits.ImageHDU(mask, name="MASK")
        mask_hdu.header["MP_BAD"] = 0
        var_hdu = fits.ImageHDU(variance, name="VARIANCE")
        image_hdu = fits.ImageHDU(image, name="IMAGE")
        image_hdu.header["CD1_1"] = -0.168 / 3600
        image_hdu.header["CD2_2"] = 0.168 / 3600
        record = {
            "manifest_row": 1,
            "object_id": "fixture",
            "filter": "i2",
            "variance_median_dn2": 0.2,
            "variance_p16_dn2": 0.1,
            "variance_p84_dn2": 0.3,
            "noise_sigma_median_dn": 0.4,
            "file": "fixture.fits",
            "blank_sky_correlation_kernel": [[1.0]],
            "blank_sky_correlation_kernel_radius_pixels": 0,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.fits"
            record["file"] = str(path)
            fits.HDUList([primary, mask_hdu, var_hdu, image_hdu]).writeto(path)
            sampler = DevelopmentNoiseSampler([record], seed=1)
            sample = sampler.sample()
            result, info = sampler.variance_map_with_metadata(
                sample, (4, 4), target_pixel_scale_arcsec_per_pixel=0.168
            )
        self.assertEqual(result.shape, (4, 4))
        self.assertGreater(float(result.std()), 0.0)
        self.assertTrue(np.all(result > 0))
        self.assertEqual(info["invalid_source_variance_pixels_filled"], 1)
        self.assertEqual(info["variance_scale_applied"], 1.0)


class ContrastControlTests(unittest.TestCase):
    def test_reports_integrated_flux_ratio_not_scale_ratio(self):
        from step_4c_contrast_control import apply_contrast_control

        foreground = np.full((10, 10), 10.0)
        arc = np.full((10, 10), 5.0)
        combined, metadata = apply_contrast_control(
            foreground, arc, foreground_scale=1.2, arc_scale=0.8
        )
        self.assertEqual(combined.shape, foreground.shape)
        # Base component ratio 2.0, times actual scales 1.2 / 0.8 = 3.0.
        self.assertAlmostEqual(metadata["foreground_to_arc_flux_ratio"], 3.0)

    def test_rejects_bad_component_arrays_or_scales(self):
        from step_4c_contrast_control import apply_contrast_control

        with self.assertRaises(ValueError):
            apply_contrast_control(np.ones((3, 3)), np.ones((2, 2)))
        with self.assertRaises(ValueError):
            apply_contrast_control(np.ones((3, 3)), np.ones((3, 3)), arc_scale=0)
        with self.assertRaises(ValueError):
            apply_contrast_control(-np.ones((3, 3)), np.ones((3, 3)))

    def test_contrast_sampler_repeats_for_same_seed(self):
        from step_5c_contrast_sampler import DevelopmentContrastSampler

        first = DevelopmentContrastSampler(seed=42).sample()
        second = DevelopmentContrastSampler(seed=42).sample()
        self.assertEqual(first, second)
        self.assertEqual(first["range_status"], "exploratory; not calibrated from HSC data")


class RealPSFIntegrationTests(unittest.TestCase):
    def test_downloaded_psfs_match_cutouts_by_coordinate(self):
        psf_directory = Path("psf development")
        if not psf_directory.exists():
            self.skipTest("Downloaded HSC PSFs are not present in this checkout.")
        from step_5a_psf_sampler import load_development_psfs

        records = load_development_psfs(
            psf_directory, "development only final part 4 C.csv"
        )
        self.assertEqual(len(records), 107)
        self.assertEqual(len({record.manifest_row for record in records}), len(records))
        self.assertTrue(all(np.isclose(record.kernel.sum(), 1.0) for record in records))
        self.assertTrue(all(not record.is_placeholder for record in records))


if __name__ == "__main__":
    unittest.main()
