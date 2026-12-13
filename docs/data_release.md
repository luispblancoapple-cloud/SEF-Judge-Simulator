# Shared project data

Download the two archives from the GitHub release named **Step 6 provisional data**:

`https://github.com/AgentLegMcboo/strong-lens-failure-modes/releases/tag/step6-provisional-v1`

- `step6_provisional_dataset.tar.gz` contains the generated Step 6 training/validation and controlled-test images, manifests, configuration, and quality-check records. It expands into `datasets/step6_provisional/`.
- `hsc_pdr3_development_inputs.tar.gz` contains the 115 processed HSC PDR3 cutout FITS files and the 107 matching PSF model FITS files. These are processed survey products, not raw telescope exposures. It expands into `development actual cutouts/` and `psf development/`.

The generated-dataset archive lets partners inspect the images that were already made. To rerun Step 6, extract the HSC-input archive into the repository root; the code and development manifest are already in the repository. Then follow the commands in `step6_generate_datasets.py`.

If this repository is private, project partners need read access to the repository before they can download the release files.

To check that a downloaded archive is intact, compare its SHA-256 checksum:

| Archive | Size | SHA-256 |
| --- | ---: | --- |
| `step6_provisional_dataset.tar.gz` | 594 MB | `c9409791d5f7f7a0f476428315156343c2f2b6b4c73513f21935be501c781667` |
| `hsc_pdr3_development_inputs.tar.gz` | 27 MB | `9bd6508a57028b4b90b21b5d284a110e37d735485d0f8dd583b19f42e70670da` |

On macOS, run `shasum -a 256 filename.tar.gz` in Terminal. The extracted files are larger than the archives: about 745 MB for the generated dataset and 47 MB for the cutouts and PSFs.

**Status:** the dataset is provisional. Its foreground-to-arc contrast range is exploratory, the HSC `variance_scale` header is recorded but not applied, and the observing-condition sample pools come from the project's selected development cutouts rather than random HSC survey locations. See [the domain-randomization review](domain_randomization_review.md) before treating these files as final experimental data.

**HSC credit and use:** these are processed HSC PDR3 products, not raw exposures. The archive limits use to non-commercial scientific/educational purposes. Credit **NAOJ / HSC Collaboration** when sharing results or images. HSC says raw data are available separately through STARS or SMOKA. See [HSC PDR3 data access](https://hsc-release.mtk.nao.ac.jp/doc/index.php/data-access__pdr3/), [HSC PDR3 FAQ](https://hsc-release.mtk.nao.ac.jp/doc/index.php/faq__pdr3/), and [available PDR3 products](https://hsc-release.mtk.nao.ac.jp/doc/index.php/available-data__pdr3/).
