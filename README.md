# Strong Lens Failure Modes

This repository contains planning materials and provisional code for an ISEF/SEFH computational astrophysics project.

## Project

**Diagnosing and Correcting the Physical Failure Modes of AI Strong-Lens Detection in Real Sky Surveys**

The project studies whether realistic telescope blur, image noise, and foreground-galaxy brightness improve simulated training data for strong-lens detection.

## Current status

Steps 4–6 have a working simulator, measured HSC observing-condition samplers, and a provisional simulated dataset. Step 7 has frozen training/evaluation settings, and the Step 8 matrix (five conditions × three seeds) is complete after teacher sponsor review and required ISEF/SEFH approvals. These runs use the provisional simulated dataset; they verify the pipeline and do not establish performance on real HSC lenses. Contrast bounds also remain exploratory because foreground and lensed-arc light have not yet been measured separately in real lens images.

## Running the code

Install the packages listed in `requirements.txt`. Download and extract the shared data archives from the [Step 6 provisional data release](https://github.com/AgentLegMcboo/strong-lens-failure-modes/releases/tag/step6-provisional-v1). This provides the `development actual cutouts/`, `psf development/`, and `datasets/step6_provisional/` folders expected by the Step 4–6 scripts. See [docs/data_release.md](docs/data_release.md) for file details and extraction instructions.

Start the interactive simulated-lens browser with:

```bash
.venv/bin/python webapp/server.py
```

See [webapp/README.md](webapp/README.md) for the browser controls. To practice oral science-fair defense Q&A grounded in Steps 4–9, start the local SEFH/ISEF Judge Defense Simulator with:

```bash
python judge_simulator/server.py
```

Then open `http://127.0.0.1:8767`. For remote team access over HTTPS (enabling Chrome/Edge live microphone speech-to-text without running Python locally), deploy `judge_simulator/` via **GitHub Pages** (`Settings → Pages → Source: GitHub Actions` using `.github/workflows/deploy-pages.yml`). See [judge_simulator/LLM_PROMPT_GUIDE.md](judge_simulator/LLM_PROMPT_GUIDE.md) for adding new difficulty-calibrated judge questions with any LLM.

To generate the provisional Step 6 dataset, see the instructions at the top of `step6_generate_datasets.py`. Large generated images and HSC FITS/PSF files are shared as downloadable GitHub Release assets, not committed to the code history.

See [docs/step7_protocol.md](docs/step7_protocol.md) for the frozen Step 7 settings, [docs/step7_run_summary.md](docs/step7_run_summary.md) for the seed-11 verification run, [outputs/step8/README.md](outputs/step8/README.md) with the [15-run register](outputs/step8/run_register.csv), [outputs/STEP10_STEP11_TEAM_SUMMARY.md](outputs/STEP10_STEP11_TEAM_SUMMARY.md) for Step 9–11 results, [docs/step10_step11_data_release.md](docs/step10_step11_data_release.md) for Drive dataset links and checksums, and [docs/step11_v2_v3_ablation_guide.md](docs/step11_v2_v3_ablation_guide.md) for the Step 11 `v2`/`v3`, contrast+clutter fix, grouped-CV ablation, and blind HSC test run configurations (`Gemini-result-Step-11` branch). Run training/evaluation with `step_7c_training-evaluation.py`, `step10_train_and_eval.py`, `step11_benchmark.py`, `step11_v3_pipeline.py`, or `step11_grouped_cv_ablation.py`.

## Repository map

- `step_4a_psf_control.py`, `step_4b_noise_control.py`, `step_4c_contrast_control.py` — simulate image blur, noise, and foreground-to-arc brightness.
- `step_5a_psf_sampler.py`, `step_5b_noise_sampler.py`, `step_5c_contrast_sampler.py` — measure and sample the settings used by the simulator.
- `step6_generate_datasets.py` — generate matched provisional training/validation data and controlled test scenes.
- `outputs/` — measurements and audit summaries from the current development sample.
- `tests/` — software checks for the simulator and samplers.
- `webapp/` — local browser for Step 6 simulated lens scenes.
- `judge_simulator/` — standalone local SEFH/ISEF judge Q&A simulator with speech-to-text and rubric scoring.
- `docs/`, `src/`, and `notebooks/practice_only/` — planning notes and earlier practice materials.
