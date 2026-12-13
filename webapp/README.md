# Lens Lab: Step 6 simulated-scene browser

Start the app from the repository folder:

```bash
.venv/bin/python webapp/server.py
```

Then open <http://127.0.0.1:8766>. Keep Terminal open while using it; press **Control+C** to stop the app.

The browser walks through all 1,800 simulated lens scenes made for Step 6. Use the **Simulated lenses** dropdown to jump to an ID; each entry also shows its batch and data split. The batch and split menus can narrow the list. The paired non-lens type and scene ID are shown for each lens. The 115 HSC cutout files are inputs used to measure blur and noise; they are not the number of simulated scenes.

The blur and image-grain sliders select actual measured examples from the HSC development data. Those HSC measurements are applied to a freshly rendered simulated lens. No real HSC image is displayed or edited. The lens-brightness slider shows **foreground total light / lensed-arc total light**. Its range comes from `step6_generate_datasets.py` (currently 0.5:1 to 2:1) so the preview stays in sync with the generator. This range is **exploratory, not calibrated from HSC lens and arc measurements**.

The two panels use one shared brightness scale so their pixel levels can be compared. The display uses an asinh stretch to keep both bright centers and faint arcs visible.

The app reads the generated `datasets/step6_provisional` files plus the development HSC cutouts, PSFs, and noise audit. Generate the Step 6 data first if those files are missing.
