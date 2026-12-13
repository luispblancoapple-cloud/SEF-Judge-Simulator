const $ = (selector) => document.querySelector(selector);
let records = [];
let filtered = [];
let index = 0;
let mode = "psf";
let timer = null;
let requestNumber = 0;
let currentValue = 50;
let contrastRangeStatus = "exploratory; not calibrated from HSC component measurements";

const modeInfo = {
  psf: {
    min: 0, max: 100, value: 50, step: 1,
    eyebrow: "HSC MEASURED BLUR",
    title: "Pick a blur example",
    description: "The slider chooses a real blur pattern measured from the HSC development images.",
    minLabel: "Smallest measured", maxLabel: "Largest measured",
    note: "Each position selects a measured HSC PSF. It does not change a real HSC image."
  },
  noise: {
    min: 0, max: 100, value: 50, step: 1,
    eyebrow: "HSC MEASURED IMAGE GRAIN",
    title: "Pick a noise example",
    description: "The slider chooses an HSC variance map and sky pattern, then makes new simulated noise.",
    minLabel: "Quietest measured", maxLabel: "Noisiest measured",
    note: "Uses measured HSC variance and sky correlation to make synthetic noise; no raw HSC pixels are reused."
  },
  contrast: {
    min: 0.5, max: 2, value: 1, step: 0.05,
    eyebrow: "EXPLORATORY CONTRAST RANGE",
    title: "Set foreground-to-arc light",
    description: "This is the simulated foreground galaxy's total light divided by the lensed arc's total light.",
    minLabel: "Foreground = 0.5× arc", maxLabel: "Foreground = 2× arc",
    note: "This changes only the simulated foreground brightness. The range is exploratory, not measured from real lenses."
  }
};

function activeRecord() { return filtered[index] ?? null; }

function addChip(container, text, kind = "") {
  const chip = document.createElement("span");
  chip.className = `chip ${kind}`;
  chip.textContent = text;
  container.append(chip);
}

async function loadRecords() {
  const [recordsResponse, settingsResponse] = await Promise.all([
    fetch("/api/records"),
    fetch("/api/settings")
  ]);
  if (!recordsResponse.ok) throw new Error(await recordsResponse.text());
  if (!settingsResponse.ok) throw new Error(await settingsResponse.text());
  records = await recordsResponse.json();
  const settings = await settingsResponse.json();
  modeInfo.contrast.min = Number(settings.contrast_bounds[0]);
  modeInfo.contrast.max = Number(settings.contrast_bounds[1]);
  contrastRangeStatus = settings.contrast_range_status;
  filtered = records;
  populateScenePicker();
  $("#total-count").textContent = `${records.length.toLocaleString()} SIMULATED LENSES`;
  $("#count-tail").textContent = ` / ${filtered.length.toLocaleString()}`;
  showRecord();
}

function applyFilters() {
  const batch = $("#batch").value;
  const split = $("#split").value;
  filtered = records.filter((record) =>
    (batch === "all" || String(record.batch) === batch) &&
    (split === "all" || record.split === split)
  );
  index = 0;
  populateScenePicker();
  $("#count-tail").textContent = ` / ${filtered.length.toLocaleString()}`;
  showRecord();
}

function populateScenePicker() {
  const picker = $("#scene-select");
  const selectedId = activeRecord()?.scene_id;
  const options = document.createDocumentFragment();
  filtered.forEach((record) => {
    const option = document.createElement("option");
    option.value = record.scene_id;
    option.textContent = `${record.scene_id} · Batch ${record.batch} · ${record.split}`;
    options.append(option);
  });
  picker.replaceChildren(options);
  if (selectedId && filtered.some((record) => record.scene_id === selectedId)) {
    picker.value = selectedId;
  } else if (filtered.length) {
    picker.value = filtered[0].scene_id;
  }
}

function showRecord() {
  const record = activeRecord();
  if (!record) {
    $("#object-title").textContent = "No scenes found";
    $("#position").textContent = "—";
    $("#clean").removeAttribute("src");
    $("#observed").removeAttribute("src");
    $("#object-chips").replaceChildren();
    $("#data-chips").replaceChildren();
    $("#status").textContent = "Try another scene ID or filter.";
    return;
  }

  $("#object-title").textContent = record.scene_id;
  $("#scene-select").value = record.scene_id;
  $("#position").textContent = String(index + 1);
  $("#count-tail").textContent = ` / ${filtered.length.toLocaleString()}`;
  const sceneChips = $("#object-chips");
  sceneChips.replaceChildren();
  addChip(sceneChips, "lens", "good");
  addChip(sceneChips, `Batch ${record.batch}`);
  addChip(sceneChips, `${record.split} set`);
  addChip(sceneChips, `Einstein radius ${Number(record.einstein_radius_arcsec).toFixed(2)} arcsec`);
  addChip(sceneChips, `paired with ${record.paired_nonlens_type.replaceAll("_", " ")}`);

  $("#status").textContent = `${record.scene_id} is a simulated lens. Its paired non-lens example is ${record.paired_nonlens_type.replaceAll("_", " ")}.`;
  updatePreview();
}

function setMode(nextMode) {
  mode = nextMode;
  document.querySelectorAll(".mode").forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === mode);
  });
  const settings = modeInfo[mode];
  const slider = $("#slider");
  slider.min = settings.min;
  slider.max = settings.max;
  slider.step = settings.step;
  currentValue = mode === "contrast"
    ? Math.max(settings.min, Math.min(settings.max, Number(settings.value)))
    : Number(settings.value);
  slider.value = currentValue;
  $("#control-eyebrow").textContent = settings.eyebrow;
  $("#control-title").textContent = settings.title;
  $("#control-description").textContent = settings.description;
  $("#range-min").textContent = mode === "contrast"
    ? `Foreground = ${Number(settings.min).toFixed(2)}× arc`
    : settings.minLabel;
  $("#range-max").textContent = mode === "contrast"
    ? `Foreground = ${Number(settings.max).toFixed(2)}× arc`
    : settings.maxLabel;
  $("#setting-note").textContent = settings.note;
  updateValueLabel();
  updatePreview();
}

function updateValueLabel() {
  $("#slider-value").textContent = mode === "contrast"
    ? `Fg / arc ${Number(currentValue).toFixed(2)} : 1`
    : `${Math.round(currentValue)}th percentile`;
}

function updatePreview() {
  clearTimeout(timer);
  const thisRequest = ++requestNumber;
  timer = setTimeout(async () => {
    const record = activeRecord();
    if (!record) return;
    $("#loading").classList.add("show");
    try {
      const url = `/api/preview?index=${records.indexOf(record)}&mode=${mode}&value=${currentValue}`;
      const response = await fetch(url);
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Could not render the preview.");
      if (thisRequest !== requestNumber) return;
      $("#clean").src = result.clean_image;
      $("#observed").src = result.observed_image;
      const meta = result.meta;
      const dataChips = $("#data-chips");
      dataChips.replaceChildren();
      addChip(dataChips, `PSF ${meta.psf_fwhm_arcsec.toFixed(3)} arcsec`);
      addChip(dataChips, `PSF source row ${meta.psf_manifest_row}`);
      addChip(dataChips, `Noise σ ${meta.noise_sigma_median_dn.toFixed(3)} DN`);
      addChip(dataChips, `Noise model from HSC row ${meta.noise_manifest_row}`);
      addChip(dataChips, `Foreground / arc ${meta.foreground_to_arc_flux_ratio.toFixed(2)} : 1`);
      $("#sim-caption").textContent = mode === "psf"
        ? `Measured blur · ${meta.psf_fwhm_arcsec.toFixed(3)} arcsec`
        : mode === "noise"
          ? `Synthetic noise · HSC σ ${meta.noise_sigma_median_dn.toFixed(3)} DN`
          : `Exploratory foreground / arc ratio · ${meta.foreground_to_arc_flux_ratio.toFixed(2)} : 1`;
      if (mode === "contrast") {
        $("#setting-note").textContent = `${contrastRangeStatus}. The arc and lens shape stay fixed; only simulated foreground brightness changes.`;
      }
      $("#loading").classList.remove("show");
    } catch (error) {
      if (thisRequest !== requestNumber) return;
      $("#status").textContent = `Preview error: ${error.message}`;
      $("#loading").classList.remove("show");
    }
  }, 140);
}

document.querySelectorAll(".mode").forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});
$("#slider").addEventListener("input", (event) => {
  currentValue = Number(event.target.value);
  updateValueLabel();
  updatePreview();
});
$("#reset").addEventListener("click", () => {
  const settings = modeInfo[mode];
  currentValue = mode === "contrast"
    ? Math.max(settings.min, Math.min(settings.max, Number(settings.value)))
    : Number(settings.value);
  $("#slider").value = currentValue;
  updateValueLabel();
  updatePreview();
});
$("#prev").addEventListener("click", () => {
  if (!filtered.length) return;
  index = (index - 1 + filtered.length) % filtered.length;
  showRecord();
});
$("#next").addEventListener("click", () => {
  if (!filtered.length) return;
  index = (index + 1) % filtered.length;
  showRecord();
});
$("#scene-select").addEventListener("change", (event) => {
  const nextIndex = filtered.findIndex((record) => record.scene_id === event.target.value);
  if (nextIndex < 0) return;
  index = nextIndex;
  showRecord();
});
$("#batch").addEventListener("change", applyFilters);
$("#split").addEventListener("change", applyFilters);
document.addEventListener("keydown", (event) => {
  if (event.target.matches("input, select")) return;
  if (event.key === "ArrowLeft") $("#prev").click();
  if (event.key === "ArrowRight") $("#next").click();
});

loadRecords().catch((error) => {
  $("#status").textContent = `Could not load simulated scenes: ${error.message}`;
});
