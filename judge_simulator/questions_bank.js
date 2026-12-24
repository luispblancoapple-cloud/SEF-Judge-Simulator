/**
 * Grounded SEFH / ISEF Judge Question Bank (42 Questions)
 * Every metric, file convention, and caveat matches Steps 4–11 outputs.
 */

export const DIFFICULTY_OPTIONS = {
  standard: "Standard (Place Award)",
  hard: "Hard (Special Award / Category Lead)",
  adversarial: "Adversarial (Grand Award / Finalist)",
};

export const PERSONA_OPTIONS = {
  generalist: "Generalist SEFH Judge",
  astrophysics: "Astrophysics Domain Specialist",
  ml_cv: "ML & Computer Vision Researcher",
  rigor: "Experimental & Statistical Rigor Judge",
};

export const ROLE_OPTIONS = {
  full_team: "Full Team Defense",
  ishaan: "Ishaan Kamat (Lead A)",
  luis: "Luis Blanco (Partner B)",
  advaith: "Advaith Bade (Partner C)",
};

export const STRICTNESS_OPTIONS = {
  encouraging: "Encouraging (Coaching)",
  standard: "Standard SEFH",
  strict: "Strict ISEF Finalist",
};

export const QUESTIONS_BANK = [
  // ================= STANDARD (PLACE AWARD) — 12 QUESTIONS =================
  {
    id: "Q01",
    difficulty: "standard",
    persona: "generalist",
    role: "ishaan",
    topic: "Project Motivation & Survey Scale",
    question_text: "Why is detecting strong gravitational lenses with AI an important problem right now, and why can't astronomers just inspect candidates visually?",
    follow_up_prompt: "With upcoming surveys like Rubin LSST and Euclid, what specifically breaks when models trained on simulations move onto real sky cutouts?",
    required_concepts: [
      { label: "Rare signal in massive galaxy catalogs", patterns: ["rare", "million", "billion", "lsst", "euclid", "rubin", "hsc", "massive", "too many", "human"] },
      { label: "Need automated CNN / AI screening", patterns: ["automate", "cnn", "resnet", "neural network", "machine learning", "deep learning", "classifier"] },
      { label: "Sim-to-real failure under observing variations", patterns: ["simulation", "synthetic", "real", "domain gap", "blur", "noise", "contrast", "fail"] },
    ],
    quantitative_anchors: [
      { label: "HSC PDR3 survey benchmark", display: "Subaru HSC PDR3", patterns: ["hsc", "pdr3", "subaru", "hyper suprime"] },
      { label: "15 trained ResNet-18 models / 5 conditions", display: "15 models (5 conditions × 3 seeds)", patterns: ["15", "five condition", "5 condition", "three seed", "3 seed"] },
    ],
    required_caveats: [
      { label: "Even randomized synthetic models face a real-survey gap", patterns: ["gap", "real", "exploratory", "incomplete", "not enough", "alone"] },
    ],
    anti_patterns: [],
    model_answer: "Upcoming wide-field surveys like Rubin LSST, Euclid, and Subaru HSC image millions to billions of galaxies, while strong lenses occur in roughly one in thousands—making pure human inspection impossible. Astronomers rely on CNNs trained on simulated lenses, but those models break when real telescope seeing, sky noise, and foreground galaxy brightness shift. In this project, we built a controlled diagnostic pipeline calibrated to Subaru HSC PDR3, trained 15 ResNet-18 models across five conditions and three seeds, and measured exactly which physical distortions cause detection failures—while testing honestly where pure domain randomization still falls short on real HSC cutouts."
  },
  {
    id: "Q02",
    difficulty: "standard",
    persona: "generalist",
    role: "luis",
    topic: "Four-Step Diagnostic Pipeline",
    question_text: "Walk me through your overall engineering pipeline from raw telescope data to diagnosing AI failure modes.",
    follow_up_prompt: "How do you keep your calibration data separate from your final real-sky evaluation cutouts?",
    required_concepts: [
      { label: "Four-stage Measure → Control → Sample → Evaluate flow", patterns: ["measure", "control", "sample", "evaluate", "pipeline", "step 4", "step 5", "step 6", "step 7"] },
      { label: "Three isolated physical knobs (blur, noise, contrast)", patterns: ["psf", "blur", "noise", "contrast", "brightness"] },
      { label: "Matched pair simulation + frozen CNN evaluation", patterns: ["pair", "resnet", "matched", "frozen", "threshold"] },
    ],
    quantitative_anchors: [
      { label: "96×96 pixel image stamp", display: "96×96 pixels (0.168 arcsec/px)", patterns: ["96", "0.168"] },
      { label: "1,800 matched scene pairs (18,000 images)", display: "1,800 scene pairs / 18,000 images", patterns: ["1800", "1,800", "18000", "18,000"] },
    ],
    required_caveats: [
      { label: "Real HSC cutouts are never pasted as synthetic backgrounds", patterns: ["never", "without ever pasting", "pasting", "background", "calibration", "separate", "leak"] },
    ],
    anti_patterns: [
      { label: "Must not say real HSC cutouts were used as training backgrounds", patterns: ["pasted onto", "real background", "trained on real hsc"] },
    ],
    model_answer: "We follow a four-step Measure, Control, Sample, and Evaluate pipeline. First, we measure real PSF blur kernels and sky noise variance maps from 115 Subaru HSC PDR3 development cutouts without ever pasting real cutouts into training images. Second, our Step 4 physics modules isolate PSF blur, correlated noise, and foreground-to-arc contrast on clean Lenstronomy 96-by-96 scenes. Third, Step 5 samplers draw measured HSC observing conditions to generate 1,800 matched lens and non-lens pairs—18,000 images total—across five training conditions. Finally, we train 15 ResNet-18 models under frozen thresholds and evaluate them across controlled sweeps and an independent real HSC test set."
  },
  {
    id: "Q03",
    difficulty: "standard",
    persona: "astrophysics",
    role: "ishaan",
    topic: "PSF Blur Physics",
    question_text: "What is a Point Spread Function (PSF), and why did you expect atmospheric seeing to hurt gravitational lens detection?",
    follow_up_prompt: "Did PSF blur actually turn out to be a catastrophic failure mode in your controlled Step 9 sweep?",
    required_concepts: [
      { label: "PSF smears point sources via atmosphere and optics", patterns: ["point spread", "psf", "smear", "blur", "atmosphere", "seeing", "optics", "convol"] },
      { label: "Thin arcs blend into foreground or sky noise", patterns: ["arc", "thin", "blend", "wash", "smear", "einstein"] },
      { label: "Blur impact across natural HSC range was mild", patterns: ["mild", "robust", "did not", "high recall", "97", "98", "99", "not catastrophic"] },
    ],
    quantitative_anchors: [
      { label: "5-point blur FWHM sweep (0.942\" to 1.157\")", display: "0.942\" to 1.157\" FWHM", patterns: ["0.94", "1.15", "1.16", "1.049", "0.81", "1.33"] },
      { label: "Recall stayed ≥ 97.7% across blur sweep", display: "Recall ≥ 97.7% (FPR ≤ 0.4%)", patterns: ["97.7", "98.9", "99", "0.977", "0.99"] },
    ],
    required_caveats: [
      { label: "Applies within HSC's natural seeing distribution", patterns: ["hsc", "seeing range", "natural", "resolution", "0.168"] },
    ],
    anti_patterns: [],
    model_answer: "The Point Spread Function describes how atmospheric turbulence and telescope optics blur a sharp point of light into a wider profile. Because gravitational lens arcs are thin and sit close to the bright foreground galaxy, bad seeing can smear the arc into the foreground core. In Step 4A and 5A, we convolved Lenstronomy scenes with 107 measured HSC PSF kernels spanning 0.81 to 1.33 arcseconds FWHM, and tested a controlled five-level sweep from 0.942 to 1.157 arcseconds. Interestingly, within HSC's natural seeing range, ResNet-18 was quite robust: all five conditions kept recall at or above 97.7% with false-positive rates below 0.4%."
  },
  {
    id: "Q04",
    difficulty: "standard",
    persona: "astrophysics",
    role: "luis",
    topic: "Noise & Sky Depth",
    question_text: "How do you simulate realistic sky noise in Step 4B, and why is it better than just adding simple Gaussian white noise?",
    follow_up_prompt: "What happened to models trained without noise randomization when tested at your high-noise stress level?",
    required_concepts: [
      { label: "Uses per-pixel HSC variance maps + 2-D correlation kernel", patterns: ["variance map", "correlation", "correlated", "spatial", "neighbor", "blank sky", "blank-sky"] },
      { label: "Coadded survey images create correlated noise clumps", patterns: ["clump", "resample", "coadd", "white noise", "uncorrelated", "false arc", "artifact"] },
      { label: "Measured from real HSC FITS extensions", patterns: ["fits", "variance", "mask", "image", "hsc"] },
    ],
    quantitative_anchors: [
      { label: "5-point noise sweep (0.052 to 0.092 DN/pixel)", display: "0.052 to 0.092 DN/pixel", patterns: ["0.052", "0.065", "0.092", "dn"] },
      { label: "Without-noise FPR spiked to 11.6% mean (26.7% seed 11)", display: "11.6% mean FPR (26.7% seed 11)", patterns: ["11.6", "0.116", "26.7", "0.267"] },
    ],
    required_caveats: [
      { label: "Real HSC cutouts never receive extra synthetic noise", patterns: ["never", "calibration", "real hsc", "native"] },
    ],
    anti_patterns: [],
    model_answer: "Simple white noise assumes every pixel varies independently, which does not match real telescope coadds where resampling makes noise spatially correlated across neighboring pixels. In Step 4B, we extract the actual per-pixel VARIANCE plane and fit a 2-D blank-sky correlation kernel from HSC development cutouts, then generate fresh correlated noise maps for our simulated scenes without ever altering real HSC science cutouts. Across our Step 9 noise sweep up to 0.092 DN per pixel, models trained without noise randomization kept high recall but suffered a false-positive explosion—averaging 11.6% FPR and spiking to 26.7% in seed 11, compared to just 0.4% under full randomization."
  },
  {
    id: "Q05",
    difficulty: "standard",
    persona: "astrophysics",
    role: "advaith",
    topic: "Foreground-to-Arc Contrast",
    question_text: "What do you mean by foreground-to-arc contrast, and what did Step 9 reveal when foreground galaxies outshine their lensed arcs?",
    follow_up_prompt: "Why is your [0.5, 2.0] flux ratio sweep labeled exploratory rather than calibrated to HSC?",
    required_concepts: [
      { label: "Ratio of foreground galaxy flux to lensed arc flux", patterns: ["foreground", "arc", "ratio", "flux", "bright", "glare", "drown"] },
      { label: "Fixed models suffer catastrophic recall collapse", patterns: ["collapse", "zero", "fail", "blind", "fixed"] },
      { label: "Contrast randomization rescues detection", patterns: ["randomization", "rescue", "recover", "contrast"] },
    ],
    quantitative_anchors: [
      { label: "Fixed recall drops from 99.3% to 0.0% at 2.0× contrast", display: "99.3% → 0.0% recall at 2.0×", patterns: ["99.3", "0%", "0.0%", "zero", "2.0", "2x"] },
      { label: "Full randomization maintains 98.8% recall at 2.0×", display: "98.8% recall (full randomization)", patterns: ["98.8", "0.988"] },
    ],
    required_caveats: [
      { label: "Contrast bounds [0.5, 2.0] are exploratory, not measured from real HSC decompositions", patterns: ["exploratory", "uncalibrated", "not measured", "decompose", "separate"] },
    ],
    anti_patterns: [],
    model_answer: "Foreground-to-arc contrast is the total summed brightness of the central lens galaxy divided by the brightness of the lensed background arc. In Step 4C, we scale those two noiseless components independently before PSF blurring and noise. Contrast turned out to be our sharpest controlled failure mode: when the foreground galaxy was twice as bright as the arc, the fixed-training models collapsed from 99.3% recall down to 0.0%, whereas full domain randomization maintained 98.8% recall. We explicitly mark this 0.5-to-2.0 flux ratio range as exploratory because foreground and arc light have not yet been photometrically decomposed in real HSC lenses."
  },
  {
    id: "Q06",
    difficulty: "standard",
    persona: "ml_cv",
    role: "advaith",
    topic: "Model Architecture & Inputs",
    question_text: "What neural network architecture did you use, and why did you keep the model identical across all five training conditions?",
    follow_up_prompt: "How do you normalize pixel intensities across images, and why didn't you compute statistics on the full dataset?",
    required_concepts: [
      { label: "1-channel 96×96 ResNet-18 with 2 output logits", patterns: ["resnet", "18", "1 channel", "one channel", "96", "two logit", "2 logit", "binary"] },
      { label: "Hold architecture/hyperparameters fixed to isolate data effect", patterns: ["isolate", "constant", "identical", "fair", "data", "hyperparameter", "random init"] },
      { label: "Train-only pixel normalization", patterns: ["train only", "training split", "mean", "standard deviation", "leakage"] },
    ],
    quantitative_anchors: [
      { label: "Adam lr=1e-4, weight decay 1e-4, batch 32, 10 epochs", display: "Adam 1e-4, batch 32, 10 epochs", patterns: ["adam", "1e-4", "32", "10 epoch", "ten epoch"] },
      { label: "15 models across 5 conditions × 3 seeds", display: "15 models (5 × 3 seeds: 11, 22, 33)", patterns: ["15", "11", "22", "33"] },
    ],
    required_caveats: [
      { label: "Pipeline verifies data effects rather than tuning a bespoke SOTA architecture", patterns: ["diagnostic", "verify", "baseline", "simple", "provisional", "not model capacity", "data physics"] },
    ],
    anti_patterns: [],
    model_answer: "We used a standard ResNet-18 modified for single-channel 96-by-96 inputs and two output logits, trained from random initialization with Adam at learning rate 1e-4, weight decay 1e-4, batch size 32, for 10 epochs. Keeping the architecture and hyperparameters frozen across all 15 runs ensures that any performance difference comes strictly from the training data physics—fixed versus randomized blur, noise, and contrast—not model capacity or tuning tricks. Each condition's pixel mean and standard deviation are computed from its training split alone and frozen for validation and testing to prevent data leakage."
  },
  {
    id: "Q07",
    difficulty: "standard",
    persona: "rigor",
    role: "luis",
    topic: "Hard Negatives Taxonomy",
    question_text: "What types of non-lens galaxies are in your real-HSC negative test set, and why do astronomers care about them?",
    follow_up_prompt: "Which hard-negative category triggered the most false alarms on randomized models in your exploratory HSC run?",
    required_concepts: [
      { label: "Ordinary galaxies vs. curved lookalikes (spirals, rings, mergers)", patterns: ["ordinary", "spiral", "ring", "merger", "tidal", "impostor", "lookalike"] },
      { label: "Curved arms/rings mimic gravitational arcs", patterns: ["arm", "arc", "mimic", "einstein", "confuse", "false positive"] },
      { label: "Real negatives vastly outnumber lenses in sky surveys", patterns: ["rare", "outnumber", "false positive", "contamination", "survey"] },
    ],
    quantitative_anchors: [
      { label: "166 available real HSC test negatives", display: "166 negatives (60 random, 27 ord, 27 spiral, 26 ring, 26 merger)", patterns: ["166", "60", "27", "26"] },
      { label: "18 random_galaxy coordinates uncovered in HSC-I pdr3_wide", display: "18 uncovered random_galaxy offsets (of 184 planned)", patterns: ["18", "uncovered", "missing", "184"] },
    ],
    required_caveats: [
      { label: "Real-HSC sample remains exploratory due to 18 uncovered offsets and uncalibrated contrast", patterns: ["incomplete", "exploratory", "18", "uncovered", "missing"] },
    ],
    anti_patterns: [],
    model_answer: "Our real HSC negative sample pairs random and ordinary galaxies with astrophysical impostors: spiral galaxies whose arms wrap around cores, ring galaxies that resemble Einstein rings, and merging or tidal galaxies with distorted stellar streams. Out of 184 planned test negatives in Batch 2, 166 unique non-development cutouts are verified on disk—all 27 ordinary galaxies, 27 spirals, 26 rings, 26 mergers, and all 60 HSC-PDR3-covered random galaxies—while 18 random-galaxy spatial offsets fall outside HSC-I pdr3_wide footprint coverage. Because those 18 lack imaging, we keep our real-HSC evaluation labeled exploratory and incomplete."
  },
  {
    id: "Q08",
    difficulty: "standard",
    persona: "rigor",
    role: "advaith",
    topic: "Matched Pair Design",
    question_text: "Why did you generate twin 'matched pairs' of simulated lenses and non-lenses instead of sampling random unrelated galaxies?",
    follow_up_prompt: "How does that matched-pair design help your statistical analysis in Step 9?",
    required_concepts: [
      { label: "Same foreground galaxy with vs. without background arc", patterns: ["same foreground", "twin", "without", "pair", "identical", "only the arc"] },
      { label: "Prevents model from cheating on foreground properties", patterns: ["cheat", "shortcut", "brightness", "size", "foreground", "confound"] },
      { label: "Enables exact paired comparisons across severity levels", patterns: ["paired", "compare", "scene", "severity", "cancel"] },
    ],
    quantitative_anchors: [
      { label: "1,800 matched pairs (270 held-out test pairs)", display: "1,800 total pairs / 270 test pairs", patterns: ["1800", "1,800", "270"] },
      { label: "540 images per test variant", display: "540 images per variant", patterns: ["540"] },
    ],
    required_caveats: [
      { label: "Pair IDs are strictly disjoint across train, validation, and test splits", patterns: ["disjoint", "split", "leakage", "train", "test"] },
    ],
    anti_patterns: [],
    model_answer: "In each matched pair, the positive lens and negative non-lens share the exact same foreground elliptical galaxy parameters—the only difference is the presence of the lensed background arc. That stops the ResNet from taking shortcuts like classifying brighter or bigger foreground galaxies as lenses. We generated 1,800 disjoint pairs—1,260 for training, 270 for validation, and 270 held-out test pairs, or 540 images per test variant. In Step 9, keeping those 270 test pairs fixed across all 13 severity variants lets us run paired bootstrap tests where scene difficulty cancels out."
  },
  {
    id: "Q09",
    difficulty: "standard",
    persona: "generalist",
    role: "luis",
    topic: "Key Scientific Findings",
    question_text: "Summarize your main conclusions in 45 seconds: does domain randomization solve strong-lens detection?",
    follow_up_prompt: "So if full randomization works well in simulation but fails on real HSC cutouts, what is the practical takeaway for survey teams?",
    required_concepts: [
      { label: "Yes on controlled synthetic stress (especially contrast & noise)", patterns: ["synthetic", "contrast", "noise", "rescue", "recover", "robust"] },
      { label: "No on real HSC cutouts (large sim-to-real gap persists)", patterns: ["real", "hsc", "domain gap", "reality gap", "does not solve", "low recall"] },
      { label: "Domain randomization can raise false positives on real lookalikes", patterns: ["false positive", "fpr", "increase", "spiral", "ordinary"] },
    ],
    quantitative_anchors: [
      { label: "Contrast high: 0.0% (fixed) vs. 98.8% (full randomization)", display: "0.0% vs. 98.8% on contrast_high", patterns: ["0.0", "0%", "98.8"] },
      { label: "Real HSC recall 3.8%–9.2%; full-rand FPR 9.2% vs. 1.8% fixed", display: "3.8%–9.2% real recall; 9.2% vs. 1.8% FPR", patterns: ["3.8", "9.2", "6.3", "1.8"] },
    ],
    required_caveats: [
      { label: "Real-HSC evaluation is exploratory/incomplete (18 uncovered offsets)", patterns: ["exploratory", "incomplete", "18", "uncovered"] },
    ],
    anti_patterns: [],
    model_answer: "Domain randomization is necessary for physical robustness, but not sufficient for real-sky deployment. In controlled synthetic stress tests, full randomization completely rescues high-contrast failures—lifting recall from 0% to 98.8%—and keeps noise-stress false positives down at 0.4% compared to 11.6% without noise randomization. However, on our exploratory real HSC sample of 105 lenses and 166 negatives (with 18 planned random-galaxy coordinates outside HSC-I coverage), recall stays low across all models at 3.8% to 9.2%, and full randomization increases real-negative FPR from 1.8% to 9.2%. So realistic observing randomization must be paired with real-morphology modeling or domain adaptation."
  },
  {
    id: "Q10",
    difficulty: "standard",
    persona: "ml_cv",
    role: "ishaan",
    topic: "Training Conditions & Ablations",
    question_text: "Why did you train five separate conditions across three random seeds instead of just comparing 'fixed' against 'full randomization'?",
    follow_up_prompt: "Which single randomization factor contributed the most to arc recall, and which contributed most to false-alarm control?",
    required_concepts: [
      { label: "Leave-one-out ablations isolate each physical ingredient", patterns: ["ablation", "leave-one-out", "leave one out", "isolate", "which factor", "ingredient", "without"] },
      { label: "Multiple seeds test training stability vs. lucky runs", patterns: ["seed", "reproducib", "variance", "stability", "lucky", "deviation"] },
      { label: "Contrast drives recall; noise controls FPR", patterns: ["contrast", "recall", "noise", "fpr", "false positive"] },
    ],
    quantitative_anchors: [
      { label: "5 conditions × 3 seeds (11, 22, 33) = 15 checkpoints", display: "5 × 3 = 15 runs (seeds 11, 22, 33)", patterns: ["15", "11", "22", "33", "5 condition"] },
      { label: "Without contrast drops to 22.5% recall at contrast_high", display: "22.5% recall without contrast", patterns: ["22.5", "0.225"] },
    ],
    required_caveats: [
      { label: "Ablations hold architecture, optimizer, and epochs identical", patterns: ["identical", "frozen", "same architecture", "same training", "one at a time", "causal"] },
    ],
    anti_patterns: [],
    model_answer: "Comparing only fixed versus full randomization tells you that randomization helps, not which physics knob actually matters. By running leave-one-out ablations—removing blur, noise, or contrast randomization one at a time across seeds 11, 22, and 33 for 15 total models—we isolated causal contributions. Removing contrast randomization caused high-contrast recall to drop from 98.8% down to 22.5%, while removing noise randomization caused noise-stress false positives to jump to 11.6% with huge seed-to-seed variance of plus or minus 13.4%. Multiple seeds exposed that instability, which a single run could easily hide."
  },
  {
    id: "Q11",
    difficulty: "standard",
    persona: "astrophysics",
    role: "ishaan",
    topic: "Lenstronomy Lens Model",
    question_text: "How did your simulator generate the underlying gravitational lens images before blur and noise were added?",
    follow_up_prompt: "What physical simplifications did you make in the lens mass and light profiles, and how might those affect real HSC scores?",
    required_concepts: [
      { label: "Uses Lenstronomy with SIS lens mass and Sérsic light profiles", patterns: ["lenstronomy", "sis", "singular isothermal", "sersic", "sérsic", "elliptical"] },
      { label: "Renders noiseless foreground + lensed background arc in DN/pixel", patterns: ["foreground", "arc", "lensed source", "noiseless", "dn"] },
      { label: "Real galaxies have richer structure (clumps, dust, neighbors)", patterns: ["simple", "smooth", "clump", "spiral", "real galaxy", "domain gap"] },
    ],
    quantitative_anchors: [
      { label: "96×96 pixel grid at 0.168 arcsec/pixel", display: "96×96 px at 0.168\"/px", patterns: ["96", "0.168"] },
      { label: "Matched twin pairs share exact foreground light", display: "Exact shared foreground per pair", patterns: ["pair", "twin", "same foreground"] },
    ],
    required_caveats: [
      { label: "Smooth analytic SIS + Sérsic scenes underrepresent real galaxy complexity", patterns: ["smooth", "simple", "analytic", "gap", "complexity", "sie"] },
    ],
    anti_patterns: [],
    model_answer: "Before observational effects, Step 4A uses the astrophysics package Lenstronomy to render clean 96-by-96 images at HSC's 0.168 arcseconds per pixel scale. Each lens combines a Singular Isothermal Sphere mass profile with an elliptical Sérsic foreground galaxy and an elliptical Sérsic background source bent into arcs. Non-lens twins render that exact foreground Sérsic galaxy alone. While clean analytic profiles give exact ground truth and pixel-level flux control, real galaxies contain dust lanes, star-forming clumps, neighbors, and spiral arms—which is a primary driver of our synthetic-to-real gap."
  },
  {
    id: "Q12",
    difficulty: "standard",
    persona: "rigor",
    role: "advaith",
    topic: "Zero Leakage & Audit Discipline",
    question_text: "How can I trust that none of the real HSC test lenses accidentally appeared in your calibration or development pool?",
    follow_up_prompt: "Why wasn't just checking filenames enough when you audited Batch 2 negatives?",
    required_concepts: [
      { label: "Verified sky coordinates (RA/Dec via WCS) across splits", patterns: ["wcs", "coordinate", "ra", "dec", "sky", "position", "arcsec"] },
      { label: "Zero overlap between 105 test lenses and 45 dev lenses", patterns: ["zero overlap", "no overlap", "0 overlap", "leakage", "disjoint"] },
      { label: "Deduplicated development cutouts found in Batch 2", patterns: ["dedup", "duplicate", "batch 2", "excluded"] },
    ],
    quantitative_anchors: [
      { label: "105 test lenses vs. 45 development lenses (0 overlap)", display: "105 test vs. 45 dev lenses (0 overlap)", patterns: ["105", "45", "zero", "0"] },
      { label: "43 duplicate development cutouts excluded from Batch 2", display: "43 dev duplicates excluded (< 5\" WCS match)", patterns: ["43", "5 arcsec", "5\""] },
    ],
    required_caveats: [
      { label: "18 test offsets and 8 dev cutouts lack HSC-I pdr3_wide footprint coverage", patterns: ["18", "uncovered", "8 dev", "incomplete", "coverage"] },
    ],
    anti_patterns: [],
    model_answer: "We did not trust filenames or folder labels alone. In Step 9 Phase 3, we computed each FITS cutout's exact sky center using its astropy WCS header rather than raw CRVAL keywords, and cross-matched all workbooks within 5 arcseconds. That verified zero coordinate overlap between the 105 Grade A test lenses and the 45 development lenses. We also excluded 43 duplicate development cutouts sitting inside Batch 2, leaving 166 unique non-development test negatives and confirming all 18 remaining test offsets plus 8 dev cutouts fall outside HSC-I footprint coverage."
  },

  // ================= HARD (SPECIAL AWARD / CATEGORY LEAD) — 12 QUESTIONS =================
  {
    id: "Q13",
    difficulty: "hard",
    persona: "ml_cv",
    role: "luis",
    topic: "Threshold Selection & Transfer Failure",
    question_text: "On contrast_high, your fixed ResNet-18 gets 0.0% recall yet scores 0.960 ROC AUC. Explain mathematically what happened.",
    follow_up_prompt: "If ROC AUC is still 0.960, couldn't you simply tune the threshold on the test set to fix it?",
    required_concepts: [
      { label: "ROC AUC measures ranking order across all cutoffs", patterns: ["rank", "order", "threshold-free", "all threshold", "separate", "higher score"] },
      { label: "Recall uses the frozen validation-selected probability cutoff", patterns: ["frozen", "validation", "cutoff", "threshold", "operating point", "shift"] },
      { label: "Faint arcs shift lens probabilities below the strict cutoff", patterns: ["shift", "drop", "below", "confidence", "probability", "logit", "0.99"] },
    ],
    quantitative_anchors: [
      { label: "Fixed thresholds sit at ~0.997–0.999", display: "Fixed threshold ~0.997–0.999", patterns: ["0.997", "0.998", "0.999", "99.7"] },
      { label: "Fixed contrast_high: 0.000 Recall vs. 0.960 ROC AUC (0.975 AP)", display: "0.000 Recall, 0.960 ROC AUC, 0.975 AP", patterns: ["0.96", "0.963", "0.975", "0.000", "0%"] },
    ],
    required_caveats: [
      { label: "Tuning thresholds on test labels would cause severe data leakage", patterns: ["leak", "leakage", "never", "validation only", "cannot tune on test", "cheating"] },
    ],
    anti_patterns: [
      { label: "Never claim the model lost ranking ability completely or say test tuning is valid", patterns: ["tune on test", "adjust on the test set", "random guessing"] },
    ],
    model_answer: "That gap exposes a classic threshold-transfer failure rather than total feature blindness. On clean validation data, fixed models separate lenses so sharply that the validation rule—maximizing recall at 5% or lower validation FPR—locks an extreme threshold around 0.997 to 0.999. When contrast doubles to 2.0x in test, the arcs become fainter, shifting the model's raw output probabilities downward below 0.997. Because lenses still receive higher scores than their non-lens twins, ranking stays strong at 0.960 ROC AUC, yet every single lens misses the rigid operating cutoff, dropping recall to 0.0%. And tuning the threshold on test labels would leak test ground truth."
  },
  {
    id: "Q14",
    difficulty: "hard",
    persona: "rigor",
    role: "advaith",
    topic: "Matched-FPR Fallacy",
    question_text: "Your full_randomization model achieved higher recall than fixed on real HSC cutouts (6.3% vs. 3.8%). Does that prove randomization improves real-lens detection?",
    follow_up_prompt: "Why do you refuse to call those recall comparisons 'matched-FPR' in your Step 9 report?",
    required_concepts: [
      { label: "Empirical FPR also jumped dramatically (~5× higher)", patterns: ["fpr", "false positive", "jump", "increase", "higher", "9.2", "trade-off", "tradeoff"] },
      { label: "Cannot compare recall at unequal operating false-positive rates", patterns: ["matched-fpr", "matched fpr", "unequal", "same fpr", "not matched", "lenient"] },
      { label: "Mean paired ΔRecall is small (+0.025) and seed 33 hits 0.000", patterns: ["borderline", "not significant", "0.025", "bootstrap", "zero", "marginal", "seed 33"] },
    ],
    quantitative_anchors: [
      { label: "Real HSC full_rand vs. fixed: Recall 6.3% vs. 3.8%, FPR 9.2% vs. 1.8%", display: "Recall 6.3% vs. 3.8%; FPR 9.2% vs. 1.8%", patterns: ["6.3", "3.8", "9.2", "1.8"] },
      { label: "Mean paired ΔRecall = +0.025, mean ΔFPR = +0.074 (seed-11 ΔFPR +0.042 [+0.006, +0.084])", display: "Mean ΔRec +0.025, ΔFPR +0.074", patterns: ["0.025", "0.074", "0.042", "0.084"] },
    ],
    required_caveats: [
      { label: "Evaluated at frozen validation thresholds; 18 uncovered offsets remain", patterns: ["frozen", "18", "uncovered", "incomplete", "exploratory"] },
    ],
    anti_patterns: [
      { label: "Must not claim full_randomization clearly won on real HSC or matched FPR", patterns: ["matched fpr", "proved it works on real", "significant recall gain on real"] },
    ],
    model_answer: "No—claiming a real-lens win from recall alone would be misleading because empirical false-positive rates were not matched. On our exploratory 271-cutout HSC set (with 18 uncovered random-galaxy offsets remaining), full randomization lifted recall from 3.8% to 6.3%—a mean paired delta of +0.025, with seed 33 showing 0.000 difference—while driving false positives five times higher, from 1.8% to 9.2% (mean ΔFPR = +0.074; seed 11 ΔFPR = +0.042 [0.006, 0.084]). Because frozen validation thresholds yield very different realized test FPRs, we report recall and FPR jointly and flag them as non-matched-FPR."
  },
  {
    id: "Q15",
    difficulty: "hard",
    persona: "rigor",
    role: "advaith",
    topic: "Wilson Intervals & Paired Bootstrap",
    question_text: "Why did you compute both Wilson 95% confidence intervals and 10,000-iteration paired bootstrap intervals in Step 9?",
    follow_up_prompt: "What advantage does pairing on scene_id give you over running an unpaired two-sample test?",
    required_concepts: [
      { label: "Wilson CIs handle single proportions accurately near 0% or 100%", patterns: ["wilson", "proportion", "near zero", "boundary", "0%", "100%", "normal approximation"] },
      { label: "Paired bootstrap quantifies uncertainty on model/severity differences", patterns: ["bootstrap", "difference", "delta", "10,000", "10000", "non-parametric", "resample"] },
      { label: "Pairing on scene_id cancels shared scene difficulty variance", patterns: ["scene_id", "same scene", "pair", "cancel", "difficulty", "tighter"] },
    ],
    quantitative_anchors: [
      { label: "270 test pairs: 0/270 Wilson CI reaches 1.4%", display: "0/270 Wilson 95% CI: [0.000, 0.014]", patterns: ["0.014", "1.4", "270"] },
      { label: "10,000 bootstrap iterations (1,000 for AUC/AP)", display: "10,000 iterations (1,000 AUC/AP)", patterns: ["10,000", "10000", "1,000", "1000"] },
    ],
    required_caveats: [
      { label: "Bootstrap resamples images within a fixed sample; 18 uncovered offsets remain", patterns: ["finite sample", "270", "18", "uncovered", "exploratory"] },
    ],
    anti_patterns: [],
    model_answer: "They answer two complementary questions. Standard Wald intervals break down near 0% or 100%, so we use two-sided Wilson 95% intervals for individual Recall and FPR rates—for example, 0 false positives out of 270 negatives still carries an upper bound of 1.4%. To compare two conditions or severity levels on deltas like Recall, FPR, ROC AUC, and AP, we use 10,000-iteration paired bootstrap resampling over matched scene_ids and object_ids. Pairing is key because both models evaluate the exact same scenes, canceling out galaxy-to-galaxy difficulty and producing tight confidence intervals without normality assumptions."
  },
  {
    id: "Q16",
    difficulty: "hard",
    persona: "astrophysics",
    role: "ishaan",
    topic: "Controlled Sweep Design",
    question_text: "How did you select the 8 intermediate severity levels in Step 9A without disturbing your existing Step 8 baseline variants?",
    follow_up_prompt: "Why was it important to hold the other two distortions fixed at reference during each one-dimensional sweep?",
    required_concepts: [
      { label: "Reused Step 8 reference + extreme variants untouched", patterns: ["reuse", "step 8", "untouched", "reference", "stress", "not overwrite"] },
      { label: "Added 3 intermediate blur/noise quantiles + 2 log-spaced contrast steps", patterns: ["q10", "q30", "q70", "quantile", "log", "0.707", "1.414", "5-point", "five"] },
      { label: "One-factor-at-a-time isolation using exact 270 test scene seeds", patterns: ["one at a time", "hold", "reference", "seed", "270", "deterministic"] },
    ],
    quantitative_anchors: [
      { label: "8 new variants × 540 images = 4,320 images (120 prediction CSVs)", display: "8 variants × 540 = 4,320 images (120 CSVs)", patterns: ["4,320", "4320", "540", "120", "8 variant"] },
      { label: "Blur q10/30/70 (0.942/0.992/1.095\") & Noise q10/30/70 (0.052/0.058/0.069)", display: "0.942/0.992/1.095\"; 0.052/0.058/0.069 DN/px", patterns: ["0.942", "0.992", "1.095", "0.052", "0.058", "0.069", "0.707", "1.414"] },
    ],
    required_caveats: [
      { label: "Contrast sweep remains exploratory; no test retraining or threshold shifts", patterns: ["exploratory", "frozen", "no retrain"] },
    ],
    anti_patterns: [],
    model_answer: "Step 8 already scored the 5 endpoints: reference, blur_stress, noise_stress, contrast_low, and contrast_high. In Step 9A, we left all Step 8 files untouched and generated only the 8 missing intermediate levels across the exact same 270 held-out test pairs—4,320 images total. For blur and noise, we matched measured HSC PSF kernels and noise records closest to the 10th, 30th, and 70th percentiles while holding the other effects at reference. For contrast, we added 0.707x and 1.414x to form a 5-point log-spaced exploratory sweep, and verified bit-for-bit scene alignment before scoring all 15 frozen models."
  },
  {
    id: "Q17",
    difficulty: "hard",
    persona: "ml_cv",
    role: "advaith",
    topic: "Validation ≤ 5% FPR Cutoff Rule",
    question_text: "Walk through Step 7B's threshold selection rule: why pick highest recall at ≤ 5% validation FPR, and what resolution limit does 270 negatives impose?",
    follow_up_prompt: "Is 5% FPR actually acceptable for a real wide-field sky survey search?",
    required_concepts: [
      { label: "Selects max validation recall among thresholds with val FPR ≤ 5%", patterns: ["5%", "0.05", "validation", "recall", "tie", "stricter"] },
      { label: "Discretization limit: 1 false positive out of 270 ≈ 0.37 percentage points", patterns: ["270", "0.37", "13", "14", "resolution", "discrete", "small"] },
      { label: "5% is a provisional simulation check, NOT a real-survey operating target", patterns: ["not acceptable", "real survey", "provisional", "too high", "survey search"] },
    ],
    quantitative_anchors: [
      { label: "270 validation negatives (1/270 = 0.37%; 5% ≈ 13–14 FPs)", display: "270 val negs → 0.37% step, ~13–14 FPs", patterns: ["270", "0.37", "13", "14"] },
      { label: "Validation FPR ≤ 5%", display: "≤ 5% validation FPR", patterns: ["5%", "0.05"] },
    ],
    required_caveats: [
      { label: "Real lens searches require much lower FPR (< 0.1%–1%) due to class rarity", patterns: ["rarity", "real survey", "lower", "false alarm", "thousands"] },
    ],
    anti_patterns: [
      { label: "Never claim 5% FPR is good enough for a real HSC/LSST search", patterns: ["5% is good for real", "ready for lsst at 5%"] },
    ],
    model_answer: "In Step 7B, after freezing the checkpoint with the lowest validation cross-entropy, we sweep empirical thresholds on validation scores only and pick the cutoff maximizing validation recall subject to validation FPR at or below 5%, breaking ties toward the stricter threshold. With 270 validation negatives, 5% allows up to 13 or 14 false positives with a discrete step of about 0.37 percentage points per galaxy. That gives a clean, standardized benchmark for comparing our 15 training conditions, but we explicitly state in our protocol that 5% is far too high for an actual survey search where lenses are outnumbered thousands to one."
  },
  {
    id: "Q18",
    difficulty: "hard",
    persona: "ml_cv",
    role: "ishaan",
    topic: "Non-Monotonic Contrast Response",
    question_text: "Look closely at your 5-point contrast sweep: how early does the fixed model start failing, and what happens to FPR at low contrast?",
    follow_up_prompt: "Why does lowering foreground brightness (0.5×) actually push false positives slightly upward in randomized models?",
    required_concepts: [
      { label: "Fixed recall already drops sharply by 1.414× before hitting 0% at 2.0×", patterns: ["1.414", "58.9", "0.589", "gradual", "cliff", "early"] },
      { label: "Without contrast randomization holds 90.7% at 1.414× then crashes to 22.5% at 2.0×", patterns: ["90.7", "22.5", "without contrast", "blur", "noise"] },
      { label: "At contrast_low (0.5×), randomized models see modest FPR increase", patterns: ["contrast_low", "0.5", "3.1", "4.1", "fpr", "dimmer", "threshold"] },
    ],
    quantitative_anchors: [
      { label: "Fixed at 1.414× = 58.9% recall; 2.0× = 0.0% recall", display: "Fixed: 58.9% (1.414×) → 0.0% (2.0×)", patterns: ["58.9", "0.589", "0.0", "0%"] },
      { label: "Contrast_low FPR: 3.1% (full_rand) & 4.1% (without_contrast) vs. 0.6% (fixed)", display: "Low-contrast FPR: 3.1% / 4.1% vs. 0.6%", patterns: ["3.1", "4.1", "0.6"] },
    ],
    required_caveats: [
      { label: "Contrast scaling alters foreground flux relative to arc on an exploratory range", patterns: ["exploratory", "uncalibrated", "not measured", "lower operating thresholds"] },
    ],
    anti_patterns: [],
    model_answer: "Our exploratory 5-point sweep reveals the exact onset of the contrast cliff. Fixed models keep 99.3% to 99.4% recall up to reference 1.0x, then plunge to 58.9% at 1.414x and 0.0% at 2.0x. Interestingly, without_contrast_randomization holds up at 90.7% at 1.414x—likely helped indirectly by noise and blur variation—before crashing to 22.5% at 2.0x, whereas full randomization maintains 99.9% and 98.8%. Conversely, when foreground galaxies become dimmer at 0.5x, randomized models show slightly higher test FPR—3.1% for full randomization and 4.1% without contrast—reflecting lower operating thresholds compared to fixed's 0.6% FPR."
  },
  {
    id: "Q19",
    difficulty: "hard",
    persona: "astrophysics",
    role: "luis",
    topic: "HSC Filter Split (i vs i2)",
    question_text: "Subaru HSC changed its i-band filter from 'i' to 'i2' during the survey. Did your exploratory real-HSC recall differ between i and i2?",
    follow_up_prompt: "Why might pooling i and i2 filters together still complicate a final survey conclusion?",
    required_concepts: [
      { label: "Tracked i vs. i2 filters separately in Step 9 metrics", patterns: ["i2", "filter", "band", "separate", "subgroup", "pool"] },
      { label: "Slightly higher recall in i-band under randomized models (~6.8%–12.2% vs ~5.4%–6.5%)", patterns: ["higher", "difference", "small sample", "105", "49", "56"] },
      { label: "Different transmission curves / throughputs / epochs between i and i2", patterns: ["transmission", "throughput", "color", "psf", "depth", "sed", "filter-matched", "systematic"] },
    ],
    quantitative_anchors: [
      { label: "49 i-band lenses and 56 i2-band lenses (105 total)", display: "49 i-band + 56 i2-band = 105 lenses", patterns: ["49", "56", "105"] },
      { label: "Full-rand recall: 6.8% (i) vs. 6.0% (i2); Fixed: 3.4% (i) vs. 4.2% (i2)", display: "Full-rand: 6.8% (i) vs 6.0% (i2)", patterns: ["6.8", "6.0", "5.95", "3.4", "4.2"] },
    ],
    required_caveats: [
      { label: "Overall recall is tiny in both filters; sample sizes per filter are small and negatives are incomplete", patterns: ["small", "incomplete", "exploratory", "both low", "domain gap", "single digits", "reality gap"] },
    ],
    anti_patterns: [],
    model_answer: "We checked filter tags directly from FITS headers and split the 105 test Grade A lenses into 49 i-band and 56 i2-band cutouts. Across randomized models, recall was slightly higher in i-band—for instance, 6.8% versus 6.0% for full randomization and 12.2% versus 6.5% without noise randomization—whereas fixed scored 3.4% in i and 4.2% in i2. The key takeaway is that detection collapses to single digits in both filters, so filter differences do not explain the reality gap, though pooling i and i2 filters without filter-matched simulations remains a minor systematic we track."
  },
  {
    id: "Q20",
    difficulty: "hard",
    persona: "rigor",
    role: "luis",
    topic: "Real-HSC Hard Negative Subtypes",
    question_text: "Breaking down your 166 available real-HSC negatives, which subtypes fooled your domain-randomized models most—and did anything surprise you?",
    follow_up_prompt: "Why do you think without_contrast_randomization jumped all the way to 42% FPR on spirals and 35.1% overall?",
    required_concepts: [
      { label: "Full randomization raised FPR across every subtype (ordinary 13.6%, spiral 12.3%, random 8.9%, merger 7.7%, ring 3.8%)", patterns: ["ordinary", "spiral", "ring", "merger", "random", "13.6", "12.3", "8.9", "7.7", "3.8"] },
      { label: "Unexpectedly, ordinary & random galaxies had higher FPR than hard rings for full randomization", patterns: ["ordinary", "random", "ring", "surprise", "unexpected", "higher"] },
      { label: "Ablations lacking noise or contrast spiked to ~31%–35% FPR across subtypes", patterns: ["31.1", "35.1", "42", "ablation", "threshold", "boundary"] },
    ],
    quantitative_anchors: [
      { label: "Full rand FPRs: 13.6% ordinary, 12.3% spiral, 8.9% random, 7.7% merger, 3.8% ring", display: "13.6% ord / 12.3% spiral / 8.9% rand / 7.7% merger / 3.8% ring", patterns: ["13.6", "12.3", "8.9", "7.7", "3.8"] },
      { label: "Without-contrast FPR: 35.1% overall (42.0% spirals)", display: "Without-contrast: 35.1% overall (42.0% spiral)", patterns: ["35.1", "42", "42.0"] },
    ],
    required_caveats: [
      { label: "18 random-galaxy offsets fall outside HSC-I footprint coverage", patterns: ["18", "uncovered", "footprint", "exploratory", "incomplete"] },
    ],
    anti_patterns: [],
    model_answer: "In our exploratory 166-negative HSC audit, full randomization raised FPR across every category relative to fixed: ordinary galaxies jumped from 6.2% to 13.6%, spirals from 1.2% to 12.3%, random galaxies from 1.7% to 8.9%, mergers from 0.0% to 7.7%, and rings from 0.0% to 3.8%. Surprisingly, ordinary and random real galaxies triggered far more false alarms than hard rings—showing unmodeled cores, neighbors, and real sky structure look unfamiliar even without ring arcs. Meanwhile, ablating noise or contrast drove real-HSC FPR up to 31.1% and 35.1% (42.0% on spirals), with 18 uncovered random offsets still excluded as exploratory."
  },
  {
    id: "Q21",
    difficulty: "hard",
    persona: "ml_cv",
    role: "advaith",
    topic: "End-to-End Integrity & Provenance",
    question_text: "With 15 training runs and 13 test variants, how did you verify in Step 7C and Step 9 Phase 1 that your pipelines weren't silently corrupted?",
    follow_up_prompt: "What happened in Step 8 when an initial run was interrupted, and how did you handle it?",
    required_concepts: [
      { label: "Automated preflight checks (shapes, finiteness, disjoint pair_ids, SHA-256 hashes)", patterns: ["sha-256", "sha256", "hash", "finite", "disjoint", "preflight", "check", "provenance"] },
      { label: "Phase 1 verified all 15 checkpoints, thresholds, and train stats before Step 9", patterns: ["phase 1", "preflight", "15", "metrics.json", "run_register", "threshold"] },
      { label: "Preserved interrupted seed-33 run separately and reran cleanly from scratch", patterns: ["interrupt", "seed 33", "seed33", "rerun", "scratch", "without_noise"] },
    ],
    quantitative_anchors: [
      { label: "45 Step 6 NPZ shards + 24 Step 9 NPZ shards checked", display: "45 Step 6 + 24 Step 9 NPZ shards", patterns: ["45", "24", "135", "162.6"] },
      { label: "Zero pixel difference verified against Step 8 reference scenes", display: "0.0 max diff vs. reference baseline", patterns: ["0.0", "bit", "exact"] },
    ],
    required_caveats: [
      { label: "Worktree was dirty at Step 8 run start; exact commit/SHA retained in metadata", patterns: ["dirty", "commit", "metadata", "provisional", "quarantined", "checksum"] },
    ],
    anti_patterns: [],
    model_answer: "Step 7C runs strict preflight validation before training: checking shard integrity, finite pixels, exact 1x96x96 shapes, class balance, disjoint pair IDs across splits, and recording SHA-256 checksums for all 45 Step 6 NPZ shards. In Step 8, when an initial seed-33 without-noise run was interrupted early, we quarantined it in an interrupted_attempts folder and reran it cleanly from scratch. For Step 9, Phase 1 verified all 15 checkpoints, frozen thresholds, and train-only normalization stats in preflight_15runs_audit.csv, while Phase 2 confirmed all 4,320 generated sweep images were finite and matched baseline reference pixels exactly."
  },
  {
    id: "Q22",
    difficulty: "hard",
    persona: "astrophysics",
    role: "ishaan",
    topic: "Seeing Definitions (PSF Picker vs Wide Median)",
    question_text: "HSC Wide reports a median i-band seeing around 0.6 arcseconds, yet your PSF sample spans 0.81″ to 1.33″ with reference at 1.049″. Why the discrepancy?",
    follow_up_prompt: "How do you estimate FWHM from your PSF Picker cutouts, and why did you match PSFs by RA/Dec instead of Picker file numbers?",
    required_concepts: [
      { label: "Development cutout sample skews broader + unweighted second-moment FWHM inflates estimate", patterns: ["second moment", "second-moment", "unweighted", "skew", "development", "sample", "0.6"] },
      { label: "Matched PSF files to manifest rows by RA/Dec coordinates", patterns: ["ra", "dec", "coordinate", "filename", "shift", "missing"] },
      { label: "107 measured PSF kernels for 115 available cutouts", patterns: ["107", "115", "missing", "with replacement"] },
    ],
    quantitative_anchors: [
      { label: "0.81″–1.33″ FWHM across 107 PSF kernels (reference 1.049″)", display: "0.81″–1.33″ (ref 1.049″), 107 PSFs", patterns: ["0.81", "1.33", "1.049", "107", "0.6"] },
    ],
    required_caveats: [
      { label: "Development pool isn't a random HSC sky sample; 8 cutouts lacked PSF files", patterns: ["not random", "development pool", "8", "107", "115"] },
    ],
    anti_patterns: [],
    model_answer: "There are two physical reasons. First, HSC's 0.6-arcsecond figure is the survey-wide median PSF FWHM using optimal Gaussian-weighted fits across all HSC Wide fields, whereas our 107 measured PSF kernels come from a selected development cutout pool and our Step 5A estimator measures unweighted second moments—which naturally produce larger FWHM values spanning 0.81 to 1.33 arcseconds with reference at 1.049 arcseconds. Second, in Step 5A we matched PSF Picker files using RA and Dec in filenames rather than Picker sequence numbers because missing requests shift numbering—leaving 107 valid PSFs matched cleanly to our 115 development cutouts."
  },
  {
    id: "Q23",
    difficulty: "hard",
    persona: "generalist",
    role: "luis",
    topic: "Noise-Randomization Seed Instability",
    question_text: "Why did without_noise_randomization perform great on synthetic recall (100%) yet vary wildly in FPR across seeds (1.1%, 7.0%, and 26.7%) under noise stress?",
    follow_up_prompt: "What does that huge seed-to-seed spread teach us about evaluating deep-learning lens finders with only one random seed?",
    required_concepts: [
      { label: "Model never learned noise invariance, so decision boundary sits near noise floor", patterns: ["never saw", "invariance", "memoriz", "fixed noise", "threshold", "boundary"] },
      { label: "Different random initializations pick brittle features sensitive to elevated noise", patterns: ["seed", "initialization", "brittle", "fragile", "variance", "clump"] },
      { label: "Single-seed studies miss severe instability risks", patterns: ["single seed", "multi-seed", "three seed", "reproducib", "miss"] },
    ],
    quantitative_anchors: [
      { label: "Without-noise FPR under noise_stress: 1.1% (seed 22), 7.0% (seed 33), 26.7% (seed 11)", display: "FPR: 1.1% / 7.0% / 26.7% (Mean 11.6% ± 13.4%)", patterns: ["1.1", "7.0", "26.7", "11.6", "13.4"] },
      { label: "Full randomization: 0.4% ± 0.4% FPR", display: "Full randomization: 0.4% ± 0.4%", patterns: ["0.4", "0.004"] },
    ],
    required_caveats: [
      { label: "Empirical FPR differences mean recall cannot be compared at matched FPR", patterns: ["matched", "threshold", "frozen"] },
    ],
    anti_patterns: [],
    model_answer: "Because without_noise_randomization saw only one constant noise level during training, its convolutional filters never had to ignore correlated background grain. At a frozen validation threshold, when test sky noise increases to 0.092 DN per pixel, different random initializations react unpredictably: seed 22 happens to stay at 1.1% FPR, seed 33 rises to 7.0%, and seed 11 explodes to 26.7% FPR—giving a mean of 11.6% with a massive 13.4% standard deviation, compared to 0.4% for full randomization. This proves why single-seed evaluations are dangerous—seed 22 alone would have completely disguised this failure mode."
  },
  {
    id: "Q24",
    difficulty: "hard",
    persona: "generalist",
    role: "advaith",
    topic: "Exploratory Status & Scientific Honesty",
    question_text: "Why did you label both your contrast sweep and your real-HSC test results as 'exploratory' instead of claiming final survey validation?",
    follow_up_prompt: "What concrete next steps would upgrade both components from 'exploratory' to 'locked final conclusions'?",
    required_concepts: [
      { label: "Contrast bounds [0.5, 2.0] weren't calibrated from real lens decompositions", patterns: ["contrast", "uncalibrated", "decompose", "separate", "0.5", "2.0"] },
      { label: "Real-HSC negative sample is incomplete (18 uncovered spatial offsets out of 184)", patterns: ["18", "uncovered", "166", "184", "incomplete", "coverage"] },
      { label: "Scientific honesty prevents overclaiming beyond verified evidence", patterns: ["honest", "overclaim", "caveat", "transparent", "pending"] },
    ],
    quantitative_anchors: [
      { label: "105 test lenses vs. 166/184 test negatives (18 uncovered offsets)", display: "105 lenses; 166/184 negatives (18 uncovered)", patterns: ["105", "166", "184", "18"] },
      { label: "Exploratory contrast bounds: [0.5, 2.0]", display: "Contrast [0.5, 2.0] flux ratio", patterns: ["0.5", "2.0"] },
    ],
    required_caveats: [
      { label: "Final survey claims require replacing uncovered offsets and calibrating foreground/arc priors", patterns: ["184", "calibrat", "locked", "replace", "coverage"] },
    ],
    anti_patterns: [],
    model_answer: "Scientific credibility requires reporting exactly what the data support and nothing more. First, our 0.5-to-2.0 foreground-to-arc flux ratio bounds are exploratory because we have not yet decomposed real HSC lenses into separate foreground and arc brightness priors. Second, on real HSC cutouts, we recovered all 105 test lenses and 166 of 184 planned negatives, while proving the remaining 18 random-galaxy spatial offsets have no HSC-I pdr3_wide footprint coverage on the archive server. Replacing those 18 uncovered coordinates and calibrating contrast priors are required before locking final survey conclusions."
  },

  // ================= ADVERSARIAL (GRAND AWARD / FINALIST) — 12 QUESTIONS =================
  {
    id: "Q25",
    difficulty: "adversarial",
    persona: "ml_cv",
    role: "luis",
    topic: "Catastrophic Real-HSC Domain Gap (3.8%–9.2% Recall)",
    question_text: "Wait—your real-HSC recall is 3.8% to 9.2%, and ROC AUC is below 0.20 (0.092–0.175)! Doesn't an AUC below 0.50 mean your models actively score non-lenses HIGHER than real lenses?",
    follow_up_prompt: "Physically and statistically, why would a model trained on Lenstronomy scenes score real HSC non-lenses higher than real Grade A lenses?",
    required_concepts: [
      { label: "Yes—AUC < 0.50 shows inverted ranking on real HSC cutouts", patterns: ["invert", "below 0.5", "higher", "non-lens", "0.09", "0.12", "0.17", "admit"] },
      { label: "Complex real galaxy morphologies (bright cores, dust, neighbors, spirals) trigger out-of-distribution scores", patterns: ["out-of-distribution", "out of distribution", "ood", "morphology", "neighbor", "spiral", "core", "calibration"] },
      { label: "Synthetic SIS+Sérsic lacks real sky complexity, background sources, and cutout normalization match", patterns: ["sersic", "sis", "synthetic", "domain gap", "background", "normalization", "mean", "std"] },
    ],
    quantitative_anchors: [
      { label: "Real HSC overall recall 3.8%–9.2%, AUC 0.092–0.175, AP 0.266–0.327", display: "Recall 3.8–9.2%, AUC 0.092–0.175, AP 0.266–0.327", patterns: ["3.8", "9.2", "0.092", "0.123", "0.175", "0.266", "0.327"] },
      { label: "Real HSC sample: 105 lenses + 166 available negatives", display: "N=271 (105 lenses + 166 negatives)", patterns: ["105", "166", "271"] },
    ],
    required_caveats: [
      { label: "Proves pure synthetic training cannot generalize directly; exploratory N=271 incomplete negative set", patterns: ["exploratory", "incomplete", "18", "adaptation", "fine-tun", "cannot"] },
    ],
    anti_patterns: [
      { label: "Do not deny that AUC < 0.50 indicates inverted real-HSC ranking", patterns: ["auc is good on real", "high auc on hsc"] },
    ],
    model_answer: "Yes, you read that right, and it is one of the project's most important negative findings. On our exploratory 271-cutout real HSC sample (105 lenses plus 166 negatives, with 18 random offsets uncovered), recall sits at 3.8% to 9.2%, ROC AUC sits at 0.092 to 0.175, and AP sits at 0.266 to 0.327—meaning purely synthetic models rank real non-lenses higher than real Grade A lenses! Every synthetic scene has a smooth single Sérsic galaxy in empty sky, whereas real HSC cutouts contain unmodeled cores, neighbors, and brightness scales that push real non-lenses out-of-distribution. It proves pure physics randomization isn't enough without real-galaxy morphology or domain adaptation."
  },
  {
    id: "Q26",
    difficulty: "adversarial",
    persona: "astrophysics",
    role: "luis",
    topic: "Unapplied FITS variance_scale Header",
    question_text: "In your Step 4B audit, you noted that HSC FITS headers include a variance_scale keyword around 1.15 that you deliberately did NOT multiply in. Isn't your simulated noise systematically underestimating real sky variance by 15%?",
    follow_up_prompt: "If you had applied variance_scale ≈ 1.15, how much would noise sigma change, and could that alter your conclusions?",
    required_concepts: [
      { label: "Noise sigma scales as sqrt(variance_scale) ≈ sqrt(1.15) ≈ 1.07 (about 7%)", patterns: ["square root", "sqrt", "7%", "1.07", "standard deviation", "sigma"] },
      { label: "Recorded in metadata intentionally rather than blindly multiplying", patterns: ["metadata", "record", "audit", "deliberate", "blindly", "as delivered"] },
      { label: "Also noted no separate source Poisson shot-noise term added due to missing effective gain", patterns: ["poisson", "gain", "unavailable", "shot noise", "delivered"] },
    ],
    quantitative_anchors: [
      { label: "variance_scale ≈ 1.13–1.19 (median ~1.155)", display: "variance_scale ~1.15 (1.13–1.19)", patterns: ["1.15", "1.13", "1.19", "1.155"] },
      { label: "Noise sweep spans 0.052 to 0.092 DN/px (+77% range)", display: "Noise sweep 0.052–0.092 DN/px", patterns: ["0.052", "0.092", "77", "7%"] },
    ],
    required_caveats: [
      { label: "Documented limitation in HSC development audit; variance_scale action logged explicitly", patterns: ["document", "audit", "limitation", "provisional"] },
    ],
    anti_patterns: [],
    model_answer: "We caught variance_scale—ranging from 1.13 to 1.19 with a median around 1.155—specifically in Step 4B and recorded it in outputs/hsc_development_audit.json rather than blindly multiplying it in, because the delivered HSC VARIANCE extension already captures empirical pixel variance and we lack effective gain decomposition to cleanly split source Poisson noise. Mathematically, missing a 1.15 variance scale shifts noise standard deviation by its square root—only about 7%—which is well inside our Step 9 noise sweep spanning 0.052 to 0.092 DN per pixel, where full randomization remained stable at 0.4% FPR. Still, we flag it transparently for calibration refinement."
  },
  {
    id: "Q27",
    difficulty: "adversarial",
    persona: "astrophysics",
    role: "ishaan",
    topic: "SIS vs. SIE Mass Profile Simplification",
    question_text: "Real elliptical lens galaxies are triaxial and produce quad lenses, yet your simulator uses a spherically symmetric SIS mass profile instead of an SIE. Doesn't that bias what arcs your ResNet expects to see?",
    follow_up_prompt: "How does an SIS mass profile affect arc morphology—like quads versus doubles or rings—and does it connect to your real-HSC recall drop?",
    required_concepts: [
      { label: "SIS is circularly symmetric in mass (zero mass ellipticity / shear)", patterns: ["symmetric", "circular", "ellipticity", "shear", "mass profile", "sis", "sie"] },
      { label: "Produces mainly Einstein rings and two-image doubles rather than realistic quads/cusps", patterns: ["quad", "four image", "double", "einstein ring", "cusp", "fold"] },
      { label: "Directly contributes to morphological sim-to-real gap on Grade A HSC lenses", patterns: ["domain gap", "morphology", "real", "grade a", "bias"] },
    ],
    quantitative_anchors: [
      { label: "Step 4A uses SIS mass + elliptical Sérsic light; real Grade A recall 3.8%–9.2%", display: "SIS mass + elliptical Sérsic; 3.8%–9.2% real recall", patterns: ["sis", "sersic", "3.8", "9.2", "105"] },
    ],
    required_caveats: [
      { label: "SIS was chosen as a simple diagnostic baseline; SIE + external shear is needed for survey fidelity", patterns: ["baseline", "sie", "external shear", "future", "diagnostic"] },
    ],
    anti_patterns: [],
    model_answer: "Yes—that is a genuine astrophysical limitation of our Step 4A baseline. Our simulator pairs an elliptical Sérsic foreground light profile with a Singular Isothermal Sphere mass profile, which is circularly symmetric in projected potential and lacks external shear. Unlike a Singular Isothermal Ellipsoid, an SIS lens cannot generate realistic quadrupole arcs, fold/cusp configurations, or asymmetric shear distortions common in real Subaru HSC Grade A lenses. Because we held the lens physics fixed across all conditions to isolate PSF, noise, and contrast effects cleanly, upgrading from SIS to SIE plus external shear and multi-component backgrounds is our top priority to close the real-HSC gap."
  },
  {
    id: "Q28",
    difficulty: "adversarial",
    persona: "ml_cv",
    role: "advaith",
    topic: "Global Mean/Std vs Cutout Brightness Scale",
    question_text: "Wait—you normalized pixels using a single global training mean and std per condition. Could brightness mismatches between simulated DN/pixel and real HSC DN/pixel explain why your models fail on real cutouts?",
    follow_up_prompt: "How would per-cutout z-score normalization or asinh stretching behave differently—and what physics would you accidentally erase if you used per-image normalization?",
    required_concepts: [
      { label: "Global train-only mean/std preserves absolute brightness scale but is vulnerable to sim/real flux offset", patterns: ["global", "preserve", "absolute", "scale", "offset", "brightness", "dn"] },
      { label: "Per-image normalization or asinh scaling can help domain transfer", patterns: ["per-image", "per cutout", "asinh", "stretch", "log", "robust"] },
      { label: "Per-image normalization erases absolute sky depth / brightness cues needed for noise/contrast diagnostics", patterns: ["erase", "destroy", "noise", "depth", "diagnostic", "contrast"] },
    ],
    quantitative_anchors: [
      { label: "Global train mean ~0.041–0.043 DN/px, std ~0.260–0.284 DN/px; zero point 27.0 mag/DN", display: "Train mean ~0.041–0.043, std ~0.260–0.284; ZP 27.0", patterns: ["0.041", "0.043", "0.26", "0.28", "27"] },
    ],
    required_caveats: [
      { label: "Global normalization was frozen in Step 7 to preserve physical DN units across test variants", patterns: ["frozen", "step 7", "physical", "unit"] },
    ],
    anti_patterns: [],
    model_answer: "That is a sharp hypothesis. In Step 7, we intentionally froze global training mean around 0.041 to 0.043 and std around 0.260 to 0.284 DN per pixel so every controlled variant stays in consistent physical DN units anchored to HSC's 27.0 mag/DN zero point. If we used per-cutout normalization, we would have erased absolute sky-depth and overall brightness differences we wanted to diagnose. However, on real HSC cutouts—which include bright nearby stars, massive host galaxies, and residual sky offsets—global linear normalization leaves extreme dynamic range shifts uncalibrated. Testing per-cutout asinh scaling alongside SIE simulations is an immediate next step."
  },
  {
    id: "Q29",
    difficulty: "adversarial",
    persona: "rigor",
    role: "advaith",
    topic: "18 Uncovered Offsets & Random-Galaxy FPR Check",
    question_text: "18 of your 184 planned real-HSC test negatives had zero HSC-I footprint coverage—plus 8 development coordinates! Even after downloading the other 60 random galaxies, how do we know your high real-HSC FPR isn't a composition artifact?",
    follow_up_prompt: "Did adding those 60 random galaxies pull full_randomization's FPR back down toward fixed's rate, or did the gap remain?",
    required_concepts: [
      { label: "18 random_spatial_offset coordinates fell outside HSC-I pdr3_wide footprint", patterns: ["18", "spatial", "outside", "footprint", "coverage", "pdr3_wide"] },
      { label: "Even on the 60 recovered random_galaxy cutouts alone, full_randomization still hit 8.9% FPR vs 1.7% fixed", patterns: ["60", "8.9", "1.7", "random_galaxy", "random galaxies", "still higher"] },
      { label: "Ordinary galaxies alone also showed 13.6% vs 6.2% FPR, proving the gap is real", patterns: ["13.6", "6.2", "ordinary", "real", "not an artifact"] },
    ],
    quantitative_anchors: [
      { label: "166 available vs 184 planned (18 uncovered random_galaxy offsets)", display: "166/184 available (18 uncovered)", patterns: ["166", "184", "18"] },
      { label: "Random-galaxy (N=60) FPR: 8.9% (full_rand) vs 1.7% (fixed); Overall: 9.2% vs 1.8%", display: "Random gal FPR 8.9% vs 1.7%; Overall 9.2% vs 1.8%", patterns: ["8.9", "1.7", "9.2", "1.8", "60"] },
    ],
    required_caveats: [
      { label: "Final locked sample still requires replacing the 18 uncovered coordinates", patterns: ["exploratory", "incomplete", "replace", "locked", "18"] },
    ],
    anti_patterns: [
      { label: "Do not claim adding 60 random galaxies eliminated the FPR gap", patterns: ["eliminated the gap", "fpr dropped to fixed", "fully representative"] },
    ],
    model_answer: "We directly tested that concern by downloading all 60 HSC-PDR3-covered random galaxies and verifying the remaining 18 offsets plus 8 dev offsets fell outside HSC-I pdr3_wide coverage. Adding those 60 random galaxies barely moved the needle: on the 60 random galaxies alone, full randomization hit 8.9% FPR versus 1.7% for fixed—virtually identical to the overall 166-negative FPR of 9.2% versus 1.8% (and ordinary galaxies at 13.6% vs 6.2%). That proves high real-HSC FPR is a genuine sim-to-real issue, though we still keep the sample labeled exploratory and incomplete until those 18 uncovered offsets are replaced."
  },
  {
    id: "Q30",
    difficulty: "adversarial",
    persona: "ml_cv",
    role: "ishaan",
    topic: "Extreme Threshold Calibration Divergence",
    question_text: "Why did fixed models pick thresholds around 0.997–0.999 while full_randomization picked thresholds as low as 0.059 (seed 11) and 0.143 (seed 33)? Doesn't that mean your models are wildly uncalibrated?",
    follow_up_prompt: "How does a threshold of 0.059 versus 0.997 interact with out-of-distribution inputs like real HSC cutouts?",
    required_concepts: [
      { label: "Cross-entropy on clean fixed data pushes logits toward extreme saturation (~1.0 vs 0.0)", patterns: ["saturat", "logit", "overconfident", "clean", "cross-entropy", "0.99"] },
      { label: "Randomization creates overlapping hard examples, shifting threshold to meet ≤5% val FPR", patterns: ["overlap", "hard", "5%", "validation", "shift", "0.059", "0.143"] },
      { label: "Softmax outputs aren't calibrated physical posteriors under domain shift", patterns: ["calibrat", "posterior", "out-of-distribution", "shift", "temperature"] },
    ],
    quantitative_anchors: [
      { label: "Fixed thresholds: 0.9973, 0.9977, 0.9990; Full rand: 0.0592, 0.4174, 0.1431", display: "Fixed ~0.998 vs. Full-rand 0.059 / 0.417 / 0.143", patterns: ["0.997", "0.998", "0.999", "0.059", "0.417", "0.143"] },
    ],
    required_caveats: [
      { label: "Each threshold was frozen via the identical Step 7B validation rule; no cherry-picking", patterns: ["identical", "rule", "validation", "frozen", "cherry"] },
    ],
    anti_patterns: [],
    model_answer: "Those threshold swings reflect real decision-boundary geometry rather than a bug. On easy fixed validation data, ResNet-18 becomes overconfident, pushing lens probabilities near 0.999 and non-lenses near 0.0—so the ≤5% validation FPR rule lands right at 0.997 to 0.999. Under full randomization, faint arcs and noisy backgrounds overlap more, shifting validation cutoffs down to 0.059 in seed 11, 0.417 in seed 22, and 0.143 in seed 33. Uncalibrated softmax probabilities then behave very differently on out-of-distribution real HSC galaxies, explaining both fixed's threshold collapse on contrast_high and full randomization's higher real-HSC FPR."
  },
  {
    id: "Q31",
    difficulty: "adversarial",
    persona: "rigor",
    role: "luis",
    topic: "Development Pool Bias & 8 Missing Dev Cutouts",
    question_text: "Your PSF and noise samplers draw from only 115 development cutouts (with 8 random galaxies missing from the 123-row manifest) rather than random blank HSC fields. Doesn't that bake lens-environment bias into your simulator?",
    follow_up_prompt: "If lenses live in massive galaxy clusters or denser fields, how might sampling noise/PSF from a lens-heavy development pool bias your non-lens simulations?",
    required_concepts: [
      { label: "Development pool is non-random (45 Grade A lenses + 70 non-lenses) with 8 missing random galaxies", patterns: ["45", "70", "115", "123", "non-random", "lens-heavy", "cluster"] },
      { label: "Both simulated classes share the same observing pool so class bias is avoided inside Step 6", patterns: ["shared", "both class", "same pool", "lenses and non-lenses"] },
      { label: "Still restricts external generalizability to typical blank-sky HSC Wide depths", patterns: ["generaliz", "hsc wide", "blank sky", "random field", "limitation"] },
    ],
    quantitative_anchors: [
      { label: "115/123 dev cutouts (45 lenses + 70 non-lenses; 8 missing random_galaxy)", display: "115/123 dev cutouts (45 lens + 70 non-lens)", patterns: ["115", "123", "45", "70", "8"] },
      { label: "107 PSF kernels matched out of 115 cutouts", display: "107 PSFs / 115 cutouts", patterns: ["107"] },
    ],
    required_caveats: [
      { label: "Explicitly documented in docs/data_release.md and Step 9 audit as non-random development pool", patterns: ["documented", "data_release", "audit", "provisional", "exploratory"] },
    ],
    anti_patterns: [],
    model_answer: "Good catch—we explicitly note that limitation in docs/data_release.md and Step 9's sample audit. Our calibration pool has 115 available cutouts out of 123 manifest rows—45 Grade A lenses and 70 non-lenses, with 8 random-galaxy cutouts missing—and 107 matched PSF kernels. Because lenses preferentially sit in denser environments with slightly different crowding or seeing distributions than random HSC Wide fields, our observing pool isn't an unbiased sky survey prior. Inside our simulator, both lenses and non-lenses draw from the exact same observing pool so it cannot leak class labels, though broader blank-sky HSC sampling is needed for final survey deployment."
  },
  {
    id: "Q32",
    difficulty: "adversarial",
    persona: "generalist",
    role: "ishaan",
    topic: "Why Randomization Alone Isn't Enough",
    question_text: "Wait—your project title is 'Diagnosing and Correcting Physical Failure Modes,' yet on real HSC images, your 'corrected' full_randomization model only recovers 6.3% of real lenses! Did your correction fail?",
    follow_up_prompt: "How do you defend the scientific value of a result where the real-sky recall is still under 10%?",
    required_concepts: [
      { label: "Clarifies what WAS corrected: physical failure modes under controlled stress (contrast, noise)", patterns: ["controlled", "contrast", "noise", "98.8", "0.4", "isolate", "diagnos"] },
      { label: "Falsifies the naive assumption that blur/noise/contrast randomization alone solves sim-to-real", patterns: ["falsif", "prove", "not sufficient", "domain gap", "morphology", "necessary"] },
      { label: "Pinpoints exact next bottleneck: real galaxy morphology, SIE mass, and adaptation", patterns: ["morphology", "sie", "adaptation", "fine-tun", "next step", "real background"] },
    ],
    quantitative_anchors: [
      { label: "Controlled contrast_high recovery: 0.0% → 98.8%; noise_stress FPR: 11.6% → 0.4%", display: "0% → 98.8% recall; 11.6% → 0.4% FPR", patterns: ["98.8", "0%", "0.0", "11.6", "0.4"] },
      { label: "Real HSC recall 6.3% (full_rand) vs 3.8% (fixed)", display: "Real HSC: 6.3% vs. 3.8% recall", patterns: ["6.3", "3.8", "9.2"] },
    ],
    required_caveats: [
      { label: "Never overclaims real-sky readiness; treats Step 9 HSC audit as diagnostic proof of remaining gap", patterns: ["exploratory", "incomplete", "not ready", "honest", "not enough", "negative real-sky"] },
    ],
    anti_patterns: [
      { label: "Must not claim full randomization solved real HSC detection", patterns: ["solved real hsc", "works well on real lenses"] },
    ],
    model_answer: "It corrected the specific physical failure modes we isolated in simulation—and equally importantly, falsified the common assumption that randomizing PSF, noise, and simple contrast alone solves real-survey transfer. In controlled tests, full randomization eliminated the 0% to 98.8% high-contrast collapse and cut noise-stress false positives from 11.6% down to 0.4%. Yet when tested rigorously on 271 real HSC cutouts without tuning on test labels, recall remained 6.3% and FPR rose to 9.2%. That negative real-sky result is scientifically valuable: it proves observing-condition randomization must be combined with realistic galaxy morphologies, SIE mass profiles, and real-sky adaptation."
  },
  {
    id: "Q33",
    difficulty: "adversarial",
    persona: "astrophysics",
    role: "advaith",
    topic: "Exploratory [0.5, 2.0] Contrast Calibration",
    question_text: "In Step 4C/5C, how can you be sure a 2.0× foreground-to-arc flux ratio even represents real HSC strong lenses, rather than an unrealistic synthetic stress extreme?",
    follow_up_prompt: "How would you actually measure true foreground-to-arc flux ratios on your 45 development HSC lenses if you had another month?",
    required_concepts: [
      { label: "We cannot yet—that is why [0.5, 2.0] is explicitly flagged exploratory", patterns: ["exploratory", "cannot", "uncalibrated", "not measured", "explicitly"] },
      { label: "Notice in real lenses, central galaxies often exceed arcs by much more than 2×!", patterns: ["bright", "exceed", "even higher", "brighter", "more than 2", "faint arc"] },
      { label: "Would decompose real dev lenses via Sérsic subtraction / lens modeling (e.g. Lenstronomy)", patterns: ["fit", "decompose", "sersic", "subtract", "model", "aperture", "45"] },
    ],
    quantitative_anchors: [
      { label: "Exploratory flux ratio bounds [0.5, 2.0]; Step 9 sweeps 0.5, 0.707, 1.0, 1.414, 2.0", display: "[0.5, 2.0] (0.5/0.707/1.0/1.414/2.0)", patterns: ["0.5", "2.0", "0.707", "1.414"] },
      { label: "45 Grade A development lenses available for calibration", display: "45 development lenses", patterns: ["45"] },
    ],
    required_caveats: [
      { label: "Bounds are uncalibrated until real HSC foreground and arc light are separated", patterns: ["uncalibrated", "separate", "decompose", "exploratory"] },
    ],
    anti_patterns: [],
    model_answer: "We don't claim [0.5, 2.0] is a calibrated HSC distribution—that is precisely why every script, manifest, and figure marks the contrast sweep as exploratory. In fact, many real survey lenses have foreground galaxies even brighter than 2× the lensed arc, which makes it even more alarming that fixed-contrast models already collapse completely to 0% recall at 2.0×. Given another month, we would fit two-component Sérsic plus lensed-arc models across our 45 development Grade A lenses—completely separate from the 105 test lenses—to measure empirical foreground-to-arc flux quantiles and replace those exploratory bounds."
  },
  {
    id: "Q34",
    difficulty: "adversarial",
    persona: "ml_cv",
    role: "luis",
    topic: "Random Split vs Stratified / Pair Leakage",
    question_text: "In Step 9, you saw huge differences across seeds—even within the same condition. Could ResNet-18 simply be overfitting to 1,260 training pairs (2,520 images) over 10 epochs?",
    follow_up_prompt: "Why keep max epochs frozen at 10 with random initialization instead of fine-tuning an ImageNet-pretrained ResNet-18?",
    required_concepts: [
      { label: "1,260 pairs is modest for ResNet-18, though validation loss selected best checkpoint (epochs 5–10)", patterns: ["1,260", "1260", "2,520", "2520", "validation", "checkpoint", "epoch", "overfit"] },
      { label: "Random init + 1-channel input avoided 3-channel RGB ImageNet assumptions", patterns: ["random init", "1-channel", "rgb", "imagenet", "gray", "three channel"] },
      { label: "Same frozen 10-epoch capacity across all 15 runs keeps condition comparison fair", patterns: ["fair", "frozen", "identical", "compare", "capacity"] },
    ],
    quantitative_anchors: [
      { label: "2,520 train images (1,260 pairs), 540 val images, 10 epochs, checkpoints selected at epochs 5–10", display: "2,520 train, 540 val, epochs 5–10", patterns: ["2,520", "2520", "1,260", "540", "10"] },
    ],
    required_caveats: [
      { label: "Frozen Step 7 protocol is a diagnostic testbed, not a claim of optimal SOTA lens architecture", patterns: ["diagnostic", "provisional", "not optimal", "baseline", "frozen", "freezing", "isolates data"] },
    ],
    anti_patterns: [],
    model_answer: "With 2,520 single-channel training images—1,260 matched pairs—ResNet-18 can overfit clean fixed scenes quickly, though our validation cross-entropy checkpointing selected epochs between 5 and 10 depending on condition and seed. We deliberately used 1-channel random initialization rather than 3-channel RGB ImageNet pretraining because astronomical cutouts are single-band DN/pixel images, and freezing identical hyperparameters across all 15 runs isolates data physics cleanly. Going forward, scaling sample size, using self-supervised or domain-adapted pretraining, and adding realistic galaxy backgrounds should reduce overfitting and improve real-sky generalization."
  },
  {
    id: "Q35",
    difficulty: "adversarial",
    persona: "rigor",
    role: "ishaan",
    topic: "Multiple Comparisons & Cross-Condition Ablations",
    question_text: "You ran hundreds of paired bootstrap tests in step9_paired_changes.csv (474 rows!). Without a multiple-testing correction, aren't some of your significant p-values just false discoveries?",
    follow_up_prompt: "Which findings survive even a strict Bonferroni adjustment, and which marginal ones do not?",
    required_concepts: [
      { label: "474 rows include per-seed checks and systematic sweeps; large effects survive extreme correction", patterns: ["474", "bonferroni", "multiple", "sweep", "per-seed", "survive", "0.0001"] },
      { label: "Core effects have p < 0.0001 and massive deltas (contrast +0.988, noise FPR +0.112)", patterns: ["0.988", "0.763", "0.112", "0.0001", "huge", "effect size"] },
      { label: "Borderline p-values (e.g. real HSC recall p=0.058 or small 0.005–0.010 deltas) are not overclaimed", patterns: ["0.058", "borderline", "not overclaim", "effect size", "confidence interval"] },
    ],
    quantitative_anchors: [
      { label: "474 paired bootstrap rows; contrast_high ΔRec +0.988 (p<0.0001); without_contrast ΔRec -0.763 (p<0.0001)", display: "474 rows; +0.988 & -0.763 (p<0.0001)", patterns: ["474", "0.988", "0.763", "0.112", "0.0001"] },
    ],
    required_caveats: [
      { label: "We emphasize effect sizes and 95% confidence intervals rather than cherry-picking p < 0.05", patterns: ["effect size", "confidence interval", "cherry"] },
    ],
    anti_patterns: [],
    model_answer: "We don't rely on raw p < 0.05 thresholds across 474 bootstrap rows—those rows log every per-seed severity step and condition pair for full transparency. Instead, we emphasize effect sizes and 95% bootstrap confidence intervals. Our core discoveries aren't subtle statistical blips: full randomization rescuing contrast_high recall by +0.988, removing contrast dropping it by -0.763, and removing noise raising noise_stress FPR by +0.112 all have p < 0.0001 and easily survive strict Bonferroni correction. Meanwhile, small deltas like +0.005 on blur_stress or +0.025 (p = 0.058) on real HSC are explicitly treated as minor or inconclusive."
  },
  {
    id: "Q36",
    difficulty: "adversarial",
    persona: "generalist",
    role: "advaith",
    topic: "Missing Negative Recovery & Future Roadmap",
    question_text: "If you win here and advance to ISEF—or prepare this for publication—what exact technical steps will you complete next to turn this into a survey-ready lens finder?",
    follow_up_prompt: "In what order would you run those upgrades so you can still attribute causality cleanly?",
    required_concepts: [
      { label: "1. Replace the 18 uncovered Batch 2 spatial-offset coordinates to lock real-HSC evaluation", patterns: ["18", "uncovered", "replace", "batch 2", "184", "lock"] },
      { label: "2. Measure real foreground-to-arc flux ratios on the 45 dev lenses", patterns: ["45", "calibrat", "contrast", "decompose", "measure", "flux ratio"] },
      { label: "3. Upgrade simulator (SIE + external shear + real HSC galaxy backgrounds) & domain adaptation", patterns: ["sie", "shear", "background", "real galaxy", "domain adaptation", "fine-tun"] },
    ],
    quantitative_anchors: [
      { label: "18 uncovered offsets; 45 dev lenses; 105 locked test lenses", display: "18 uncovered negs, 45 dev lenses, 105 test lenses", patterns: ["18", "45", "105", "184"] },
    ],
    required_caveats: [
      { label: "Keep the 105 test lenses and 184 test negatives strictly untouched until final frozen evaluation", patterns: ["untouched", "frozen", "leakage", "separate"] },
    ],
    anti_patterns: [],
    model_answer: "We have a strict three-step roadmap that preserves our clean experimental controls. First, replace the 18 uncovered Batch 2 spatial-offset coordinates with in-footprint HSC-I cutouts to lock the complete 184-negative, 105-lens real HSC test benchmark without touching it during development. Second, decompose our 45 development Grade A lenses with two-component light fits to replace the exploratory [0.5, 2.0] contrast bounds with measured HSC priors. Third, upgrade Step 4A from circular SIS to elliptical SIE mass plus external shear, inject real HSC galaxy cutouts as realistic non-lens backgrounds, and test domain adaptation against our frozen Step 9 baseline."
  },
  // ================= STEP 10–11 ADAPTATION, BUG FIX & BLIND AUDIT — 6 QUESTIONS =================
  {
    id: "Q37",
    difficulty: "standard",
    persona: "ml_cv",
    role: "luis",
    topic: "Step 10–11 Arcsinh & Subtraction Adaptation",
    question_text: "Your Step 9 domain-randomized models scored only 3.8% to 9.2% recall on real HSC cutouts. What exact preprocessing and training changes in Steps 10 and 11 lifted real-HSC recall up to 95.2% without leaking the test set?",
    follow_up_prompt: "Why wasn't changing the image normalization alone enough—why did you also need `Dev-115` and `Dev-Bal Pure-A` adaptation?",
    required_concepts: [
      { label: "Quality bitmask filtering (NO_DATA) and radial/elliptical PSF-blended central galaxy subtraction", patterns: ["no_data", "bitmask", "subtract", "radial", "elliptical", "psf-blended"] },
      { label: "Per-cutout arcsinh scaling and multi-channel DoG / gradient representation (v2/v3)", patterns: ["arcsinh", "dog", "difference-of-gaussians", "difference of gaussians", "multi-channel", "v2", "v3"] },
      { label: "Real-sky adaptation (Dev-115 / Dev-Bal Pure-A) with ±4 px shift & Mixup while keeping test cutouts disjoint", patterns: ["dev-115", "dev115", "dev-bal", "mixup", "shift", "disjoint", "holdout", "held-out"] },
    ],
    quantitative_anchors: [
      { label: "95.2% real-HSC recall at 0.60% FPR (0.9978 AUC) for Dev-115 vs 88.6% / 1.20% FPR (0.9950 AUC) for Dev-Bal Pure-A", display: "95.2% recall, 0.60% FPR, 0.9978 AUC (N=271)", patterns: ["95.2", "0.952", "0.9978", "0.60", "0.9950", "88.6"] },
      { label: "Step 9 baseline real-HSC recall was only 3.8%–9.2%", display: "3.8%–9.2% Step 9 baseline", patterns: ["3.8", "9.2"] },
    ],
    required_caveats: [
      { label: "N=271 shares HSC depth/selection with Dev-115, requiring an untouched blind external test", patterns: ["blind", "untouched", "selection", "external", "n=551", "750", "same survey", "shared depth"] },
    ],
    anti_patterns: [
      { label: "Must not claim real test cutouts were included in Dev-115 or Dev-Bal training", patterns: ["trained on the 271", "trained on n=271", "used batch 2 in training"] },
    ],
    model_answer: "In Steps 10 and 11, we first added bitmask NO_DATA filtering, elliptical PSF-blended central galaxy subtraction, and per-cutout arcsinh plus Difference-of-Gaussians channels to strip dynamic-range mismatch. Next, while keeping the N=271 evaluation set strictly disjoint, we adapted models using Dev-115 and Dev-Bal Pure-A real cutouts with ±4 pixel shifts and Mixup. On N=271 HSC cutouts, that lifted recall from the 3.8% to 9.2% Step 9 baseline to 95.2% at 0.60% FPR and 0.9978 ROC AUC on Dev-115—though because N=271 shares survey selection with Dev-115, we still required an untouched blind external test."
  },
  {
    id: "Q38",
    difficulty: "hard",
    persona: "rigor",
    role: "advaith",
    topic: "Fixing the _contrast_scene Clutter Bug",
    question_text: "During verification, you found a brightness-coupling bug in `_contrast_scene`. What was the bug, how did it distort the ablation, and how did you verify the post-fix dataset?",
    follow_up_prompt: "Why couldn't you keep the Step 11 pre-fix checkpoints after repairing `_contrast_scene`?",
    required_concepts: [
      { label: "_contrast_scene rescaled central galaxy flux against everything in the scene including neighbor galaxies and foreground stars", patterns: ["everything", "neighbor", "star", "clutter", "central galaxy", "rescaled", "multiple"] },
      { label: "Dimming a lone galaxy had no effect and edge stars brightened the center", patterns: ["dimming", "edge star", "faint", "coupled", "non-lens", "broken"] },
      { label: "Fixed by computing lens-to-arc contrast only on galaxy + arc before adding neighbors and stars", patterns: ["before adding", "only", "galaxy and arc", "galaxy + arc", "separate", "calibrate", "scale the arc"] },
    ],
    quantitative_anchors: [
      { label: "Post-fix sie_contrast_5x recall: zs_v3 70.9% (full) vs 55.7% (no contrast); Dev-Bal 82.8% vs 69.0%", display: "zs_v3 70.9% vs 55.7%; Dev-Bal 82.8% vs 69.0%", patterns: ["70.9", "0.709", "55.7", "0.557", "82.8", "0.828", "69.0", "0.690"] },
    ],
    required_caveats: [
      { label: "Regenerated the entire SIE ablation dataset and retrained all 65 models from scratch rather than mixing pre-fix and post-fix scores", patterns: ["regenerate", "retrain", "65", "scratch", "never mix", "replaced"] },
    ],
    anti_patterns: [
      { label: "Must not claim the bug only affected visualization or left metrics unchanged", patterns: ["only visual", "didn't change the metrics", "no effect on scores"] },
    ],
    model_answer: "Our `_contrast_scene` helper accidentally set the central galaxy's brightness relative to everything else in the stamp—meaning background neighbors and edge stars artificially inflated the central galaxy and erased faint-galaxy non-lenses. We fixed it by applying contrast only between the central galaxy and lensed arc before adding any field clutter, and locking galaxy magnitudes before scaling arcs in Steps 10 and 11. Because that changed training physics, we regenerated the entire SIE ablation dataset and retrained all 65 models from scratch. Post-fix on `sie_contrast_5x`, removing contrast randomization dropped recall from 70.9% to 55.7% zero-shot and from 82.8% to 69.0% on Dev-Bal Pure-A."
  },
  {
    id: "Q39",
    difficulty: "hard",
    persona: "ml_cv",
    role: "ishaan",
    topic: "Spatial Grouped CV & Post-Fix Ablation",
    question_text: "How did your Step 11 ablation differ experimentally from Step 8/9, and why did `without_noise_randomization` stabilize while `without_contrast_randomization` remained critical?",
    follow_up_prompt: "If contrast randomization helps controlled SIE suites, why did `fixed` slightly match or edge out `full_randomization` on blind Grade B AUC?",
    required_concepts: [
      { label: "5-fold spatial grouped CV clustering cutouts within 120 arcsec (2 arcmin) to stop neighbor leakage", patterns: ["120", "grouped", "spatial", "2 arcmin", "cluster", "leakage", "oof"] },
      { label: "Per-cutout arcsinh and radial subtraction absorbed synthetic noise variance scaling", patterns: ["arcsinh", "radial", "absorb", "invariant", "stabilize", "normalized"] },
      { label: "Contrast randomization remained essential at 5x stress while noise stress dropped to minor FPR", patterns: ["contrast", "essential", "critical", "noise_stress", "fpr"] },
    ],
    quantitative_anchors: [
      { label: "65 ablation models across 5 conditions (370 Dev-Bal / 114 Dev-115 spatial groups)", display: "65 models; 370 / 114 groups; 120\" clustering", patterns: ["65", "370", "114", "120"] },
      { label: "without_noise zs_v3 sie_noise_stress FPR 1.97% vs Dev-Bal sie_contrast_5x 82.76% vs 68.97%", display: "1.97% noise FPR vs 82.76% / 68.97% contrast", patterns: ["1.97", "0.0197", "82.76", "0.8276", "68.97", "0.6897"] },
    ],
    required_caveats: [
      { label: "In real blind HSC cutouts, `fixed` slightly outperformed `full_randomization` on AUC (0.7102 vs 0.7065 confirmed; 0.9228 vs 0.8957 Grade B)", patterns: ["0.7102", "0.9228", "fixed", "blind", "real", "outperformed"] },
    ],
    anti_patterns: [],
    model_answer: "First, Step 11 replaced simple sample splits with 5-fold grouped cross-validation clustering real cutouts by 120 arcseconds—yielding 114 Dev-115 groups, 370 Dev-Bal Pure-A groups, and 65 models total across five conditions. Second, after fixing the pipeline, per-cutout arcsinh and radial subtraction made the classifier largely noise-invariant: `without_noise_randomization` held just 1.97% FPR under noise stress zero-shot. Conversely, removing contrast randomization still crushed `sie_contrast_5x` recall from 82.76% to 68.97% on Dev-Bal Pure-A. Still, we report honestly that on untouched blind HSC cutouts, `fixed` reached 0.7102 confirmed AUC and 0.9228 Grade B AUC versus 0.7065 and 0.8957 for `full_randomization`."
  },
  {
    id: "Q40",
    difficulty: "adversarial",
    persona: "rigor",
    role: "advaith",
    topic: "Blind HSC Drop Breakdown (0.998 to 0.707)",
    question_text: "Your Dev-Bal Pure-A model scored 0.9950 ROC AUC on `N=271` HSC cutouts—then plummeted to 0.7065 on your untouched blind confirmed set (`N=551`). Doesn't that prove you overfit HSC PDR3?",
    follow_up_prompt: "Show me the exact physics separating the failed sub-catalogs from the strong ones without retraining.",
    required_concepts: [
      { label: "Zero-retraining diagnostic shows distribution shift in negative brightness and sub-catalog depth/scale, not memorization", patterns: ["distribution", "brightness", "depth", "scale", "zero-retraining", "sub-catalog", "shift"] },
      { label: "238 blind SDSS galaxy negatives are >30x brighter centrally than Dev-115 or Batch 2 negatives", patterns: ["sdss", "238", "bright", "central", "negative"] },
      { label: "Ultra-faint/compact S4TM and CFHTLS pulls down high AUC on HSC-resolved DESI, Quasars, and SuGOHI spec-z", patterns: ["s4tm", "cfhtls", "desi", "quasar", "sugohi"] },
    ],
    quantitative_anchors: [
      { label: "SDSS neg cpeak 5.18 DN vs Dev-115 0.16 DN; SDSS FPR 65.1% (Dev-115) / 27.3% (Dev-Bal) vs 0.0% HSC offset FPR", display: "5.18 vs 0.16 DN; 65.1%→27.3% SDSS FPR; 0.0% HSC offset", patterns: ["5.18", "0.16", "65.1", "27.3", "0.0%"] },
      { label: "DESI 0.956, Quasar 0.883, SuGOHI spec-z 0.844 AUC vs S4TM 0.229 & CFHTLS 0.500", display: "0.956 DESI / 0.883 Quasar / 0.844 SuGOHI vs 0.229 S4TM", patterns: ["0.956", "0.883", "0.844", "0.229", "0.500"] },
    ],
    required_caveats: [
      { label: "Do not cherry-pick sub-catalogs or tune on blind data; treat N=551 strictly as diagnostic out-of-domain stress", patterns: ["cherry", "do not tune", "never tune", "untouched", "out-of-domain", "diagnostic"] },
    ],
    anti_patterns: [],
    model_answer: "Our zero-retraining blind breakdown shows this is domain distribution shift, not overfitting. First, on negatives, Dev-115 and Batch 2 negatives had median central peaks of 0.16 and 0.18 DN, whereas the 238 new blind SDSS negatives averaged 5.18 DN—triggering a 65.1% FPR in Dev-115 and 27.3% in Dev-Bal Pure-A, while HSC offset negatives stayed at 0.0% FPR. Second, on positives, Dev-Bal Pure-A actually scored 0.956 AUC on DESI, 0.883 on Lensed Quasars, and 0.844 on spectroscopic SuGOHI. The 0.7065 aggregate AUC came mainly from ultra-faint 0.40 DN S4TM cutouts at 0.229 AUC and CFHTLS at 0.500 AUC. We never cherry-pick or tune on that blind set."
  },
  {
    id: "Q41",
    difficulty: "adversarial",
    persona: "astrophysics",
    role: "luis",
    topic: "Bright-Galaxy False Positives vs Dev-Bal",
    question_text: "Why did non-lens SDSS field galaxies cause a massive 65.1% false-positive rate in `Dev-115`, and why is even `Dev-Bal Pure-A`'s 27.3% FPR still too high for a real telescope pipeline?",
    follow_up_prompt: "At a typical survey rate of roughly 1 lens per 1,000+ bright galaxies, what purity problem would 27.3% FPR create?",
    required_concepts: [
      { label: "Dev-115 only had 70 mostly blank-sky negatives (0.16 DN), creating a bright-core shortcut", patterns: ["70", "blank", "shortcut", "offset", "0.16", "bright-core", "bright center"] },
      { label: "Dev-Bal Pure-A balanced real galaxy negatives without hard-negative-class leakage, cutting SDSS FPR cleanly", patterns: ["dev-bal", "balanced", "cut", "half", "370"] },
      { label: "Real HSC wide surveys contain millions of bright non-lens galaxies so even 27% FPR floods human vetting with false alarms", patterns: ["million", "flood", "purity", "false alarm", "hard negative", "too high"] },
    ],
    quantitative_anchors: [
      { label: "Dev-115 negs 0.16 DN (N=70) vs Dev-115 lenses 13.06 DN vs SDSS negs 5.18 DN (N=238)", display: "0.16 DN vs 13.06 DN lens vs 5.18 DN SDSS", patterns: ["0.16", "13.06", "5.18", "238"] },
      { label: "65.1% Dev-115 FPR vs 27.3% Dev-Bal (18.5% fixed) on SDSS negs; 0.0% on 64 HSC offsets", display: "65.1%→27.3% (18.5% fixed); 0.0% HSC offset", patterns: ["65.1", "27.3", "18.5", "0.0%"] },
    ],
    required_caveats: [
      { label: "Future training requires diverse bright non-lens galaxy negatives inside the training split before claiming survey readiness", patterns: ["not survey", "too high", "bright non-lens", "add bright", "training split", "hard negative"] },
    ],
    anti_patterns: [],
    model_answer: "In Dev-115, only 70 real negatives were mostly off-target sky patches with 0.16 DN central peaks compared to 13.06 DN for lenses—so the network partly learned a shortcut equating any bright galaxy core with a lens. When tested against 238 centered SDSS galaxies at 5.18 DN median, Dev-115 fired 65.1% false positives. Training Dev-Bal Pure-A with balanced real negatives cut SDSS FPR by over half to 27.3%—and 18.5% under fixed—while preserving 0.0% FPR on the 64 HSC offset negatives. Even 27.3% is still far too high for million-galaxy survey purity, proving we must inject bright non-lens ellipticals and spirals into future training."
  },
  {
    id: "Q42",
    difficulty: "standard",
    persona: "generalist",
    role: "ishaan",
    topic: "Confirmed vs Grade B Blind Tiering",
    question_text: "Why did you split your untouched blind HSC evaluation into a Confirmed tier (`N=551`) and an Exploratory Grade B tier (`N=501`) rather than combining them into one headline accuracy?",
    follow_up_prompt: "What distinct insight would we lose if all 448 blind positives were lumped together?",
    required_concepts: [
      { label: "Grade B visual candidates lack spectroscopic confirmation so mixing them contaminates ground truth", patterns: ["spectroscop", "unconfirmed", "visual", "grade b", "ground truth", "contaminat", "uncertain"] },
      { label: "Keeping tiers separate exposes high agreement on HSC-selected Grade B vs weak agreement on non-HSC faint catalogs", patterns: ["separate", "agreement", "hsc-selected", "faint", "tier", "hide", "mask"] },
    ],
    quantitative_anchors: [
      { label: "Confirmed N=551 (249 pos + 302 neg): 0.7065 full / 0.7102 fixed AUC; Grade B N=501 (199 pos + 302 neg): 0.8957 / 0.9228 AUC", display: "N=551 (0.7065/0.7102) vs Grade B N=501 (0.8957/0.9228)", patterns: ["551", "501", "0.7065", "0.8957", "0.9228", "249", "199"] },
    ],
    required_caveats: [
      { label: "Grade B agreement remains explicitly exploratory without spectroscopic redshifts, and neither tier guides training", patterns: ["exploratory", "redshift", "do not guide", "untouched", "spectroscop"] },
    ],
    anti_patterns: [],
    model_answer: "Combining confirmed lenses with unconfirmed Grade B visual candidates would blur ground truth and mask distinct failure modes. In our blind confirmation, N=551 pairs 249 spectroscopically or Grade-A confirmed positives with 302 negatives, scoring 0.7065 ROC AUC for full randomization and 0.7102 for fixed. Separately, our exploratory N=501 tier pairs 199 SuGOHI Grade B candidates against those same 302 negatives, reaching 0.8957 AUC and 0.9228 under fixed. Separating them shows our model generalizes strongly to HSC-style rings while highlighting where ultra-faint external catalogs fail—all while keeping Grade B strictly labeled exploratory."
  }
];
