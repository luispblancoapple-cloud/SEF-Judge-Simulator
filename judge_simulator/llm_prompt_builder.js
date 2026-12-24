/**
 * Grounded LLM Prompt Builder & JSON Question Importer / Validator
 * Pure ES6 module (works both in browser and Node.js unit tests).
 */

import {
  DIFFICULTY_OPTIONS,
  PERSONA_OPTIONS,
  ROLE_OPTIONS,
} from "./questions_bank.js";

export const PROJECT_FACT_SHEET = `Project: "Diagnosing and Correcting the Physical Failure Modes of AI Strong-Lens Detection in Real Sky Surveys" (ISEF/SEFH Computational Astrophysics).

VERIFIED PIPELINE & TECHNICAL SPECIFICATIONS:
- Architecture: 1-channel ResNet-18 (96x96 px input in DN/pixel, 2 output logits, random init), Adam (lr=1e-4, weight_decay=1e-4, batch_size=32, max 10 epochs, best epoch by lowest validation cross-entropy).
- Normalization & Thresholding: Train-only global pixel mean (~0.041–0.043 DN/px) and std (~0.260–0.284 DN/px); validation-only cutoff maximizing validation recall subject to validation FPR <= 5% (270 val negatives => ~0.37 percentage points step resolution; 13–14 max FPs; provisional diagnostic setting, not a survey-ready FPR).
- Step 4A/5A (PSF Blur): Lenstronomy SIS lens mass + elliptical Sérsic foreground & background source light at 0.168 arcsec/px. 107 measured HSC PDR3 PSF kernels matched via RA/Dec to 115 dev cutouts; FWHM spans 0.81"–1.33" (ref 1.049") using unweighted second-moment estimator (vs. ~0.6" survey-wide Gaussian-weighted HSC Wide median).
- Step 4B/5B (Sky Noise): HSC FITS IMAGE/MASK/VARIANCE planes (27.0 mag/DN zero point). Uses pixel-by-pixel VARIANCE map + 2-D blank-sky correlation kernel. FITS variance_scale header (~1.13–1.19, median ~1.155) recorded in metadata and NOT blindly multiplied; no extra source Poisson shot noise added (effective gain unavailable). Never adds synthetic noise to real HSC cutouts.
- Step 4C/5C (Contrast): Independent scaling of noiseless foreground vs. lensed-arc flux before blur/noise. [0.5, 2.0] flux ratio range is EXPLICITLY EXPLORATORY (foreground & arc light not yet photometrically decomposed in real HSC lenses).
- Step 6/8 Matrix: 1,800 disjoint matched pairs (1,260 train / 270 val / 270 test; 18,000 images). 5 conditions (fixed, full_randomization, without_blur_randomization, without_noise_randomization, without_contrast_randomization) x 3 seeds (11, 22, 33) = 15 frozen models (fixed seed 11 reused from Step 7).

VERIFIED STEP 9 RESULTS & CAVEATS:
- Blur 5-pt sweep (0.942", 0.992", 1.049", 1.095", 1.157" FWHM): Mild effect; all 5 conditions keep recall >= 97.7% and FPR <= 0.4%.
- Noise 5-pt sweep (0.052, 0.058, 0.065, 0.069, 0.092 DN/px): Under noise_stress (0.092), without_noise_randomization stays 100% recall but FPR jumps to 11.6% ± 13.4% mean (seed 11 = 26.7%, seed 22 = 1.1%, seed 33 = 7.0%), vs. full_randomization FPR = 0.4% ± 0.4%.
- Contrast 5-pt exploratory sweep (0.5, 0.707, 1.0, 1.414, 2.0): Fixed drops to 58.9% recall at 1.414x and 0.0% at 2.0x (yet keeps 0.960 ROC AUC / 0.975 AP because probabilities drop below ~0.997–0.999 cutoff). Full_randomization maintains 98.8% recall at 2.0x (paired ΔRecall +0.988, p < 0.0001). Without_contrast drops to 22.5% at 2.0x (paired ΔRecall -0.763 vs full_rand, p < 0.0001). At contrast_low (0.5x), full_rand FPR is 3.1% vs fixed 0.6%.
- Real-HSC Exploratory Audit (N=271 cutouts): 105 confirmed Grade A test lenses (49 i-band, 56 i2-band; 0 overlap with 45 dev lenses via <5" WCS center check) + 166 unique non-dev test negatives (60 random_galaxy, 27 ordinary_galaxy, 27 spiral, 26 ring, 26 merger/tidal; 43 duplicate dev cutouts excluded from Batch 2). Remaining 18 random_galaxy test coordinates (and 8 dev random_galaxy coordinates) were generated via random_spatial_offset and have zero HSC-I pdr3_wide footprint coverage in HSC PDR3.
- Real-HSC Exploratory Scores: Recall 3.8% (fixed), 6.3% (full_rand), 6.0% (without_blur), 9.2% (without_noise), 7.9% (without_contrast); ROC AUC 0.092–0.175 (below 0.50); AP 0.266–0.327; Real-HSC FPR: 1.8% (fixed) vs 9.2% (full_rand: 8.9% random_galaxy, 13.6% ordinary, 12.3% spiral, 7.7% merger, 3.8% ring) vs 0.4% (without_blur) vs 31.1% (without_noise) vs 35.1% (without_contrast, 42.0% spiral).
- Statistics: Two-sided 95% Wilson CIs + 10,000-iteration paired bootstrap on matched scene_id/object_id (1,000 for AUC/AP; 525 long-metric rows, 474 paired rows). NEVER describe recall comparisons as matched-FPR when empirical FPRs differ. ALWAYS label contrast bounds exploratory and real-HSC results exploratory/incomplete.

VERIFIED STEP 10–11 DOMAIN ADAPTATION, ABLATION & BLIND HSC CONFIRMATION:
- Step 10/11 Fixes (v2/v3): Added NO_DATA bitmask filtering, elliptical PSF-blended central galaxy subtraction, per-cutout arcsinh scaling + DoG multi-channel representation, Mixup, and ±4 px shift augmentation. Real-sky adaptation (Dev-115 and Dev-Bal Pure-A) lifted N=271 Real-HSC recall from 3.8%–9.2% to 95.2% (0.60% FPR, 0.9978 ROC AUC) for Dev-115 and 88.6% (1.20% FPR, 0.9950 AUC) for Dev-Bal Pure-A while keeping N=271 strictly disjoint.
- _contrast_scene Bug & Post-Fix SIE Ablation: Fixed central-galaxy brightness coupling to background neighbors/edge stars (computing contrast only on galaxy + arc before clutter, and locking galaxy magnitudes before scaling arcs). Regenerated SIE dataset and retrained all 65 models using 5-fold 120-arcsec spatial grouped CV (114 Dev-115 groups, 370 Dev-Bal Pure-A groups). Post-fix: arcsinh + radial subtraction stabilized noise invariance (without_noise zs_v3 sie_noise_stress FPR = 1.97%), while removing contrast dropped sie_contrast_5x recall from 70.9% to 55.7% (zs_v3) and 82.76% to 68.97% (Dev-Bal Pure-A).
- Untouched Blind HSC Confirmation (N=750 total / N=551 Confirmed / N=501 Exploratory Grade B): On N=551 confirmed (205 external lenscat + 44 SuGOHI spec-z vs 302 neg), Dev-Bal Pure-A achieved 0.7065 full_rand AUC (0.7102 fixed) vs 0.5862 Dev-115 and 0.4386 zs_v3. Grade B (N=501: 199 pos vs 302 neg) reached 0.8957 AUC (0.9228 fixed). Zero-retraining breakdown proved negative-brightness shift (238 blind SDSS negs at 5.18 DN peak vs 0.16 DN Dev-115 negs -> 65.1% Dev-115 FPR vs 27.3% Dev-Bal, 0.0% on 64 HSC offset negs) and ultra-faint external depth (S4TM 0.40 DN / 0.229 AUC, CFHTLS 0.69 DN / 0.500 AUC) vs 0.844 SuGOHI spec-z, 0.883 Quasar, and 0.956 DESI AUC.`;

const DIFFICULTY_GUIDANCE = {
  standard:
    "Standard (Place Award): Focus on clear motivation (LSST/Euclid/HSC scale), the 4-step Measure->Control->Sample->Evaluate pipeline, clean physical definitions (PSF, correlated noise, contrast), matched-pair design, and primary findings.",
  hard:
    "Hard (Special Award / Category Lead): Probe 5-condition leave-one-out ablation logic, validation <=5% FPR threshold selection & threshold-transfer failure (0% recall vs 0.960 ROC AUC), seed-to-seed variance (26.7% seed-11 FPR), Wilson 95% CIs, 10,000x paired bootstrap deltas, and i vs i2 filter split.",
  adversarial:
    "Adversarial (Grand Award / Finalist): Grill hard on the catastrophic synthetic-to-real domain gap (3.8%-9.2% recall, <0.20 AUC), unapplied FITS variance_scale (~1.15), SIS vs SIE lens mass limitations, global vs per-cutout normalization, the 18 uncovered HSC-I coordinates, and exploratory [0.5, 2.0] contrast bounds.",
};

/**
 * Build a ready-to-copy LLM prompt grounded in exact project numbers.
 */
export function buildQuestionPrompt({
  difficulty = "hard",
  count = 3,
  persona = "all",
  role = "full_team",
  customTopic = "",
  existingQuestions = [],
} = {}) {
  const safeCount = Math.max(1, Math.min(12, Number(count) || 3));
  const diffLabel = DIFFICULTY_OPTIONS[difficulty] || difficulty;
  const personaConstraint =
    persona === "all"
      ? `Distribute across personas ("generalist", "astrophysics", "ml_cv", "rigor").`
      : `Set "persona": "${persona}" (${PERSONA_OPTIONS[persona] || persona}) for ALL questions.`;
  const roleConstraint =
    role === "full_team"
      ? `Distribute across team roles ("ishaan", "luis", "advaith").`
      : `Set "role": "${role}" (${ROLE_OPTIONS[role] || role}) for ALL questions, tailored to their responsibilities.`;

  const existingSummary = existingQuestions
    .map((q) => `- ${q.id} [${q.difficulty}/${q.persona}/${q.role}]: ${q.topic}`)
    .join("\n");

  const nextNum =
    existingQuestions.reduce((maxN, q) => {
      const m = /^Q(\d+)$/i.exec(String(q.id || ""));
      return m ? Math.max(maxN, Number(m[1])) : maxN;
    }, 42) + 1;

  return `You are an expert SEFH / ISEF Grand Award Computational Astrophysics Judge designing practice defense questions for the project below.

Generate exactly ${safeCount} NEW, realistic, non-redundant judge questions at difficulty "${difficulty}" (${diffLabel}).

DIFFICULTY TARGET:
${DIFFICULTY_GUIDANCE[difficulty] || DIFFICULTY_GUIDANCE.standard}

CONSTRAINTS:
- Difficulty: EVERY item must have "difficulty": "${difficulty}".
- Persona: ${personaConstraint}
- Team Role: ${roleConstraint}
${customTopic.trim() ? `- Focus Topic Requested: ${customTopic.trim()}` : "- Focus Topic: Choose sharp, high-value scientific/statistical angles not already covered below."}
- Start sequential IDs at "Q${nextNum}" (e.g. "Q${nextNum}", "Q${nextNum + 1}", ...).
- STRICT ACCURACY: Use ONLY the verified numbers and caveats in the Fact Sheet below. Never invent numbers, and make sure every "model_answer" cleanly satisfies its own "required_concepts", "quantitative_anchors", and "required_caveats" patterns!
- IMPORTANT PATTERN RULE: Every pattern in "required_concepts", "quantitative_anchors", and "required_caveats" is matched case-insensitively as a substring against the student's response—so include realistic spoken synonyms and double-check that each "model_answer" literally contains at least one pattern from every concept, anchor, and caveat in that question!

EXISTING QUESTIONS TO AVOID DUPLICATING:
${existingSummary || "(none)"}

${PROJECT_FACT_SHEET}

OUTPUT FORMAT (return ONLY a valid JSON array—no extra commentary outside JSON):
[
  {
    "id": "Q${nextNum}",
    "difficulty": "${difficulty}",
    "persona": "astrophysics | ml_cv | rigor | generalist",
    "role": "ishaan | luis | advaith",
    "topic": "Short 3-6 word topic title",
    "question_text": "Realistic spoken judge question ending with a question mark?",
    "follow_up_prompt": "Sharp probing follow-up question?",
    "required_concepts": [
      { "label": "Concept summary 1", "patterns": ["keyword1", "synonym1"] },
      { "label": "Concept summary 2", "patterns": ["keyword2", "synonym2"] }
    ],
    "quantitative_anchors": [
      { "label": "Metric explanation", "display": "Short display chip", "patterns": ["exact number", "alt format"] }
    ],
    "required_caveats": [
      { "label": "Required scientific limitation/caveat", "patterns": ["caveat keyword", "synonym"] }
    ],
    "anti_patterns": [
      { "label": "Optional pitfall to flag if said inaccurately", "patterns": ["wrong claim phrase"] }
    ],
    "model_answer": "Concise 80-135 word (~45 second) spoken gold-standard answer hitting every concept, metric anchor, and caveat cleanly."
  }
]`;
}

function stripCodeFences(rawText) {
  const trimmed = String(rawText || "").trim();
  const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed);
  if (fenced) return fenced[1].trim();
  return trimmed;
}

const VALID_DIFFICULTIES = new Set(["standard", "hard", "adversarial"]);
const VALID_PERSONAS = new Set(["generalist", "astrophysics", "ml_cv", "rigor"]);
const VALID_ROLES = new Set(["ishaan", "luis", "advaith", "all"]);

/**
 * Parse and validate an LLM-generated JSON array (or single question object).
 * Ensures unique IDs and schema integrity before adding to the active bank.
 */
export function validateImportedQuestions(rawJsonText, existingIds = new Set()) {
  const errors = [];
  const validQuestions = [];
  const usedIds = new Set(Array.from(existingIds, (id) => String(id).toUpperCase()));

  let parsed;
  try {
    const clean = stripCodeFences(rawJsonText);
    if (!clean) {
      return { validQuestions: [], errors: ["Input is empty. Paste a valid JSON array from your LLM."] };
    }
    parsed = JSON.parse(clean);
  } catch (err) {
    return {
      validQuestions: [],
      errors: [`Invalid JSON syntax: ${err.message}. Make sure you copied the full [ ... ] array.`],
    };
  }

  const items = Array.isArray(parsed) ? parsed : [parsed];
  if (items.length === 0) {
    return { validQuestions: [], errors: ["JSON array is empty."] };
  }

  let nextNumericId = 43;
  for (const id of usedIds) {
    const m = /^Q(\d+)$/i.exec(id);
    if (m) nextNumericId = Math.max(nextNumericId, Number(m[1]) + 1);
  }

  items.forEach((raw, idx) => {
    const label = `Item #${idx + 1}`;
    if (!raw || typeof raw !== "object") {
      errors.push(`${label}: Expected a JSON object.`);
      return;
    }

    const difficulty = String(raw.difficulty || "").toLowerCase().trim();
    const persona = String(raw.persona || "").toLowerCase().trim();
    const role = String(raw.role || "all").toLowerCase().trim();

    if (!VALID_DIFFICULTIES.has(difficulty)) {
      errors.push(`${label}: Invalid difficulty "${raw.difficulty}" (must be standard, hard, or adversarial).`);
      return;
    }
    if (!VALID_PERSONAS.has(persona)) {
      errors.push(`${label}: Invalid persona "${raw.persona}" (must be generalist, astrophysics, ml_cv, or rigor).`);
      return;
    }
    if (!VALID_ROLES.has(role)) {
      errors.push(`${label}: Invalid role "${raw.role}" (must be ishaan, luis, advaith, or all).`);
      return;
    }

    if (!raw.question_text || String(raw.question_text).trim().length < 15) {
      errors.push(`${label}: "question_text" is missing or too short.`);
      return;
    }
    if (!raw.follow_up_prompt || String(raw.follow_up_prompt).trim().length < 10) {
      errors.push(`${label}: "follow_up_prompt" is missing or too short.`);
      return;
    }
    if (!raw.model_answer || String(raw.model_answer).trim().length < 40) {
      errors.push(`${label}: "model_answer" is missing or too short.`);
      return;
    }

    const normalizeRubricArray = (arr, fieldName, minCount, hasDisplay = false) => {
      if (!Array.isArray(arr) || arr.length < minCount) {
        errors.push(`${label}: "${fieldName}" must contain at least ${minCount} item(s).`);
        return null;
      }
      const cleaned = [];
      for (const entry of arr) {
        if (!entry || !entry.label || !Array.isArray(entry.patterns) || entry.patterns.length === 0) {
          errors.push(`${label}: Every entry in "${fieldName}" needs a non-empty "label" and "patterns" array.`);
          return null;
        }
        const obj = {
          label: String(entry.label).trim(),
          patterns: entry.patterns.map((p) => String(p).trim()).filter(Boolean),
        };
        if (hasDisplay) {
          obj.display = String(entry.display || entry.label).trim();
        }
        cleaned.push(obj);
      }
      return cleaned;
    };

    const required_concepts = normalizeRubricArray(raw.required_concepts, "required_concepts", 2);
    const quantitative_anchors = normalizeRubricArray(raw.quantitative_anchors, "quantitative_anchors", 1, true);
    const required_caveats = normalizeRubricArray(raw.required_caveats, "required_caveats", 1);
    if (!required_concepts || !quantitative_anchors || !required_caveats) return;

    let anti_patterns = [];
    if (Array.isArray(raw.anti_patterns) && raw.anti_patterns.length > 0) {
      const normalizedAnti = normalizeRubricArray(raw.anti_patterns, "anti_patterns", 0);
      if (!normalizedAnti) return;
      anti_patterns = normalizedAnti;
    }

    let finalId = String(raw.id || "").trim().toUpperCase();
    if (!finalId || usedIds.has(finalId)) {
      finalId = `Q${nextNumericId}`;
      while (usedIds.has(finalId)) {
        nextNumericId += 1;
        finalId = `Q${nextNumericId}`;
      }
      nextNumericId += 1;
    }
    usedIds.add(finalId);

    validQuestions.push({
      id: finalId,
      difficulty,
      persona,
      role,
      topic: String(raw.topic || "Custom Judge Topic").trim(),
      question_text: String(raw.question_text).trim(),
      follow_up_prompt: String(raw.follow_up_prompt).trim(),
      required_concepts,
      quantitative_anchors,
      required_caveats,
      anti_patterns,
      model_answer: String(raw.model_answer).trim(),
      isCustom: true,
    });
  });

  return { validQuestions, errors };
}
