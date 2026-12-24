/**
 * Client-side Rubric Scoring & Astrophysics Speech Normalization Engine
 * Works identically in ES6 browser modules and Node.js unit checks.
 */

const ASTRO_NORMALIZATIONS = [
  [/\blens\s+astronomy\b/gi, "Lenstronomy"],
  [/\blen\s+astronomy\b/gi, "Lenstronomy"],
  [/\blens\s+strong\s*me\b/gi, "Lenstronomy"],
  [/\blenstronomy\b/gi, "Lenstronomy"],
  [/\b(?:sir\s*sick|circic|cercic|sursic|sersick|sersic)\b/gi, "Sérsic"],
  [/\bres\s*-?\s*net\s*-?\s*18\b/gi, "ResNet-18"],
  [/\bres\s*-?\s*net\b/gi, "ResNet"],
  [/\barc\s*-?\s*seconds?\b/gi, "arcsec"],
  [/\barc\s+sec\b/gi, "arcsec"],
  [/\bp\s*d\s*r\s*3\b/gi, "PDR3"],
  [/\bpd\s+r3\b/gi, "PDR3"],
  [/\bf\s*w\s*h\s*m\b/gi, "FWHM"],
  [/\bfull\s+width\s+(?:at\s+)?half\s+max(?:imum)?\b/gi, "FWHM"],
  [/\brock\s+a\s*u\s*c\b/gi, "ROC AUC"],
  [/\brock\s+auc\b/gi, "ROC AUC"],
  [/\broc\s+a\s*u\s*c\b/gi, "ROC AUC"],
  [/\bf\s*p\s*r\b/gi, "FPR"],
  [/\bs\s*i\s*s\b/gi, "SIS"],
  [/\bs\s*i\s*e\b/gi, "SIE"],
  [/\bh\s*s\s*c\b/gi, "HSC"],
  [/\bl\s*s\s*s\s*t\b/gi, "LSST"],
  [/\bf\s*i\s*t\s*s\b/gi, "FITS"],
  [/\bd\s*n\s+per\s+(?:pixel|px)\b/gi, "DN/pixel"],
  [/\bhyper\s+supreme\s*-?\s*cam\b/gi, "Hyper Suprime-Cam"],
  [/\bw\s*c\s*s\b/gi, "WCS"],
  [/\b(?:e\s*shan|ishaan)\b/gi, "Ishaan"],
  [/\b(?:adwait|advait|advaith)\b/gi, "Advaith"],
  [/\blouis\b/gi, "Luis"],
  [/\b(?:arc\s*sin\s*h?|a\s*sinh)\b/gi, "arcsinh"],
  [/\bsu\s*go\s*hi\b/gi, "SuGOHI"],
  [/\bs\s*4\s*t\s*m\b/gi, "S4TM"],
  [/\bc\s*f\s*h\s*t\s*l\s*s\b/gi, "CFHTLS"],
  [/\bs\s*l\s*a\s*c\s*s\b/gi, "SLACS"],
  [/\bmix\s*up\b/gi, "Mixup"],
];

const FILLER_REGEX = /\b(?:um+|uh+|er+|ah+|like|you know|sort of|kind of|basically|literally)\b/gi;
const STRUCTURE_CONNECTORS = [
  "because",
  "therefore",
  "however",
  "specifically",
  "first",
  "second",
  "third",
  "finally",
  "compared to",
  "whereas",
  "although",
  "meanwhile",
  "instead",
];

/**
 * Normalize common Web Speech API transcription artifacts for astrophysics terms.
 * @param {string} rawText
 * @returns {string}
 */
export function normalizeAstroTranscript(rawText) {
  if (!rawText) return "";
  let text = String(rawText);
  for (const [pattern, replacement] of ASTRO_NORMALIZATIONS) {
    text = text.replace(pattern, replacement);
  }
  return text.replace(/\s{2,}/g, " ").trim();
}

/**
 * Find the first matched pattern inside text and extract a brief readable quote snippet.
 * @param {string} text
 * @param {string[]} patterns
 * @returns {{ matched: boolean, snippet: string | null }}
 */
function findRubricMatch(text, patterns) {
  const lower = text.toLowerCase();
  for (const pat of patterns) {
    const idx = lower.indexOf(pat.toLowerCase());
    if (idx !== -1) {
      const start = Math.max(0, idx - 24);
      const end = Math.min(text.length, idx + pat.length + 28);
      const prefix = start > 0 ? "…" : "";
      const suffix = end < text.length ? "…" : "";
      const snippet = `${prefix}${text.slice(start, end).trim()}${suffix}`;
      return { matched: true, snippet };
    }
  }
  return { matched: false, snippet: null };
}

/**
 * Evaluate communication pacing, word count, filler ratio, and discourse clarity.
 */
function evaluatePacing(text, speakingSeconds, strictness) {
  const cleaned = text.trim();
  const words = cleaned ? cleaned.split(/\s+/) : [];
  const wordCount = words.length;

  const fillerMatches = cleaned.match(FILLER_REGEX) || [];
  const fillerCount = fillerMatches.length;
  const fillerRatio = wordCount > 0 ? fillerCount / wordCount : 0;

  // Estimate ~140 WPM for confident student researcher speech
  const estimatedSeconds = Math.round((wordCount / 140) * 60);
  const actualSeconds = speakingSeconds > 0 ? Math.round(speakingSeconds) : estimatedSeconds;
  const wpm = actualSeconds > 0 ? Math.round((wordCount / actualSeconds) * 60) : 140;

  const lower = cleaned.toLowerCase();
  const connectorHits = STRUCTURE_CONNECTORS.filter((c) => lower.includes(c)).length;

  let score = 0;
  if (wordCount === 0) {
    score = 0;
  } else if (wordCount < 20) {
    score = 35;
  } else if (wordCount < 45) {
    score = 68;
  } else if (wordCount <= 175) {
    score = 92;
  } else if (wordCount <= 230) {
    score = 80;
  } else {
    score = 66;
  }

  // Reward clear logical signposting
  score += Math.min(8, connectorHits * 3);

  // Filler-word penalties scale with strictness
  if (strictness === "strict") {
    score -= Math.round(fillerRatio * 260);
    if (wordCount > 190) score -= 10;
  } else if (strictness === "standard") {
    score -= Math.round(fillerRatio * 140);
  } else {
    score -= Math.round(fillerRatio * 50);
    if (wordCount >= 20) score = Math.max(score, 76);
  }

  return {
    score: Math.max(0, Math.min(100, score)),
    pacingStats: {
      wordCount,
      estimatedSeconds,
      actualSeconds,
      wpm,
      fillerCount,
      fillerRatio,
      fillersFound: [...new Set(fillerMatches.map((f) => f.toLowerCase()))],
      connectorHits,
    },
  };
}

function getAwardTier(overallScore, strictness) {
  if (strictness === "strict") {
    if (overallScore >= 88) return "Grand Award Ready";
    if (overallScore >= 76) return "ISEF Finalist Competitive";
    if (overallScore >= 62) return "Category Lead Contender";
    if (overallScore >= 45) return "Needs Quantitative Precision";
    return "Revisit Technical Rubric";
  }
  if (strictness === "encouraging") {
    if (overallScore >= 85) return "Grand Award Ready";
    if (overallScore >= 70) return "Category Winner Strong";
    if (overallScore >= 52) return "Place Award Solid";
    return "Good Start — Add Specifics";
  }
  // Standard SEFH
  if (overallScore >= 88) return "Grand Award Ready";
  if (overallScore >= 75) return "Category Winner Competitive";
  if (overallScore >= 60) return "Place Award Solid";
  if (overallScore >= 42) return "Needs Evidence & Caveats";
  return "Incomplete Defense";
}

/**
 * Score a spoken or typed response against a project-grounded rubric.
 *
 * @param {{
 *   question: object,
 *   transcript: string,
 *   strictness?: 'encouraging' | 'standard' | 'strict',
 *   speakingSeconds?: number
 * }} params
 */
export function scoreResponse({ question, transcript, strictness = "standard", speakingSeconds = 0 }) {
  const normalizedTranscript = normalizeAstroTranscript(transcript || "");
  const isEmpty = normalizedTranscript.trim().length === 0;

  if (isEmpty) {
    return {
      normalizedTranscript: "",
      overallScore: 0,
      awardTier: "No Response Submitted",
      subScores: { accuracy: 0, evidence: 0, rigor: 0, communication: 0 },
      strengths: [],
      gaps: [
        {
          category: "Empty Response",
          label: "No spoken or typed answer was provided before submitting.",
          severity: "red",
        },
      ],
      triggerFollowUp: true,
      followUpPrompt: question.follow_up_prompt,
      pacingStats: {
        wordCount: 0,
        estimatedSeconds: 0,
        actualSeconds: 0,
        wpm: 0,
        fillerCount: 0,
        fillerRatio: 0,
        fillersFound: [],
        connectorHits: 0,
      },
    };
  }

  const strengths = [];
  const gaps = [];

  // 1. Physical & ML Accuracy (required_concepts + anti_patterns)
  const concepts = question.required_concepts || [];
  let conceptHits = 0;
  for (const c of concepts) {
    const res = findRubricMatch(normalizedTranscript, c.patterns);
    if (res.matched) {
      conceptHits += 1;
      strengths.push({ category: "Concept", label: c.label, quote: res.snippet });
    } else {
      gaps.push({ category: "Missing Concept", label: c.label, severity: "amber" });
    }
  }

  const antiPatterns = question.anti_patterns || [];
  let antiHits = 0;
  for (const ap of antiPatterns) {
    const res = findRubricMatch(normalizedTranscript, ap.patterns);
    if (res.matched) {
      antiHits += 1;
      gaps.push({
        category: "Terminology / Claim Flag",
        label: `${ap.label} (flagged phrase: "${res.snippet}")`,
        severity: "red",
      });
    }
  }

  let accuracyScore = concepts.length > 0 ? Math.round((conceptHits / concepts.length) * 100) : 100;
  accuracyScore -= antiHits * (strictness === "strict" ? 28 : 18);

  // 2. Quantitative Evidence & Specificity (quantitative_anchors)
  const anchors = question.quantitative_anchors || [];
  let anchorHits = 0;
  for (const a of anchors) {
    const res = findRubricMatch(normalizedTranscript, a.patterns);
    if (res.matched) {
      anchorHits += 1;
      strengths.push({ category: "Quantitative Anchor", label: a.display, quote: res.snippet });
    } else {
      gaps.push({ category: "Missing Metric", label: `Cite exact metric: ${a.display}`, severity: "amber" });
    }
  }

  // Check general numeric specificity in strict mode
  const hasAnyDigits = /\d/.test(normalizedTranscript);
  let evidenceScore = anchors.length > 0 ? Math.round((anchorHits / anchors.length) * 100) : hasAnyDigits ? 85 : 50;
  if (strictness === "strict" && !hasAnyDigits) {
    evidenceScore = Math.min(evidenceScore, 20);
    gaps.push({
      category: "Vague Claims",
      label: "Strict ISEF mode requires exact numbers rather than qualitative adjectives alone.",
      severity: "red",
    });
  }

  // 3. Scientific Rigor & Limitations Awareness (required_caveats)
  const caveats = question.required_caveats || [];
  let caveatHits = 0;
  for (const cav of caveats) {
    const res = findRubricMatch(normalizedTranscript, cav.patterns);
    if (res.matched) {
      caveatHits += 1;
      strengths.push({ category: "Scientific Caveat", label: cav.label, quote: res.snippet });
    } else {
      gaps.push({
        category: "Missing Caveat",
        label: cav.label,
        severity: strictness === "strict" ? "red" : "amber",
      });
    }
  }

  let rigorScore = caveats.length > 0 ? Math.round((caveatHits / caveats.length) * 100) : 85;
  if (antiHits > 0) {
    rigorScore -= antiHits * (strictness === "strict" ? 30 : 15);
  }

  // 4. Communication & Pacing
  const commResult = evaluatePacing(normalizedTranscript, speakingSeconds, strictness);
  let communicationScore = commResult.score;
  const { wordCount, fillerCount, fillerRatio } = commResult.pacingStats;

  if (wordCount >= 55 && wordCount <= 165) {
    strengths.push({
      category: "Delivery Pacing",
      label: `Well-paced ${wordCount}-word defense (~${commResult.pacingStats.estimatedSeconds}s)`,
      quote: null,
    });
  } else if (wordCount < 35) {
    gaps.push({
      category: "Pacing",
      label: `Answer is brief (${wordCount} words). Aim for 60–140 words (~30–60s) with full justification.`,
      severity: "amber",
    });
  } else if (wordCount > 210) {
    gaps.push({
      category: "Pacing",
      label: `Answer is long (${wordCount} words). Tighten to ~45 seconds so judges can probe deeper.`,
      severity: strictness === "strict" ? "red" : "amber",
    });
  }

  if (strictness === "strict" && fillerRatio > 0.04) {
    gaps.push({
      category: "Filler Words",
      label: `Detected ${fillerCount} filler words (${Math.round(fillerRatio * 100)}%: ${commResult.pacingStats.fillersFound.join(", ")}). Pause silently instead.`,
      severity: "amber",
    });
  }

  // Encouraging strictness lifts baseline for conceptual progress
  if (strictness === "encouraging") {
    if (conceptHits > 0) accuracyScore = Math.min(100, accuracyScore + 15);
    if (anchorHits > 0 || hasAnyDigits) evidenceScore = Math.min(100, evidenceScore + 18);
    if (caveatHits > 0 || caveats.length === 0) rigorScore = Math.min(100, rigorScore + 15);
  } else if (strictness === "strict") {
    if (caveats.length > 0 && caveatHits === 0) {
      rigorScore = Math.min(rigorScore, 25);
    }
  }

  accuracyScore = Math.max(0, Math.min(100, accuracyScore));
  evidenceScore = Math.max(0, Math.min(100, evidenceScore));
  rigorScore = Math.max(0, Math.min(100, rigorScore));
  communicationScore = Math.max(0, Math.min(100, communicationScore));

  // Weighted overall score: 40% Accuracy, 30% Evidence, 20% Rigor, 10% Communication
  const overallScore = Math.round(
    0.40 * accuracyScore +
      0.30 * evidenceScore +
      0.20 * rigorScore +
      0.10 * communicationScore
  );

  const missedCaveat = caveats.length > 0 && caveatHits < caveats.length;
  const triggerFollowUp = overallScore < 80 || missedCaveat || antiHits > 0;

  return {
    normalizedTranscript,
    overallScore,
    awardTier: getAwardTier(overallScore, strictness),
    subScores: {
      accuracy: accuracyScore,
      evidence: evidenceScore,
      rigor: rigorScore,
      communication: communicationScore,
    },
    strengths,
    gaps,
    triggerFollowUp,
    followUpPrompt: question.follow_up_prompt,
    pacingStats: commResult.pacingStats,
  };
}
