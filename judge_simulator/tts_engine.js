/**
 * Natural Judge Voice Engine for SEF Judge Simulator.
 *
 * Upgrades Web SpeechSynthesis from legacy OS robotic defaults (e.g., Windows
 * SAPI David/Zira) by:
 *   1. Waiting asynchronously for browser cloud/neural voices (`voiceschanged`).
 *   2. Ranking English Natural / Online / Neural / Google / Siri voices highest.
 *   3. Formatting astrophysics & ML notation into natural spoken cadence.
 *   4. Chunking multi-sentence prompts to avoid Chrome's long-utterance cutoff.
 *   5. Supporting an optional user-supplied OpenAI Neural TTS key in Settings.
 */

export const OPENAI_TTS_VOICES = [
  { id: "onyx", label: "Onyx (Authoritative Judge)" },
  { id: "nova", label: "Nova (Clear & Warm)" },
  { id: "ash", label: "Ash (Measured Researcher)" },
  { id: "coral", label: "Coral (Crisp Academic)" },
  { id: "alloy", label: "Alloy (Balanced Neutral)" },
  { id: "echo", label: "Echo (Calm Conversational)" },
];

/**
 * Score a SpeechSynthesisVoice so neural/cloud English voices always outrank
 * legacy local SAPI voices (David, Zira, Mark, eSpeak).
 */
export function rankVoice(voice) {
  if (!voice) return -999;
  const name = String(voice.name || "");
  const lang = String(voice.lang || "").toLowerCase();
  const lower = name.toLowerCase();

  let score = 0;

  if (lang.startsWith("en-us")) score += 220;
  else if (lang.startsWith("en-gb")) score += 210;
  else if (lang.startsWith("en")) score += 195;
  else score -= 300;

  // Top tier: Edge Azure Natural / Neural voices & Apple Enhanced/Siri voices
  if (/online\s*\(natural\)|\bnatural\b|\bneural\b/i.test(name)) {
    score += 180;
  }
  if (/(andrew|ava|aria|brian|emma|jenny|guy|christopher|ryan|sonia)\b/i.test(lower)) {
    score += 45;
  }
  if (/\bsiri\b|\benhanced\b|\bpremium\b/i.test(lower)) {
    score += 150;
  }
  if (/^google\s+us\s+english$/i.test(lower)) {
    score += 135;
  } else if (/^google\s+uk\s+english/i.test(lower)) {
    score += 130;
  } else if (lower.startsWith("google ")) {
    score += 105;
  }
  if (voice.localService === false) {
    score += 20;
  }

  // Legacy robotic desktop voices to avoid whenever anything better exists
  if (/\b(david|zira|mark|hazel|george|susan|heera|ravi)\b/i.test(lower) && !/natural|neural/i.test(lower)) {
    score -= 140;
  }
  if (/\b(espeak|festival|compact)\b/i.test(lower)) {
    score -= 220;
  }

  return score;
}

/**
 * Return English-first sorted list of browser voices from highest quality to lowest.
 */
export function getRankedVoices(rawVoices) {
  return [...(rawVoices || [])]
    .filter((v) => String(v.lang || "").toLowerCase().startsWith("en"))
    .sort((a, b) => rankVoice(b) - rankVoice(a) || a.name.localeCompare(b.name));
}

/**
 * Pick the best voice by saved preference (`voiceURI`) or highest neural rank.
 */
export function pickBestVoice(rawVoices, preferredVoiceUri = "auto") {
  const voices = rawVoices || [];
  if (voices.length === 0) return null;

  if (preferredVoiceUri && preferredVoiceUri !== "auto") {
    const exact = voices.find((v) => v.voiceURI === preferredVoiceUri || v.name === preferredVoiceUri);
    if (exact) return exact;
  }

  const rankedEnglish = getRankedVoices(voices);
  if (rankedEnglish.length > 0) return rankedEnglish[0];
  return voices[0];
}

/**
 * True if all available English voices are legacy local robotic desktop voices.
 */
export function hasOnlyLegacyRoboticVoices(rawVoices) {
  const ranked = getRankedVoices(rawVoices);
  if (ranked.length === 0) return true;
  return rankVoice(ranked[0]) < 240;
}

/**
 * Normalize astrophysics/ML identifiers and math symbols so TTS reads them smoothly
 * without spelling out underscores or stumbling on arcsecond quotes.
 */
export function formatTextForSpeech(rawText) {
  if (!rawText) return "";
  let text = String(rawText).trim();

  // Snake_case condition/identifier cleanup before acronym expansion
  text = text
    .replace(/\bwithout_blur_randomization\b/g, "without blur randomization")
    .replace(/\bwithout_noise_randomization\b/g, "without noise randomization")
    .replace(/\bwithout_contrast_randomization\b/g, "without contrast randomization")
    .replace(/\bfull_randomization\b/g, "full randomization")
    .replace(/\bblur_stress\b/g, "blur stress")
    .replace(/\bnoise_stress\b/g, "noise stress")
    .replace(/\bcontrast_low\b/g, "low contrast")
    .replace(/\bcontrast_high\b/g, "high contrast")
    .replace(/_/g, " ");

  // Symbols & units
  text = text
    .replace(/(\d+(?:\.\d+)?)\s*[″"]/g, "$1 arcseconds")
    .replace(/(\d+(?:\.\d+)?)\s*′/g, "$1 arcminutes")
    .replace(/(\d+(?:,\d{3})*(?:\.\d+)?)\s*×/g, "$1 times")
    .replace(/\s*×\s*/g, " by ")
    .replace(/±/g, " plus or minus ")
    .replace(/≤\s*/g, "less than or equal to ")
    .replace(/≥\s*/g, "greater than or equal to ")
    .replace(/\[\s*0\.5\s*,\s*2\.0\s*\]/g, "0.5 to 2.0")
    .replace(/\bDN\/px\b/gi, "D N per pixel")
    .replace(/\bDN\/pixel\b/gi, "D N per pixel")
    .replace(/\barcsec\/px\b/gi, "arcseconds per pixel")
    .replace(/\barcsec\b/gi, "arcseconds")
    .replace(/\bN\s*=\s*(\d+)/g, "N equals $1")
    .replace(/\bi\s+vs\.?\s+i2\b/gi, "i versus i 2")
    .replace(/\bResNet-18\b/gi, "ResNet 18")
    .replace(/\bSérsic\b/g, "Sersic");

  // Clean spoken acronyms (avoid expanding test-target concepts like FPR into definitions)
  const acronyms = [
    [/\bSEFH\b/g, "S E F H"],
    [/\bISEF\b/g, "I S E F"],
    [/\bHSC\b/g, "H S C"],
    [/\bPDR3\b/g, "P D R 3"],
    [/\bLSST\b/g, "L S S T"],
    [/\bPSF\b/g, "P S F"],
    [/\bFWHM\b/g, "full width half max"],
    [/\bROC[- ]AUC\b/g, "R O C A U C"],
    [/\bAUC\b/g, "A U C"],
    [/\bFPR\b/g, "F P R"],
    [/\bSIS\b/g, "S I S"],
    [/\bSIE\b/g, "S I E"],
    [/\bSTT\b/g, "speech to text"],
    [/\bFITS\b/g, "FITS"],
  ];
  for (const [pattern, spoken] of acronyms) {
    text = text.replace(pattern, spoken);
  }

  return text.replace(/\s{2,}/g, " ").trim();
}

/**
 * Split long judge prompts cleanly into sentence chunks for natural pacing.
 */
export function splitIntoSpeechChunks(text) {
  const cleaned = formatTextForSpeech(text);
  if (!cleaned) return [];
  const rawParts = cleaned.match(/[^.?!]+[.?!]?/g) || [cleaned];
  const chunks = [];
  for (const part of rawParts) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    // Merge very short fragments so delivery stays fluent
    if (chunks.length > 0 && trimmed.split(/\s+/).length <= 3) {
      chunks[chunks.length - 1] = `${chunks[chunks.length - 1]} ${trimmed}`;
    } else {
      chunks.push(trimmed);
    }
  }
  return chunks.length ? chunks : [cleaned];
}

/**
 * Resolve speechSynthesis voices, waiting briefly for async cloud voices if needed.
 */
export function waitForSpeechVoices(timeoutMs = 1200) {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) {
    return Promise.resolve([]);
  }
  const immediate = window.speechSynthesis.getVoices();
  if (immediate && immediate.length > 0) {
    return Promise.resolve(immediate);
  }
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      window.speechSynthesis.removeEventListener?.("voiceschanged", onChange);
      resolve(window.speechSynthesis.getVoices() || []);
    };
    const onChange = () => finish();
    window.speechSynthesis.addEventListener?.("voiceschanged", onChange);
    setTimeout(finish, timeoutMs);
  });
}

/**
 * Play text either via optional user-supplied OpenAI Neural TTS key or via
 * ranked browser SpeechSynthesis voices. Returns a controller with stop().
 */
export class JudgeVoicePlayer {
  constructor({ onStart, onEnd, onError } = {}) {
    this.onStart = onStart || (() => {});
    this.onEnd = onEnd || (() => {});
    this.onError = onError || (() => {});
    this._activeToken = 0;
    this._currentAudio = null;
    this._currentAudioUrl = null;
  }

  stop() {
    this._activeToken += 1;
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    if (this._currentAudio) {
      try {
        this._currentAudio.pause();
        this._currentAudio.src = "";
      } catch {
        // Ignore teardown errors
      }
      this._currentAudio = null;
    }
    if (this._currentAudioUrl) {
      URL.revokeObjectURL(this._currentAudioUrl);
      this._currentAudioUrl = null;
    }
    this.onEnd();
  }

  async speak(rawText, options = {}) {
    const {
      voiceUri = "auto",
      rate = 1.0,
      openAiKey = "",
      openAiVoice = "onyx",
    } = options;

    this.stop();
    const token = this._activeToken;
    const spokenText = formatTextForSpeech(rawText);
    if (!spokenText) return;

    // Path 1: Optional OpenAI studio neural TTS if user provided an API key
    const trimmedKey = String(openAiKey || "").trim();
    if (trimmedKey) {
      try {
        await this._speakOpenAI(spokenText, trimmedKey, openAiVoice, rate, token);
        return;
      } catch (err) {
        if (token !== this._activeToken) return;
        console.warn("OpenAI TTS failed, falling back to browser voice:", err);
      }
    }

    // Path 2: Best ranked browser SpeechSynthesis voice
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      this.onEnd();
      return;
    }

    const voices = await waitForSpeechVoices(1200);
    if (token !== this._activeToken) return;

    const chosenVoice = pickBestVoice(voices, voiceUri);
    const chunks = splitIntoSpeechChunks(rawText);
    if (chunks.length === 0) {
      this.onEnd();
      return;
    }

    this.onStart();
    let idx = 0;

    const speakNextChunk = () => {
      if (token !== this._activeToken) return;
      if (idx >= chunks.length) {
        this.onEnd();
        return;
      }
      const utter = new SpeechSynthesisUtterance(chunks[idx]);
      if (chosenVoice) utter.voice = chosenVoice;
      utter.lang = chosenVoice?.lang || "en-US";
      utter.rate = Number(rate) || 1.0;
      utter.pitch = 1.0;

      utter.onend = () => {
        if (token !== this._activeToken) return;
        idx += 1;
        speakNextChunk();
      };
      utter.onerror = () => {
        if (token !== this._activeToken) return;
        this.onError();
        this.onEnd();
      };

      window.speechSynthesis.speak(utter);
    };

    speakNextChunk();
  }

  async _speakOpenAI(text, apiKey, voice, rate, token) {
    this.onStart();
    const response = await fetch("https://api.openai.com/v1/audio/speech", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "gpt-4o-mini-tts",
        voice: voice || "onyx",
        input: text,
        speed: Math.min(1.5, Math.max(0.75, Number(rate) || 1.0)),
        response_format: "mp3",
      }),
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const blob = await response.blob();
    if (token !== this._activeToken) return;

    const url = URL.createObjectURL(blob);
    this._currentAudioUrl = url;
    const audio = new Audio(url);
    this._currentAudio = audio;

    await new Promise((resolve, reject) => {
      audio.onended = () => {
        if (token === this._activeToken) this.onEnd();
        resolve();
      };
      audio.onerror = () => {
        reject(new Error("Audio playback failed"));
      };
      audio.play().catch(reject);
    });
  }
}
