import {
  QUESTIONS_BANK,
  DIFFICULTY_OPTIONS,
  PERSONA_OPTIONS,
  ROLE_OPTIONS,
  STRICTNESS_OPTIONS,
} from "./questions_bank.js";
import { normalizeAstroTranscript, scoreResponse } from "./rubric_engine.js";
import {
  buildQuestionPrompt,
  validateImportedQuestions,
} from "./llm_prompt_builder.js";
import {
  JudgeVoicePlayer,
  getRankedVoices,
  hasOnlyLegacyRoboticVoices,
  pickBestVoice,
  waitForSpeechVoices,
} from "./tts_engine.js?v=20261216b";

const STORAGE_KEY = "judge_lab_strong_lens_history_v1";
const CUSTOM_QUESTIONS_KEY = "judge_lab_custom_questions_v1";
const VOICE_PREFS_KEY = "judge_lab_voice_prefs_v1";

// DOM Elements
const els = {
  bankCountLabel: document.getElementById("bank-count-label"),
  filteredCountTag: document.getElementById("filtered-count-tag"),
  difficultySelect: document.getElementById("difficulty-select"),
  personaSelect: document.getElementById("persona-select"),
  strictnessSelect: document.getElementById("strictness-select"),
  roleSelect: document.getElementById("role-select"),
  modeSelect: document.getElementById("mode-select"),
  timerSelect: document.getElementById("timer-select"),
  ttsToggle: document.getElementById("tts-toggle"),
  normToggle: document.getElementById("norm-toggle"),
  startSessionBtn: document.getElementById("start-session-btn"),
  startMockBtn: document.getElementById("start-mock-btn"),
  qDiffBadge: document.getElementById("q-diff-badge"),
  qPersonaBadge: document.getElementById("q-persona-badge"),
  qRoleBadge: document.getElementById("q-role-badge"),
  qTopicBadge: document.getElementById("q-topic-badge"),
  roundCounter: document.getElementById("round-counter"),
  countdownPill: document.getElementById("countdown-pill"),
  questionIdLabel: document.getElementById("question-id-label"),
  questionText: document.getElementById("question-text"),
  followupBanner: document.getElementById("followup-banner"),
  followupBannerNote: document.getElementById("followup-banner-note"),
  speakBtn: document.getElementById("speak-btn"),
  stopSpeakBtn: document.getElementById("stop-speak-btn"),
  prevQBtn: document.getElementById("prev-q-btn"),
  nextQBtn: document.getElementById("next-q-btn"),
  micSupportBadge: document.getElementById("mic-support-badge"),
  elapsedClock: document.getElementById("elapsed-clock"),
  recordBtn: document.getElementById("record-btn"),
  recordBtnLabel: document.getElementById("record-btn-label"),
  normalizeNowBtn: document.getElementById("normalize-now-btn"),
  clearAnswerBtn: document.getElementById("clear-answer-btn"),
  interimBox: document.getElementById("interim-box"),
  answerTextarea: document.getElementById("answer-textarea"),
  liveWordStats: document.getElementById("live-word-stats"),
  submitAnswerBtn: document.getElementById("submit-answer-btn"),
  scorecardPanel: document.getElementById("scorecard-panel"),
  overallScoreCircle: document.getElementById("overall-score-circle"),
  overallScoreNum: document.getElementById("overall-score-num"),
  readinessTier: document.getElementById("readiness-tier"),
  scorecardSubtitle: document.getElementById("scorecard-subtitle"),
  pacingChips: document.getElementById("pacing-chips"),
  subAccVal: document.getElementById("sub-acc-val"),
  subAccBar: document.getElementById("sub-acc-bar"),
  subEviVal: document.getElementById("sub-evi-val"),
  subEviBar: document.getElementById("sub-evi-bar"),
  subRigVal: document.getElementById("sub-rig-val"),
  subRigBar: document.getElementById("sub-rig-bar"),
  subComVal: document.getElementById("sub-com-val"),
  subComBar: document.getElementById("sub-com-bar"),
  strengthsList: document.getElementById("strengths-list"),
  gapsList: document.getElementById("gaps-list"),
  followupCard: document.getElementById("followup-card"),
  followupPromptText: document.getElementById("followup-prompt-text"),
  answerFollowupBtn: document.getElementById("answer-followup-btn"),
  goldDrawer: document.getElementById("gold-drawer"),
  goldAnswerText: document.getElementById("gold-answer-text"),
  goldAnchorsChips: document.getElementById("gold-anchors-chips"),
  retryQuestionBtn: document.getElementById("retry-question-btn"),
  advanceNextBtn: document.getElementById("advance-next-btn"),
  mockSummaryPanel: document.getElementById("mock-summary-panel"),
  mockSummaryTitle: document.getElementById("mock-summary-title"),
  mockSummaryCopy: document.getElementById("mock-summary-copy"),
  mockBreakdownGrid: document.getElementById("mock-breakdown-grid"),
  restartMockBtn: document.getElementById("restart-mock-btn"),
  trendChartContainer: document.getElementById("trend-chart-container"),
  trendStatsLine: document.getElementById("trend-stats-line"),
  categoryBreakdownList: document.getElementById("category-breakdown-list"),
  historyTableWrap: document.getElementById("history-table-wrap"),
  clearHistoryBtn: document.getElementById("clear-history-btn"),
  exportCsvBtn: document.getElementById("export-csv-btn"),
  exportJsonBtn: document.getElementById("export-json-btn"),
  customCountPill: document.getElementById("custom-count-pill"),
  genDiffSelect: document.getElementById("gen-diff-select"),
  genCountSelect: document.getElementById("gen-count-select"),
  genPersonaSelect: document.getElementById("gen-persona-select"),
  genRoleSelect: document.getElementById("gen-role-select"),
  genTopicInput: document.getElementById("gen-topic-input"),
  copyLlmPromptBtn: document.getElementById("copy-llm-prompt-btn"),
  previewLlmPromptBtn: document.getElementById("preview-llm-prompt-btn"),
  promptCopyStatus: document.getElementById("prompt-copy-status"),
  llmPromptPreview: document.getElementById("llm-prompt-preview"),
  llmJsonInput: document.getElementById("llm-json-input"),
  importJsonBtn: document.getElementById("import-json-btn"),
  exportCustomJsonBtn: document.getElementById("export-custom-json-btn"),
  clearCustomQuestionsBtn: document.getElementById("clear-custom-questions-btn"),
  importStatusBanner: document.getElementById("import-status-banner"),
  settingsOpenBtn: document.getElementById("settings-open-btn"),
  settingsCloseBtn: document.getElementById("settings-close-btn"),
  settingsDoneBtn: document.getElementById("settings-done-btn"),
  settingsModal: document.getElementById("settings-modal"),
  openHistoryBtn: document.getElementById("open-history-btn"),
  modalTabs: Array.from(document.querySelectorAll(".modal-tab")),
  modalPanes: Array.from(document.querySelectorAll(".modal-pane")),
  voiceSelect: document.getElementById("voice-select"),
  voiceRateSelect: document.getElementById("voice-rate-select"),
  testVoiceBtn: document.getElementById("test-voice-btn"),
  voiceQualityHint: document.getElementById("voice-quality-hint"),
  openaiTtsKey: document.getElementById("openai-tts-key"),
  openaiTtsVoice: document.getElementById("openai-tts-voice"),
};

function loadCustomQuestions() {
  try {
    const raw = localStorage.getItem(CUSTOM_QUESTIONS_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveCustomQuestions() {
  try {
    localStorage.setItem(CUSTOM_QUESTIONS_KEY, JSON.stringify(state.customQuestions));
  } catch {
    // Ignore quota errors cleanly
  }
}

function getAllQuestions() {
  return [...QUESTIONS_BANK, ...state.customQuestions];
}

// App State
const initialCustom = loadCustomQuestions();
const state = {
  customQuestions: initialCustom,
  filteredQuestions: [...QUESTIONS_BANK, ...initialCustom],
  currentIdx: 0,
  currentQuestion: QUESTIONS_BANK[0],
  isFollowUpMode: false,
  mockQueue: [],
  mockPos: 0,
  mockResults: [],
  isRecording: false,
  recognition: null,
  recordStartMs: 0,
  elapsedSeconds: 0,
  elapsedTimerId: null,
  countdownRemaining: 0,
  countdownTimerId: null,
  history: loadHistory(),
};

function loadHistory() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveHistory() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.history.slice(-100)));
  } catch {
    // Ignore quota errors cleanly
  }
}

function formatClock(totalSeconds) {
  const s = Math.max(0, Math.floor(totalSeconds));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

function getFilteredQuestions() {
  const allQuestions = getAllQuestions();
  const diff = els.difficultySelect.value;
  const persona = els.personaSelect.value;
  const role = els.roleSelect.value;

  let matches = allQuestions.filter((q) => {
    const okDiff = diff === "all" || q.difficulty === diff;
    const okPers = persona === "all" || q.persona === persona;
    const okRole = role === "full_team" || q.role === role || q.role === "all";
    return okDiff && okPers && okRole;
  });

  // Fallback gracefully if an ultra-narrow filter triple yields 0 items
  if (matches.length === 0) {
    matches = allQuestions.filter((q) => {
      const okDiff = diff === "all" || q.difficulty === diff;
      const okPers = persona === "all" || q.persona === persona;
      return okDiff && okPers;
    });
  }
  if (matches.length === 0) {
    matches = [...allQuestions];
  }
  return matches;
}

function updateFilterState(preserveId = true) {
  const prevId = state.currentQuestion?.id;
  state.filteredQuestions = getFilteredQuestions();
  els.filteredCountTag.textContent = `${state.filteredQuestions.length} MATCH`;

  if (preserveId && prevId) {
    const found = state.filteredQuestions.findIndex((q) => q.id === prevId);
    if (found !== -1) {
      state.currentIdx = found;
      return;
    }
  }
  state.currentIdx = 0;
  loadQuestion(state.filteredQuestions[0], false);
}

// Speech Synthesis & Natural Judge Voice
const voicePlayer = new JudgeVoicePlayer({
  onStart: () => {
    els.stopSpeakBtn.hidden = false;
  },
  onEnd: () => {
    els.stopSpeakBtn.hidden = true;
  },
  onError: () => {
    els.stopSpeakBtn.hidden = true;
  },
});

function loadVoicePrefs() {
  try {
    const raw = localStorage.getItem(VOICE_PREFS_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

function saveVoicePrefs() {
  try {
    localStorage.setItem(
      VOICE_PREFS_KEY,
      JSON.stringify({
        voiceUri: els.voiceSelect.value,
        rate: els.voiceRateSelect.value,
        openAiKey: els.openaiTtsKey.value.trim(),
        openAiVoice: els.openaiTtsVoice.value,
      })
    );
  } catch {
    // Ignore storage errors cleanly
  }
}

function updateVoiceQualityHint(rawVoices) {
  const apiKey = els.openaiTtsKey.value.trim();
  if (apiKey) {
    els.voiceQualityHint.className = "voice-hint";
    els.voiceQualityHint.textContent = `Studio AI voice active (${els.openaiTtsVoice.options[els.openaiTtsVoice.selectedIndex]?.text || els.openaiTtsVoice.value}).`;
    return;
  }

  const chosen = pickBestVoice(rawVoices, els.voiceSelect.value);
  if (!chosen) {
    els.voiceQualityHint.className = "voice-hint warn";
    els.voiceQualityHint.textContent =
      "No browser speech voices detected. Open in Chrome/Edge or paste an optional OpenAI API key below.";
    return;
  }

  if (hasOnlyLegacyRoboticVoices(rawVoices)) {
    els.voiceQualityHint.className = "voice-hint warn";
    els.voiceQualityHint.textContent = `Active: ${chosen.name} (legacy OS voice). Open in Microsoft Edge for free Online (Natural) voices, Chrome for Google US English, or add an optional OpenAI key below.`;
  } else {
    els.voiceQualityHint.className = "voice-hint";
    els.voiceQualityHint.textContent = `Active voice: ${chosen.name} (${chosen.lang})`;
  }
}

async function initVoiceSelector() {
  const prefs = loadVoicePrefs();
  if (prefs.rate) els.voiceRateSelect.value = prefs.rate;
  if (prefs.openAiKey) els.openaiTtsKey.value = prefs.openAiKey;
  if (prefs.openAiVoice) els.openaiTtsVoice.value = prefs.openAiVoice;

  const voices = await waitForSpeechVoices(1200);
  const ranked = getRankedVoices(voices);
  const targetVal = prefs.voiceUri || els.voiceSelect.value || "auto";

  const bestLabel = ranked[0] ? `Auto (${ranked[0].name})` : "Auto (Best Natural Voice)";
  const optionsHtml = [
    `<option value="auto">${escapeHtml(bestLabel)}</option>`,
    ...ranked.map(
      (v) =>
        `<option value="${escapeHtml(v.voiceURI)}">${escapeHtml(v.name)} (${escapeHtml(v.lang)})</option>`
    ),
  ];
  els.voiceSelect.innerHTML = optionsHtml.join("");
  if ([...els.voiceSelect.options].some((o) => o.value === targetVal)) {
    els.voiceSelect.value = targetVal;
  }
  updateVoiceQualityHint(voices);
}

function stopSpeaking() {
  voicePlayer.stop();
}

function speakText(text) {
  voicePlayer.speak(text, {
    voiceUri: els.voiceSelect.value,
    rate: Number(els.voiceRateSelect.value || 1.0),
    openAiKey: els.openaiTtsKey.value,
    openAiVoice: els.openaiTtsVoice.value,
  });
}

// Countdown Timer
function stopCountdown() {
  if (state.countdownTimerId) {
    clearInterval(state.countdownTimerId);
    state.countdownTimerId = null;
  }
}

function resetAndStartCountdown() {
  stopCountdown();
  const secs = Number(els.timerSelect.value || 0);
  if (secs <= 0) {
    els.countdownPill.hidden = true;
    return;
  }
  state.countdownRemaining = secs;
  els.countdownPill.hidden = false;
  els.countdownPill.classList.remove("warning", "expired");
  els.countdownPill.textContent = formatClock(state.countdownRemaining);

  state.countdownTimerId = setInterval(() => {
    state.countdownRemaining -= 1;
    els.countdownPill.textContent = formatClock(state.countdownRemaining);
    if (state.countdownRemaining <= 15 && state.countdownRemaining > 0) {
      els.countdownPill.classList.add("warning");
    }
    if (state.countdownRemaining <= 0) {
      stopCountdown();
      els.countdownPill.classList.remove("warning");
      els.countdownPill.classList.add("expired");
      els.countdownPill.textContent = "00:00 TIME";
    }
  }, 1000);
}

// Question Stage Renderer
function loadQuestion(question, isFollowUp = false) {
  if (!question) return;
  stopRecordingIfActive();
  stopSpeaking();

  state.currentQuestion = question;
  state.isFollowUpMode = isFollowUp;

  els.qDiffBadge.textContent = DIFFICULTY_OPTIONS[question.difficulty] || question.difficulty;
  els.qDiffBadge.className = `mini-tag ${
    question.difficulty === "adversarial"
      ? "tag-danger"
      : question.difficulty === "hard"
        ? "tag-warn"
        : "tag-clean"
  }`;
  els.qPersonaBadge.textContent = PERSONA_OPTIONS[question.persona] || question.persona;
  els.qRoleBadge.textContent = ROLE_OPTIONS[question.role] || question.role;
  els.qTopicBadge.textContent = question.topic;

  if (els.modeSelect.value === "mock5" && state.mockQueue.length > 0) {
    els.roundCounter.textContent = `MOCK · ${state.mockPos + 1} / ${state.mockQueue.length}`;
  } else {
    els.roundCounter.textContent = `DRILL · ${state.currentIdx + 1} / ${state.filteredQuestions.length}`;
  }

  const activeText = isFollowUp ? question.follow_up_prompt : question.question_text;
  els.questionIdLabel.textContent = isFollowUp
    ? `FOLLOW-UP · ${question.id}`
    : `${question.id}`;
  els.questionText.textContent = activeText;
  els.followupBanner.hidden = !isFollowUp;
  if (isFollowUp) {
    els.followupBannerNote.textContent = `Probing deeper on ${question.topic} based on your previous answer.`;
  }

  // Clear transcript & keep post-submission breakdown hidden until submit
  els.answerTextarea.value = "";
  els.interimBox.textContent = "";
  state.elapsedSeconds = 0;
  els.elapsedClock.textContent = "00:00";
  updateLiveWordStats();
  els.scorecardPanel.hidden = true;
  if (els.modeSelect.value !== "mock5") {
    els.mockSummaryPanel.hidden = true;
  }
  els.goldDrawer.open = false;

  resetAndStartCountdown();

  if (els.ttsToggle.checked) {
    speakText(activeText);
  }
}

function startMockRound() {
  els.modeSelect.value = "mock5";
  const pool = [...getFilteredQuestions()];
  // Fisher-Yates shuffle
  for (let i = pool.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  state.mockQueue = pool.slice(0, Math.min(5, pool.length));
  state.mockPos = 0;
  state.mockResults = [];
  els.mockSummaryPanel.hidden = true;
  loadQuestion(state.mockQueue[0], false);
}

// Microphone & Web Speech API
function initSpeechRecognition() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    els.micSupportBadge.textContent = "Type Answer (No STT)";
    els.micSupportBadge.classList.add("unavailable");
    els.recordBtn.disabled = true;
    els.interimBox.textContent = "";
    return;
  }

  els.micSupportBadge.textContent = "Mic Ready";
  els.micSupportBadge.classList.add("ready");

  const rec = new SpeechRec();
  rec.continuous = true;
  rec.interimResults = true;
  rec.lang = "en-US";

  rec.onresult = (event) => {
    let interimText = "";
    let newFinalText = "";
    for (let i = event.resultIndex; i < event.results.length; i += 1) {
      const piece = event.results[i][0].transcript;
      if (event.results[i].isFinal) {
        newFinalText += `${piece} `;
      } else {
        interimText += piece;
      }
    }

    if (newFinalText) {
      const combined = `${els.answerTextarea.value} ${newFinalText}`.trim();
      els.answerTextarea.value = els.normToggle.checked
        ? normalizeAstroTranscript(combined)
        : combined;
      updateLiveWordStats();
    }

    els.interimBox.textContent = interimText
      ? `Listening: "${interimText.trim()}"`
      : "Listening… speak clearly at normal pacing.";
  };

  rec.onerror = (event) => {
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      els.micSupportBadge.textContent = "Mic Permission Denied — Type Instead";
      els.micSupportBadge.classList.remove("ready");
      els.micSupportBadge.classList.add("unavailable");
    }
    els.interimBox.textContent = `Microphone notice (${event.error}). You can type or edit your answer below.`;
    stopRecordingIfActive();
  };

  rec.onend = () => {
    // Only stop UI if user clicked stop or fatal error; keep clock clean
    if (state.isRecording) {
      // Attempt seamless restart during natural speech pauses in Chrome
      try {
        rec.start();
      } catch {
        stopRecordingIfActive();
      }
    }
  };

  state.recognition = rec;
}

function startRecording() {
  if (!state.recognition || state.isRecording) return;
  stopSpeaking(); // Ensure judge TTS doesn't feed into mic
  state.isRecording = true;
  state.recordStartMs = Date.now() - state.elapsedSeconds * 1000;
  els.recordBtn.classList.add("recording");
  els.recordBtnLabel.textContent = "Recording…";
  els.recordBtnLabel.hidden = false;
  els.interimBox.textContent = "Listening… speak clearly at ~130–150 words/min.";

  state.elapsedTimerId = setInterval(() => {
    state.elapsedSeconds = (Date.now() - state.recordStartMs) / 1000;
    els.elapsedClock.textContent = formatClock(state.elapsedSeconds);
  }, 250);

  try {
    state.recognition.start();
  } catch {
    // Already started
  }
}

function stopRecordingIfActive() {
  if (!state.isRecording) return;
  state.isRecording = false;
  if (state.elapsedTimerId) {
    clearInterval(state.elapsedTimerId);
    state.elapsedTimerId = null;
  }
  els.recordBtn.classList.remove("recording");
  els.recordBtnLabel.textContent = "Start Recording";
  els.recordBtnLabel.hidden = true;
  els.interimBox.textContent = "Recording stopped. Click Submit Response when ready.";
  if (state.recognition) {
    try {
      state.recognition.stop();
    } catch {
      // Ignore
    }
  }
}

function updateLiveWordStats() {
  const txt = els.answerTextarea.value.trim();
  const count = txt ? txt.split(/\s+/).length : 0;
  const est = Math.round((count / 140) * 60);
  els.liveWordStats.textContent = `${count} words · ~${est}s`;
}

// Grading & Scorecard Rendering
function handleSubmitAnswer() {
  stopRecordingIfActive();
  stopCountdown();
  stopSpeaking();

  if (els.normToggle.checked) {
    els.answerTextarea.value = normalizeAstroTranscript(els.answerTextarea.value);
    updateLiveWordStats();
  }

  const strictness = els.strictnessSelect.value;
  const result = scoreResponse({
    question: state.currentQuestion,
    transcript: els.answerTextarea.value,
    strictness,
    speakingSeconds: state.elapsedSeconds,
  });

  renderScorecard(result, strictness);

  const attempt = {
    timestamp: new Date().toISOString(),
    questionId: state.currentQuestion.id,
    topic: state.currentQuestion.topic,
    difficulty: state.currentQuestion.difficulty,
    persona: state.currentQuestion.persona,
    role: state.currentQuestion.role,
    isFollowUp: state.isFollowUpMode,
    strictness,
    overallScore: result.overallScore,
    awardTier: result.awardTier,
    subScores: result.subScores,
    wordCount: result.pacingStats.wordCount,
    fillerCount: result.pacingStats.fillerCount,
    transcript: result.normalizedTranscript,
  };
  state.history.push(attempt);
  saveHistory();
  renderHistoryDashboard();

  // Track Mock 5-Question Round
  if (els.modeSelect.value === "mock5" && state.mockQueue.length > 0 && !state.isFollowUpMode) {
    const existingIdx = state.mockResults.findIndex((r) => r.questionId === attempt.questionId);
    if (existingIdx !== -1) {
      state.mockResults[existingIdx] = attempt;
    } else {
      state.mockResults.push(attempt);
    }
    if (state.mockResults.length >= state.mockQueue.length) {
      renderMockRoundSummary();
    }
  }
}

function renderScorecard(result, strictness) {
  els.scorecardPanel.hidden = false;
  els.overallScoreNum.textContent = String(result.overallScore);
  els.overallScoreCircle.className = `score-circle ${
    result.overallScore >= 75 ? "" : result.overallScore >= 55 ? "mid" : "low"
  }`;
  els.readinessTier.textContent = result.awardTier;
  els.scorecardSubtitle.textContent = `Graded on ${state.currentQuestion.id} under ${STRICTNESS_OPTIONS[strictness]} strictness.`;

  // Pacing chips
  const ps = result.pacingStats;
  els.pacingChips.innerHTML = `
    <span class="chip ${ps.wordCount >= 55 && ps.wordCount <= 175 ? "good" : "warn"}">${ps.wordCount} words</span>
    <span class="chip">~${ps.actualSeconds}s (${ps.wpm} wpm)</span>
    <span class="chip ${ps.fillerCount <= 2 ? "good" : "warn"}">${ps.fillerCount} fillers (${Math.round(ps.fillerRatio * 100)}%)</span>
  `;

  // Sub-scores
  const { accuracy, evidence, rigor, communication } = result.subScores;
  els.subAccVal.textContent = `${accuracy}%`;
  els.subAccBar.style.width = `${accuracy}%`;
  els.subEviVal.textContent = `${evidence}%`;
  els.subEviBar.style.width = `${evidence}%`;
  els.subRigVal.textContent = `${rigor}%`;
  els.subRigBar.style.width = `${rigor}%`;
  els.subComVal.textContent = `${communication}%`;
  els.subComBar.style.width = `${communication}%`;

  // Strengths
  if (result.strengths.length === 0) {
    els.strengthsList.innerHTML = "<li>No core rubric concepts or quantitative anchors detected yet — check the gold-standard structure below.</li>";
  } else {
    els.strengthsList.innerHTML = result.strengths
      .map((s) => {
        const quote = s.quote ? `<br><span class="quote-snippet">Matched: "${escapeHtml(s.quote)}"</span>` : "";
        return `<li><strong>${escapeHtml(s.category)}:</strong> ${escapeHtml(s.label)}${quote}</li>`;
      })
      .join("");
  }

  // Gaps
  if (result.gaps.length === 0) {
    els.gapsList.innerHTML = "<li>All required concepts, quantitative anchors, and scientific caveats were addressed clearly!</li>";
  } else {
    els.gapsList.innerHTML = result.gaps
      .map((g) => `<li><strong>${escapeHtml(g.category)}:</strong> ${escapeHtml(g.label)}</li>`)
      .join("");
  }

  // Follow-up Challenge
  els.followupCard.hidden = false;
  els.followupPromptText.textContent = result.followUpPrompt;
  els.answerFollowupBtn.textContent = result.triggerFollowUp ? "Answer Follow-Up Now" : "Practice Follow-Up Anyway";

  // Gold-Standard Defense Drawer
  els.goldAnswerText.textContent = state.currentQuestion.model_answer;
  els.goldAnchorsChips.innerHTML = (state.currentQuestion.quantitative_anchors || [])
    .map((a) => `<span class="chip good">${escapeHtml(a.display)}</span>`)
    .join("");

  els.scorecardPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderMockRoundSummary() {
  els.mockSummaryPanel.hidden = false;
  const avg = Math.round(
    state.mockResults.reduce((acc, r) => acc + r.overallScore, 0) / state.mockResults.length
  );
  els.mockSummaryTitle.textContent = `5-Question Mock Round Average: ${avg} / 100`;

  const byPersona = {};
  for (const r of state.mockResults) {
    byPersona[r.persona] = byPersona[r.persona] || [];
    byPersona[r.persona].push(r.overallScore);
  }
  let weakestPersona = null;
  let weakestAvg = 101;
  for (const [p, arr] of Object.entries(byPersona)) {
    const m = arr.reduce((a, b) => a + b, 0) / arr.length;
    if (m < weakestAvg) {
      weakestAvg = m;
      weakestPersona = p;
    }
  }

  els.mockSummaryCopy.textContent = weakestPersona
    ? `Lowest round area: ${PERSONA_OPTIONS[weakestPersona]} (${Math.round(weakestAvg)}/100 avg). Review missing quantitative anchors and exploratory caveats before your next mock round.`
    : "Great mock round! Export your log or run another set of 5 questions.";

  els.mockBreakdownGrid.innerHTML = state.mockResults
    .map(
      (r, idx) => `
      <div class="mock-q-tile">
        <span class="eyebrow">Q${idx + 1} · ${escapeHtml(r.questionId)}</span>
        <div style="font:700 18px Manrope;margin:4px 0;">${r.overallScore} / 100</div>
        <div class="muted-small">${escapeHtml(r.topic)}</div>
      </div>`
    )
    .join("");
}

function renderHistoryDashboard() {
  const hist = state.history;
  if (hist.length === 0) {
    els.trendChartContainer.innerHTML = `<span class="muted-small">Score sparkline will appear after your first graded attempt.</span>`;
    els.trendStatsLine.textContent = "No graded attempts yet.";
    els.categoryBreakdownList.innerHTML = `<p class="muted-small">Complete a question to see persona &amp; category averages.</p>`;
    els.historyTableWrap.innerHTML = `<p class="muted-small">Your graded responses are automatically saved locally in this browser.</p>`;
    return;
  }

  // Sparkline SVG across last 15 attempts
  const recent = hist.slice(-15);
  const w = 360;
  const h = 72;
  const pad = 8;
  const pts = recent
    .map((item, i) => {
      const x = recent.length === 1 ? w / 2 : pad + (i / (recent.length - 1)) * (w - 2 * pad);
      const y = h - pad - (item.overallScore / 100) * (h - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  els.trendChartContainer.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="72" aria-label="Score trend chart">
      <line x1="0" y1="${h - pad - 0.75 * (h - 2 * pad)}" x2="${w}" y2="${h - pad - 0.75 * (h - 2 * pad)}" stroke="#dce7e0" stroke-dasharray="4 4" />
      <polyline fill="none" stroke="#176b58" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" points="${pts}" />
      ${recent
        .map((item, i) => {
          const x = recent.length === 1 ? w / 2 : pad + (i / (recent.length - 1)) * (w - 2 * pad);
          const y = h - pad - (item.overallScore / 100) * (h - 2 * pad);
          return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.5" fill="#176b58"><title>${escapeHtml(item.questionId)}: ${item.overallScore}/100</title></circle>`;
        })
        .join("")}
    </svg>
  `;

  const avg = Math.round(hist.reduce((acc, item) => acc + item.overallScore, 0) / hist.length);
  const best = Math.max(...hist.map((i) => i.overallScore));
  els.trendStatsLine.textContent = `${hist.length} attempts · Mean ${avg}/100 · Best ${best}/100`;

  // Persona breakdown
  const grouped = {};
  for (const item of hist) {
    grouped[item.persona] = grouped[item.persona] || [];
    grouped[item.persona].push(item.overallScore);
  }
  els.categoryBreakdownList.innerHTML = Object.entries(PERSONA_OPTIONS)
    .map(([key, label]) => {
      const vals = grouped[key] || [];
      const mean = vals.length ? Math.round(vals.reduce((a, b) => a + b, 0) / vals.length) : 0;
      return `
        <div class="cat-row">
          <span>${escapeHtml(label.replace(" Domain Specialist", "").replace(" Researcher", "").replace(" Judge", ""))}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${mean}%"></div></div>
          <strong style="font-family:'DM Mono',monospace;font-size:11px;">${vals.length ? `${mean}%` : "—"}</strong>
        </div>`;
    })
    .join("");

  // Recent Table
  const rowsHtml = [...hist]
    .reverse()
    .slice(0, 10)
    .map(
      (item) => `
      <tr>
        <td><strong>${escapeHtml(item.questionId)}</strong>${item.isFollowUp ? " (Follow-Up)" : ""}</td>
        <td>${escapeHtml(item.topic)}</td>
        <td>${escapeHtml(PERSONA_OPTIONS[item.persona] || item.persona)}</td>
        <td>${escapeHtml(item.strictness)}</td>
        <td><strong>${item.overallScore}/100</strong></td>
        <td>${escapeHtml(item.awardTier)}</td>
      </tr>`
    )
    .join("");

  els.historyTableWrap.innerHTML = `
    <table class="history-table">
      <thead>
        <tr>
          <th>Question</th>
          <th>Topic</th>
          <th>Persona</th>
          <th>Strictness</th>
          <th>Score</th>
          <th>Tier</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function downloadFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function exportJson() {
  downloadFile(
    "judge_simulator_practice_log.json",
    JSON.stringify(state.history, null, 2),
    "application/json"
  );
}

function exportCsv() {
  const headers = [
    "timestamp",
    "questionId",
    "topic",
    "difficulty",
    "persona",
    "role",
    "isFollowUp",
    "strictness",
    "overallScore",
    "awardTier",
    "accuracy",
    "evidence",
    "rigor",
    "communication",
    "wordCount",
    "fillerCount",
  ];
  const lines = [headers.join(",")];
  for (const row of state.history) {
    const vals = [
      row.timestamp,
      row.questionId,
      `"${String(row.topic).replace(/"/g, '""')}"`,
      row.difficulty,
      row.persona,
      row.role,
      row.isFollowUp,
      row.strictness,
      row.overallScore,
      `"${String(row.awardTier).replace(/"/g, '""')}"`,
      row.subScores?.accuracy ?? "",
      row.subScores?.evidence ?? "",
      row.subScores?.rigor ?? "",
      row.subScores?.communication ?? "",
      row.wordCount,
      row.fillerCount,
    ];
    lines.push(vals.join(","));
  }
  downloadFile("judge_simulator_practice_log.csv", lines.join("\n"), "text/csv;charset=utf-8");
}

function goToNextQuestion() {
  if (els.modeSelect.value === "mock5" && state.mockQueue.length > 0) {
    if (state.mockPos + 1 < state.mockQueue.length) {
      state.mockPos += 1;
      loadQuestion(state.mockQueue[state.mockPos], false);
    } else {
      renderMockRoundSummary();
    }
    return;
  }
  state.currentIdx = (state.currentIdx + 1) % state.filteredQuestions.length;
  loadQuestion(state.filteredQuestions[state.currentIdx], false);
}

function goToPrevQuestion() {
  if (els.modeSelect.value === "mock5" && state.mockQueue.length > 0) {
    state.mockPos = Math.max(0, state.mockPos - 1);
    loadQuestion(state.mockQueue[state.mockPos], false);
    return;
  }
  state.currentIdx =
    (state.currentIdx - 1 + state.filteredQuestions.length) % state.filteredQuestions.length;
  loadQuestion(state.filteredQuestions[state.currentIdx], false);
}

function activateModalTab(tabId) {
  for (const tabBtn of els.modalTabs) {
    const isMatch = tabBtn.dataset.tab === tabId;
    tabBtn.classList.toggle("active", isMatch);
  }
  for (const pane of els.modalPanes) {
    const isMatch = pane.id === tabId;
    pane.classList.toggle("active", isMatch);
    pane.hidden = !isMatch;
  }
}

function openSettingsModal(defaultTab = "tab-setup") {
  activateModalTab(defaultTab);
  els.settingsModal.hidden = false;
}

function closeSettingsModal() {
  els.settingsModal.hidden = true;
}

// Event Wiring
function wireEvents() {
  els.settingsOpenBtn.addEventListener("click", () => openSettingsModal("tab-setup"));
  els.settingsCloseBtn.addEventListener("click", closeSettingsModal);
  els.settingsDoneBtn.addEventListener("click", closeSettingsModal);
  els.openHistoryBtn.addEventListener("click", () => openSettingsModal("tab-history"));

  els.settingsModal.addEventListener("click", (event) => {
    if (event.target === els.settingsModal) {
      closeSettingsModal();
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !els.settingsModal.hidden) {
      closeSettingsModal();
    }
  });

  for (const tabBtn of els.modalTabs) {
    tabBtn.addEventListener("click", () => activateModalTab(tabBtn.dataset.tab));
  }

  const refreshVoiceSettings = () => {
    saveVoicePrefs();
    updateVoiceQualityHint(window.speechSynthesis?.getVoices?.() || []);
  };
  els.voiceSelect.addEventListener("change", refreshVoiceSettings);
  els.voiceRateSelect.addEventListener("change", refreshVoiceSettings);
  els.openaiTtsKey.addEventListener("input", refreshVoiceSettings);
  els.openaiTtsVoice.addEventListener("change", refreshVoiceSettings);
  els.testVoiceBtn.addEventListener("click", () => {
    speakText(
      "Why did full randomization recover 98.8 percent recall under 2 times contrast shift when fixed dropped to 0 percent?"
    );
  });

  if ("speechSynthesis" in window) {
    window.speechSynthesis.addEventListener?.("voiceschanged", initVoiceSelector);
  }

  els.difficultySelect.addEventListener("change", () => updateFilterState(false));
  els.personaSelect.addEventListener("change", () => updateFilterState(false));
  els.roleSelect.addEventListener("change", () => updateFilterState(false));
  els.timerSelect.addEventListener("change", resetAndStartCountdown);
  els.modeSelect.addEventListener("change", () => {
    if (els.modeSelect.value === "mock5") {
      startMockRound();
    } else {
      els.mockSummaryPanel.hidden = true;
      loadQuestion(state.filteredQuestions[state.currentIdx], false);
    }
  });

  els.startSessionBtn.addEventListener("click", () => {
    els.modeSelect.value = "drill";
    els.mockSummaryPanel.hidden = true;
    const pool = getFilteredQuestions();
    state.filteredQuestions = pool;
    state.currentIdx = Math.floor(Math.random() * pool.length);
    loadQuestion(pool[state.currentIdx], false);
    closeSettingsModal();
  });

  els.startMockBtn.addEventListener("click", () => {
    startMockRound();
    closeSettingsModal();
  });
  els.restartMockBtn.addEventListener("click", startMockRound);

  els.prevQBtn.addEventListener("click", goToPrevQuestion);
  els.nextQBtn.addEventListener("click", goToNextQuestion);
  els.advanceNextBtn.addEventListener("click", goToNextQuestion);

  els.speakBtn.addEventListener("click", () => {
    const txt = state.isFollowUpMode
      ? state.currentQuestion.follow_up_prompt
      : state.currentQuestion.question_text;
    speakText(txt);
  });
  els.stopSpeakBtn.addEventListener("click", stopSpeaking);

  els.recordBtn.addEventListener("click", () => {
    if (state.isRecording) {
      stopRecordingIfActive();
    } else {
      startRecording();
    }
  });

  els.normalizeNowBtn.addEventListener("click", () => {
    els.answerTextarea.value = normalizeAstroTranscript(els.answerTextarea.value);
    updateLiveWordStats();
  });

  els.clearAnswerBtn.addEventListener("click", () => {
    stopRecordingIfActive();
    els.answerTextarea.value = "";
    state.elapsedSeconds = 0;
    els.elapsedClock.textContent = "00:00";
    updateLiveWordStats();
  });

  els.answerTextarea.addEventListener("input", updateLiveWordStats);
  els.submitAnswerBtn.addEventListener("click", handleSubmitAnswer);

  els.answerFollowupBtn.addEventListener("click", () => {
    loadQuestion(state.currentQuestion, true);
  });
  els.retryQuestionBtn.addEventListener("click", () => {
    loadQuestion(state.currentQuestion, state.isFollowUpMode);
  });

  els.clearHistoryBtn.addEventListener("click", () => {
    state.history = [];
    saveHistory();
    renderHistoryDashboard();
  });

  els.exportJsonBtn.addEventListener("click", exportJson);
  els.exportCsvBtn.addEventListener("click", exportCsv);

  // LLM Question Bank Expander events
  function getGeneratedPromptText() {
    return buildQuestionPrompt({
      difficulty: els.genDiffSelect.value,
      count: Number(els.genCountSelect.value),
      persona: els.genPersonaSelect.value,
      role: els.genRoleSelect.value,
      customTopic: els.genTopicInput.value,
      existingQuestions: getAllQuestions(),
    });
  }

  els.copyLlmPromptBtn.addEventListener("click", async () => {
    const promptText = getGeneratedPromptText();
    els.llmPromptPreview.value = promptText;
    try {
      await navigator.clipboard.writeText(promptText);
      els.promptCopyStatus.textContent = "Copied prompt to clipboard! Paste into Antigravity or any LLM.";
    } catch {
      els.llmPromptPreview.hidden = false;
      els.llmPromptPreview.select();
      els.promptCopyStatus.textContent = "Prompt displayed below—select & copy (Ctrl+C).";
    }
  });

  els.previewLlmPromptBtn.addEventListener("click", () => {
    const promptText = getGeneratedPromptText();
    els.llmPromptPreview.value = promptText;
    els.llmPromptPreview.hidden = !els.llmPromptPreview.hidden;
  });

  els.importJsonBtn.addEventListener("click", () => {
    const existingIds = new Set(getAllQuestions().map((q) => q.id));
    const { validQuestions, errors } = validateImportedQuestions(
      els.llmJsonInput.value,
      existingIds
    );

    if (errors.length > 0 && validQuestions.length === 0) {
      els.importStatusBanner.hidden = false;
      els.importStatusBanner.className = "import-status error";
      els.importStatusBanner.textContent = errors.join(" | ");
      return;
    }

    state.customQuestions.push(...validQuestions);
    saveCustomQuestions();
    refreshBankCounts();
    updateFilterState(true);
    els.llmJsonInput.value = "";

    els.importStatusBanner.hidden = false;
    els.importStatusBanner.className = "import-status";
    const warnSuffix = errors.length > 0 ? ` (Skipped ${errors.length} invalid item(s).)` : "";
    els.importStatusBanner.textContent = `Imported ${validQuestions.length} question(s): ${validQuestions
      .map((q) => q.id)
      .join(", ")}. Saved locally and ready to drill!${warnSuffix}`;

    if (validQuestions.length > 0) {
      loadQuestion(validQuestions[0], false);
    }
  });

  els.exportCustomJsonBtn.addEventListener("click", () => {
    if (state.customQuestions.length === 0) {
      els.importStatusBanner.hidden = false;
      els.importStatusBanner.className = "import-status error";
      els.importStatusBanner.textContent = "No custom imported questions yet to export.";
      return;
    }
    downloadFile(
      "custom_judge_questions.json",
      JSON.stringify(state.customQuestions, null, 2),
      "application/json"
    );
  });

  els.clearCustomQuestionsBtn.addEventListener("click", () => {
    state.customQuestions = [];
    saveCustomQuestions();
    refreshBankCounts();
    updateFilterState(false);
    els.importStatusBanner.hidden = false;
    els.importStatusBanner.className = "import-status";
    els.importStatusBanner.textContent = "Cleared browser-local custom questions.";
  });
}

function refreshBankCounts() {
  const total = getAllQuestions().length;
  els.bankCountLabel.textContent = `${total} QUESTIONS`;
  els.customCountPill.textContent = `${state.customQuestions.length} CUSTOM LOADED`;
}

// Initialize
async function init() {
  refreshBankCounts();
  initSpeechRecognition();
  wireEvents();
  await initVoiceSelector();
  updateFilterState(false);
  renderHistoryDashboard();
}

init();
