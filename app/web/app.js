/* ==========================================================================
   TF-1 Interactive Client-Side JavaScript Logic
   ========================================================================== */

const CATEGORY_META = {
  "World": { icon: "🌐", color: "var(--cat-world)", fillClass: "fill-world" },
  "Sports": { icon: "⚽", color: "var(--cat-sports)", fillClass: "fill-sports" },
  "Business": { icon: "📈", color: "var(--cat-business)", fillClass: "fill-business" },
  "Sci/Tech": { icon: "🔬", color: "var(--cat-tech)", fillClass: "fill-tech" }
};

const INDEX_TO_LABEL = {
  0: "World",
  1: "Sports",
  2: "Business",
  3: "Sci/Tech"
};

document.addEventListener("DOMContentLoaded", () => {
  // DOM Elements
  const headlineInput = document.getElementById("headlineInput");
  const charCounter = document.getElementById("charCounter");
  const classifyBtn = document.getElementById("classifyBtn");
  const clearBtn = document.getElementById("clearBtn");
  const btnText = document.getElementById("btnText");
  const btnSpinner = document.getElementById("btnSpinner");
  const resultsSection = document.getElementById("resultsSection");
  const latencyBadge = document.getElementById("latencyBadge");
  const flashcardBtns = document.querySelectorAll(".flashcard-btn");

  // LoRA DOM
  const loraPredLabel = document.getElementById("loraPredLabel");
  const loraCategoryIcon = document.getElementById("loraCategoryIcon");
  const loraConfidenceVal = document.getElementById("loraConfidenceVal");
  const loraProbBars = document.getElementById("loraProbBars");

  // Baseline DOM
  const baselinePredLabel = document.getElementById("baselinePredLabel");
  const baselineCategoryIcon = document.getElementById("baselineCategoryIcon");
  const baselineConfidenceVal = document.getElementById("baselineConfidenceVal");
  const baselineStatusBadge = document.getElementById("baselineStatusBadge");
  const baselineProbBars = document.getElementById("baselineProbBars");

  // Token Inspector DOM
  const tokensWrapper = document.getElementById("tokensWrapper");
  const tokenCountBadge = document.getElementById("tokenCountBadge");

  // Update Counters
  function updateCounters() {
    const text = headlineInput.value.trim();
    const chars = text.length;
    const words = text ? text.split(/\s+/).length : 0;
    charCounter.textContent = `${chars} chars | ${words} words`;
  }

  headlineInput.addEventListener("input", updateCounters);

  // Flashcards Click Handler
  flashcardBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      flashcardBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");

      const text = btn.getAttribute("data-text");
      headlineInput.value = text;
      updateCounters();

      // Trigger automatic classification
      runClassification(text);
    });
  });

  // Clear Button
  clearBtn.addEventListener("click", () => {
    headlineInput.value = "";
    updateCounters();
    flashcardBtns.forEach(b => b.classList.remove("active"));
    resultsSection.classList.add("hidden");
    headlineInput.focus();
  });

  // Manual Classify Button
  classifyBtn.addEventListener("click", () => {
    const text = headlineInput.value.trim();
    if (!text) {
      headlineInput.focus();
      return;
    }
    runClassification(text);
  });

  // Keyboard shortcut: Ctrl+Enter or Cmd+Enter to classify
  headlineInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      classifyBtn.click();
    }
  });

  // Main Classification API caller
  async function runClassification(text) {
    if (!text.trim()) return;

    // Set Loading state
    classifyBtn.disabled = true;
    btnText.textContent = "Analyzing...";
    btnSpinner.classList.remove("hidden");

    const startTime = performance.now();

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text })
      });

      if (!response.ok) {
        throw new Error(`Server error (${response.status})`);
      }

      const data = await response.json();
      const endTime = performance.now();
      const latency = Math.round(endTime - startTime);

      renderResults(data, latency);
    } catch (err) {
      console.error("Classification error:", err);
      // Non-blocking console warning
    } finally {
      classifyBtn.disabled = false;
      btnText.textContent = "🚀 Classify Article";
      btnSpinner.classList.add("hidden");
    }
  }

  // Render Result Cards
  function renderResults(data, clientLatency) {
    resultsSection.classList.remove("hidden");

    // Display Latency
    const latency = data.latency_ms ? data.latency_ms : clientLatency;
    latencyBadge.textContent = `⚡ Latency: ${latency} ms`;

    // 1. Render DistilBERT + LoRA
    const loraLabel = data.lora.predicted_label;
    const loraMeta = CATEGORY_META[loraLabel] || { icon: "🏷️", color: "#ffffff" };
    loraPredLabel.textContent = loraLabel;
    loraPredLabel.style.color = loraMeta.color;
    loraCategoryIcon.textContent = loraMeta.icon;
    loraConfidenceVal.textContent = `${data.lora.confidence.toFixed(1)}%`;

    renderProbBars(loraProbBars, data.lora.probabilities, loraLabel);

    // 2. Render TF-IDF Baseline
    const baseLabel = data.tfidf.predicted_label;
    const baseMeta = CATEGORY_META[baseLabel] || { icon: "🏷️", color: "#ffffff" };
    baselinePredLabel.textContent = baseLabel;
    baselinePredLabel.style.color = baseMeta.color;
    baselineCategoryIcon.textContent = baseMeta.icon;
    baselineConfidenceVal.textContent = `${data.tfidf.confidence.toFixed(1)}%`;

    const isMatch = loraLabel === baseLabel;
    baselineStatusBadge.textContent = isMatch ? "MATCH ✓" : "MISMATCH ✕";
    baselineStatusBadge.className = `status-badge ${isMatch ? 'match' : 'mismatch'}`;

    renderProbBars(baselineProbBars, data.tfidf.probabilities, baseLabel);

    // 3. Render Tokens Breakdown
    renderTokens(data.tokens);

    // Smooth scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // Render animated probability bars
  function renderProbBars(container, probsObj, topLabel) {
    container.innerHTML = "";
    const labels = ["World", "Sports", "Business", "Sci/Tech"];

    labels.forEach((lbl, idx) => {
      // Support both string label key ("World") and index key (0 or "0")
      let rawVal = 0;
      if (probsObj[lbl] !== undefined) {
        rawVal = probsObj[lbl];
      } else if (probsObj[idx] !== undefined) {
        rawVal = probsObj[idx];
      } else if (probsObj[String(idx)] !== undefined) {
        rawVal = probsObj[String(idx)];
      }

      const pct = rawVal * 100;
      const isTop = lbl === topLabel;
      const meta = CATEGORY_META[lbl] || { fillClass: "fill-world" };

      const row = document.createElement("div");
      row.className = `prob-row ${isTop ? 'active' : ''}`;

      row.innerHTML = `
        <span class="prob-name">${lbl}</span>
        <div class="bar-track">
          <div class="bar-fill ${meta.fillClass}" style="width: 0%;"></div>
        </div>
        <span class="prob-pct">${pct.toFixed(1)}%</span>
      `;

      container.appendChild(row);

      // Trigger width animation on next frame
      requestAnimationFrame(() => {
        const fill = row.querySelector(".bar-fill");
        if (fill) {
          fill.style.width = `${Math.max(pct, 1.5)}%`;
        }
      });
    });
  }

  // Render token chips
  function renderTokens(tokens) {
    tokensWrapper.innerHTML = "";
    if (!tokens || !tokens.length) {
      tokenCountBadge.textContent = "0 tokens";
      return;
    }

    tokenCountBadge.textContent = `${tokens.length} tokens`;

    tokens.forEach((tok) => {
      const chip = document.createElement("span");
      let chipClass = "token-chip";
      if (tok.startsWith("[") && tok.endsWith("]")) {
        chipClass += " token-special";
      } else if (tok.startsWith("##")) {
        chipClass += " token-subword";
      }

      chip.className = chipClass;
      chip.textContent = tok;
      tokensWrapper.appendChild(chip);
    });
  }

  // Run initial classification on first flashcard on load
  if (flashcardBtns.length > 0) {
    flashcardBtns[0].click();
  }
});
