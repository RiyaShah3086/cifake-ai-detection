(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const previewStage = document.getElementById("previewStage");
  const previewImg = document.getElementById("previewImg");
  const fileNameChip = document.getElementById("fileNameChip");
  const fileSizeChip = document.getElementById("fileSizeChip");
  const clearBtn = document.getElementById("clearBtn");
  const predictBtn = document.getElementById("predictBtn");
  const predictBtnLabel = document.getElementById("predictBtnLabel");
  const btnSpinner = document.getElementById("btnSpinner");
  const errorInline = document.getElementById("errorInline");

  const modelStatusPill = document.getElementById("modelStatusPill");
  const statusLed = document.getElementById("statusLed");
  const statusText = document.getElementById("statusText");
  const fallbackBanner = document.getElementById("fallbackBanner");
  const fallbackBannerMessage = document.getElementById("fallbackBannerMessage");

  const resultModeTag = document.getElementById("resultModeTag");
  const resultPlaceholder = document.getElementById("resultPlaceholder");
  const resultContent = document.getElementById("resultContent");
  const predictedLabelEl = document.getElementById("predictedLabel");
  const resultFallbackPill = document.getElementById("resultFallbackPill");
  const confidenceArc = document.getElementById("confidenceArc");
  const confidenceValueEl = document.getElementById("confidenceValue");
  const probFakeText = document.getElementById("probFakeText");
  const probRealText = document.getElementById("probRealText");
  const probFakeBar = document.getElementById("probFakeBar");
  const probRealBar = document.getElementById("probRealBar");
  const telemetryText = document.getElementById("telemetryText");
  const estimateNoteText = document.getElementById("estimateNoteText");
  const scrollProgress = document.getElementById("scrollProgress");

  const RING_CIRCUMFERENCE = 2 * Math.PI * 50; // r=50 -> 314.159
  let selectedFile = null;
  let previewObjectUrl = null;
  let checkpointLoaded = false;

  // 1. Minimal scroll progress indicator + IntersectionObserver reveals
  function updateScrollProgress() {
    const doc = document.documentElement;
    const scrollable = doc.scrollHeight - doc.clientHeight;
    const pct = scrollable > 0 ? (window.scrollY / scrollable) * 100 : 0;
    scrollProgress.style.width = `${Math.min(100, Math.max(0, pct))}%`;
  }

  window.addEventListener("scroll", updateScrollProgress, { passive: true });
  updateScrollProgress();

  const revealTargets = document.querySelectorAll(".reveal-on-scroll");
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.14, rootMargin: "0px 0px -30px 0px" }
    );
    revealTargets.forEach((el) => observer.observe(el));
  } else {
    revealTargets.forEach((el) => el.classList.add("is-visible"));
  }

  // 2. Startup checkpoint status check
  async function fetchModelStatus() {
    try {
      const resp = await fetch("/status");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      checkpointLoaded = Boolean(data.checkpoint_loaded);

      if (checkpointLoaded) {
        statusLed.className = "status-led ready";
        statusText.textContent = `ResNet-18 Loaded (${data.device})`;
        fallbackBanner.classList.add("hidden");
      } else {
        statusLed.className = "status-led fallback";
        statusText.textContent = "Demo / Fallback Mode (Checkpoint Missing)";
        fallbackBanner.classList.remove("hidden");
        if (data.load_error) {
          fallbackBannerMessage.textContent =
            `Checkpoint could not be loaded (${data.load_error}). Running in demo/fallback mode — predictions are NOT from a trained model.`;
        }
      }
    } catch (err) {
      statusLed.className = "status-led fallback";
      statusText.textContent = "Status Unavailable";
      modelStatusPill.title = String(err);
    }
  }

  fetchModelStatus();

  // 3. File handling & preview
  function showError(msg) {
    if (!msg) {
      errorInline.textContent = "";
      errorInline.classList.add("hidden");
      return;
    }
    errorInline.textContent = msg;
    errorInline.classList.remove("hidden");
  }

  function resetSelection() {
    selectedFile = null;
    fileInput.value = "";
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    previewImg.removeAttribute("src");
    previewStage.classList.add("hidden");
    dropzoneEmpty.classList.remove("hidden");
    clearBtn.disabled = true;
    predictBtn.disabled = true;
    showError("");

    resultContent.classList.add("hidden");
    resultPlaceholder.classList.remove("hidden");
    resultModeTag.textContent = "Awaiting Input";
    resultModeTag.className = "mode-tag neu-inset-sm";
  }

  function handleFile(file) {
    showError("");
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      showError("Please choose a valid image file (PNG, JPG, WEBP, BMP, or GIF).");
      return;
    }

    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
    }
    selectedFile = file;
    previewObjectUrl = URL.createObjectURL(file);

    previewImg.onload = () => {
      fileSizeChip.textContent = `${previewImg.naturalWidth} × ${previewImg.naturalHeight}`;
    };
    previewImg.src = previewObjectUrl;
    fileNameChip.textContent = file.name;

    dropzoneEmpty.classList.add("hidden");
    previewStage.classList.remove("hidden");
    clearBtn.disabled = false;
    predictBtn.disabled = false;
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  });

  ["dragenter", "dragover"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  clearBtn.addEventListener("click", resetSelection);

  // 4. Animated numeric counter for text reveal
  function animatePercent(el, targetPct, decimals = 1, duration = 560) {
    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) {
      el.textContent = `${targetPct.toFixed(decimals)}%`;
      return;
    }

    const start = performance.now();
    const from = 0;

    function tick(now) {
      const elapsed = now - start;
      const progress = Math.min(1, elapsed / duration);
      // easeOutCubic
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = from + (targetPct - from) * eased;
      el.textContent = `${current.toFixed(decimals)}%`;
      if (progress < 1) {
        requestAnimationFrame(tick);
      }
    }
    requestAnimationFrame(tick);
  }

  // 5. Render prediction payload from POST /predict
  function renderPrediction(data) {
    resultPlaceholder.classList.add("hidden");
    resultContent.classList.remove("hidden");

    const label = String(data.predicted_label || "—").toUpperCase();
    const isFallback = Boolean(data.is_fallback || !data.checkpoint_loaded);
    const confidencePct = Number(data.confidence || 0) * 100;
    const fakePct = Number(data.class_probabilities?.FAKE ?? 0) * 100;
    const realPct = Number(data.class_probabilities?.REAL ?? 0) * 100;

    predictedLabelEl.textContent = label;
    predictedLabelEl.className = `verdict-label ${label === "FAKE" ? "is-fake" : "is-real"}`;

    if (isFallback) {
      resultFallbackPill.classList.remove("hidden");
      resultModeTag.textContent = "Demo / Fallback";
      resultModeTag.className = "mode-tag neu-inset-sm fallback";
      fallbackBanner.classList.remove("hidden");
    } else {
      resultFallbackPill.classList.add("hidden");
      resultModeTag.textContent = "Trained ResNet-18";
      resultModeTag.className = "mode-tag neu-inset-sm trained";
    }

    // Ring gauge animation
    confidenceArc.style.strokeDasharray = `${RING_CIRCUMFERENCE}`;
    const targetOffset = RING_CIRCUMFERENCE * (1 - Math.min(1, Math.max(0, confidencePct / 100)));
    confidenceArc.style.stroke = isFallback
      ? "var(--warn)"
      : label === "FAKE"
        ? "var(--fake)"
        : "var(--real)";

    // Reset then animate so repeat runs always transition smoothly
    confidenceArc.style.strokeDashoffset = `${RING_CIRCUMFERENCE}`;
    probFakeBar.style.width = "0%";
    probRealBar.style.width = "0%";

    requestAnimationFrame(() => {
      confidenceArc.style.strokeDashoffset = `${targetOffset}`;
      probFakeBar.style.width = `${fakePct.toFixed(2)}%`;
      probRealBar.style.width = `${realPct.toFixed(2)}%`;
    });

    animatePercent(confidenceValueEl, confidencePct, 1, 620);
    animatePercent(probFakeText, fakePct, 2, 620);
    animatePercent(probRealText, realPct, 2, 620);

    const imgInfo = data.image_info || {};
    const dimStr =
      imgInfo.original_width && imgInfo.original_height
        ? `${imgInfo.original_width}×${imgInfo.original_height}`
        : "—";
    const resizeNote = imgInfo.resized_for_model ? " → resized to 32×32" : " (native 32×32)";
    const deviceStr = data.model_info?.device ? ` · Device: ${data.model_info.device}` : "";
    telemetryText.textContent = `Input: ${dimStr}${resizeNote}${deviceStr}`;

    estimateNoteText.textContent =
      data.note ||
      "Predictions are model estimates and should not be treated as definitive forensic proof.";
  }

  // 6. Submit to POST /predict
  async function runPrediction() {
    if (!selectedFile) return;
    showError("");

    predictBtn.disabled = true;
    clearBtn.disabled = true;
    btnSpinner.classList.remove("hidden");
    predictBtnLabel.textContent = checkpointLoaded
      ? "Running ResNet-18 Inference..."
      : "Running Demo Fallback...";

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch("/predict", {
        method: "POST",
        body: formData,
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(payload.detail || `Prediction failed (HTTP ${response.status})`);
      }

      renderPrediction(payload);
    } catch (err) {
      showError(err instanceof Error ? err.message : "Failed to run prediction.");
    } finally {
      btnSpinner.classList.add("hidden");
      predictBtnLabel.textContent = "Run Classification";
      predictBtn.disabled = !selectedFile;
      clearBtn.disabled = !selectedFile;
    }
  }

  predictBtn.addEventListener("click", runPrediction);
})();
