const replaceButton = document.querySelector("#replaceButton");
const form = document.querySelector("#runForm");
const imageInput = document.querySelector("#imageInput");
const dropZone = document.querySelector("#dropZone");
const dropTargets = [...document.querySelectorAll("[data-drop-target]")];
const dropTitle = document.querySelector("#dropTitle");
const dropMeta = document.querySelector("#dropMeta");
const brandButton = document.querySelector("#brandButton");
const brandHomeLink = document.querySelector("#brandHomeLink");
const runButton = document.querySelector("#runButton");
const runButtonLabel = runButton.querySelector(".primary-action-label");
const progressPanel = document.querySelector("#progressPanel");
const statusText = document.querySelector("#statusText");
const percentText = document.querySelector("#percentText");
const progressMeter = document.querySelector("#progressMeter");
const progressFill = document.querySelector("#progressFill");
const progressNote = document.querySelector("#progressNote");
const timeline = document.querySelector("#timeline");
const reportPanel = document.querySelector("#reportPanel");
const reportText = document.querySelector("#reportText");
const reportButton = document.querySelector("#reportButton");
const reportLink = document.querySelector("#reportLink");
const reportTrigger = document.querySelector("#reportTrigger");
const reportDialog = document.querySelector("#reportDialog");
const reportForm = document.querySelector("#reportForm");
const reportIssueType = document.querySelector("#reportIssueType");
const reportUserNote = document.querySelector("#reportUserNote");
const reportCloseButton = document.querySelector("#reportCloseButton");
const reportCancelButton = document.querySelector("#reportCancelButton");
const reportSubmitButton = document.querySelector("#reportSubmitButton");
const reportFormStatus = document.querySelector("#reportFormStatus");
const reportIssueLink = document.querySelector("#reportIssueLink");
const workspaceTitle = document.querySelector("#workspaceTitle");
const inputPane = document.querySelector("#inputPane");
const imageToggle = document.querySelector("#imageToggle");
const imageModeButtons = [...document.querySelectorAll("[data-image-mode]")];
const inputPreview = document.querySelector("#inputPreview");
const cityInput = document.querySelector("#cityInput");
const needsCityPanel = document.querySelector("#needsCityPanel");
const needsCityLabels = document.querySelector("#needsCityLabels");
const needsCityInput = document.querySelector("#needsCityInput");
const needsCityButton = document.querySelector("#needsCityButton");
const seedXInput = document.querySelector("#seedXInput");
const seedYInput = document.querySelector("#seedYInput");
const seedDot = document.querySelector("#seedDot");
const clearSeed = document.querySelector("#clearSeed");

const tracePreview = document.querySelector("#tracePreview");
const overlayPreview = document.querySelector("#overlayPreview");
const boundaryPane = document.querySelector("#boundaryPane");
const boundaryMapEl = document.querySelector("#boundaryMap");
const boundarySvg = document.querySelector("#boundarySvg");
const boundaryEmpty = document.querySelector("#boundaryEmpty");
const geojsonPaneWrapper = document.querySelector("#geojsonPaneWrapper");
const geojsonPane = document.querySelector("#geojsonPane");
const outputActions = document.querySelector("#outputActions");
const downloadLink = document.querySelector("#downloadLink");
const copyButton = document.querySelector("#copyButton");
const historyList = document.querySelector("#historyList");
const historyEmpty = document.querySelector("#historyEmpty");
const settingsButton = document.querySelector("#settingsButton");
const settingsDialog = document.querySelector("#settingsDialog");
const settingsCloseButton = document.querySelector("#settingsCloseButton");
const tabs = [...document.querySelectorAll(".tab")];
const panes = [...document.querySelectorAll(".pane")];
const themeModeButtons = [...document.querySelectorAll("[data-theme-mode]")];
const themeColorMeta = document.querySelector('meta[name="theme-color"]');

let selectedFile = null;
let cityForSelectedImage = "";
let latestGeojson = null;
let eventSource = null;
let currentUpload = null;

function stopUpload() {
  currentUpload?.abort();
  currentUpload = null;
  eventSource?.close();
  eventSource = null;
}

function releasePreview() {
  if (inputPreview.src.startsWith("blob:")) URL.revokeObjectURL(inputPreview.src);
}
let boundaryMap = null;
let latestBoundaryBounds = null;
let currentBoundaryMapStyle = null;
let progressValue = 0;
let estimatedProgressTimer = null;
let estimatedProgressStartedAt = 0;
let activeProgressStep = null;
let stepStates = new Map();
let historyEntries = [];
let activeHistoryId = null;
let renamingHistoryId = null;
let latestRunId = null;
let latestRunError = null;
let latestRunEvents = [];
let latestRunStatus = "idle";
let latestRunSummary = null;
let latestRunProfile = null;
let pendingRunCacheKey = null;
let activeReportStatus = "completed";
let copyFeedbackTimeout = null;
let activeImageMode = "original";
let generationRuntimePrewarm = null;
let generationRuntimePrewarmScheduled = false;
let generationRuntimePrewarmAbortController = null;
let generationRuntimePrewarmScheduleToken = 0;
let generationRuntimePrewarmIdleCallbackId = null;
let generationRuntimePrewarmTimeoutId = null;
let selectedImageHashTask = null;
let pendingRunCacheKeys = [];
let pendingRunCacheKeysPromise = null;

const BOUNDARY_SOURCE_ID = "generated-boundary";
const BOUNDARY_FILL_ID = "generated-boundary-fill";
const BOUNDARY_LINE_ID = "generated-boundary-line";
const HISTORY_STORAGE_KEY = "mapBoundaryBuilder.history.v1";
const THEME_STORAGE_KEY = "mapBoundaryBuilder.theme.v1";
const THEME_MODES = new Set(["system", "light", "dark"]);
const RUN_CACHE_RAW_VERSION = "image-to-geojson-v7-image-derived";
const RUN_CACHE_PIXEL_VERSION = "image-to-geojson-v9-image-derived";
const RUN_CACHE_SUCCESS_THRESHOLD_TOKEN = "success-threshold-compatible";
const RUN_CACHE_SETTING_FIELDS = [
  "city",
  "seed_x",
  "seed_y",
  "target_color",
  "proposal",
  "include_overlay",
  "min_confidence",
  "min_control_points",
  "simplify_px",
  "source_was_svg",
];
const RUN_CACHE_AUTO_CITY_TOKENS = new Set(["auto", "automatic", "autodetect", "detect"]);
const RUN_CACHE_FALSE_BOOLEAN_TOKENS = new Set(["0", "false", "no", "off", ""]);
const SVG_RASTER_MAX_DIMENSION = 1600;
const RUN_CACHE_PIXEL_HASH_WAIT_MS = 60;
const RUN_CACHE_DEFERRED_HISTORY_WAIT_MS = 180;
const FILENAME_HINT_CACHE_NOISE_TOKENS = new Set([
  "app",
  "avif",
  "boundary",
  "boundaries",
  "bmp",
  "bust",
  "cache",
  "capture",
  "copy",
  "coverage",
  "current",
  "final",
  "frame",
  "geojson",
  "gif",
  "hint",
  "image",
  "img",
  "jpeg",
  "jpg",
  "latency",
  "map",
  "maps",
  "operating",
  "pipeline",
  "png",
  "prod",
  "production",
  "proof",
  "run",
  "screenshot",
  "service",
  "small",
  "snap",
  "tif",
  "tiff",
  "ui",
  "upload",
  "variant",
  "version",
  "web",
  "webp",
]);
const FILENAME_HINT_CACHE_ALLOWED_PHRASES = [
  ["bay", "area"],
  ["las", "vegas"],
  ["los", "angeles"],
  ["san", "antonio"],
  ["san", "francisco"],
];
const RUN_BUTTON_LABELS = {
  empty: "Choose image",
  ready: "Build boundary",
  running: "Building",
};
const EMPTY_DROP_TITLE = "Map to GeoJSON";
const EMPTY_DROP_META = "PNG, JPG, WebP, AVIF, GIF, BMP, TIFF, SVG";
const CLIPBOARD_IMAGE_EXTENSIONS = new Map([
  ["image/avif", "avif"],
  ["image/png", "png"],
  ["image/jpeg", "jpg"],
  ["image/webp", "webp"],
  ["image/gif", "gif"],
  ["image/bmp", "bmp"],
  ["image/tiff", "tiff"],
  ["image/svg+xml", "svg"],
]);
const MAX_HISTORY_ENTRIES = 14;
const MAX_HISTORY_BYTES = 4_400_000;
const MAX_HISTORY_TITLE_LENGTH = 80;
const COPY_BUTTON_IDLE_HTML = copyButton.innerHTML;
const systemThemeMedia = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
let activeThemeMode = loadThemeMode();
const embeddedRunCachePipelineVersionValue = embeddedRunCachePipelineVersion();
let cachedRunCacheRuntimeVersion = null;

const stageLabels = {
  queued: "Queued",
  ocr: "OCR",
  inspect: "Inspect",
  extract: "Extract",
  georeference: "Georeference",
  export: "Export",
  complete: "Complete",
  needs_city: "City needed",
  failed: "Failed",
  error: "Error",
};

const progressSteps = [
  {
    key: "prepare",
    title: "Prepare",
    shortTitle: "Prep",
    idle: "Waiting",
    running: "Preparing image.",
    done: "Image ready.",
  },
  {
    key: "extract",
    title: "Trace area",
    shortTitle: "Area",
    idle: "Waiting",
    running: "Tracing service pixels.",
    done: "Area traced.",
  },
  {
    key: "labels",
    title: "Read text",
    shortTitle: "Text",
    idle: "Waiting",
    running: "Reading map labels.",
    done: "Labels read.",
  },
  {
    key: "georeference",
    title: "Fit map",
    shortTitle: "Fit",
    idle: "Waiting",
    running: "Matching map evidence.",
    done: "Map fitted.",
  },
  {
    key: "export",
    title: "Export",
    shortTitle: "Export",
    idle: "Waiting",
    running: "Writing files.",
    done: "GeoJSON ready.",
  },
];

const estimatedProgressStages = [
  {
    afterMs: 0,
    key: "prepare",
    percent: 6,
    message: "Preparing image",
    note: "Queued for processing.",
  },
  {
    afterMs: 1200,
    key: "extract",
    percent: 24,
    message: "Tracing boundary",
    note: "Finding service-area pixels.",
  },
  {
    afterMs: 4200,
    key: "labels",
    percent: 44,
    message: "Reading labels",
    note: "OCR and place hints are running.",
  },
  {
    afterMs: 9000,
    key: "georeference",
    percent: 68,
    message: "Fitting map",
    note: "Matching labels and roads.",
  },
  {
    afterMs: 18000,
    key: "export",
    percent: 88,
    message: "Finalizing export",
    note: "Writing GeoJSON and preview.",
  },
];

applyThemeMode(activeThemeMode, { persist: false });
resetProgressSteps();
renderProgressSteps();
historyEntries = loadHistoryEntries();
renderHistory();
updateRunButton();
scheduleGenerationRuntimePrewarm();

themeModeButtons.forEach((button) => {
  button.addEventListener("click", () => applyThemeMode(button.dataset.themeMode));
});

settingsButton.addEventListener("click", () => {
  if (settingsDialog.open) {
    closeSettingsDialog();
  } else {
    openSettingsDialog();
  }
});

settingsCloseButton.addEventListener("click", closeSettingsDialog);

settingsDialog.addEventListener("click", (event) => {
  if (event.target === settingsDialog) closeSettingsDialog();
});

settingsDialog.addEventListener("close", () => {
  settingsButton.setAttribute("aria-expanded", "false");
});

systemThemeMedia?.addEventListener?.("change", () => {
  if (activeThemeMode === "system") applyThemeMode("system", { persist: false });
});

imageInput.addEventListener("change", () => {
  const [file] = imageInput.files;
  setSelectedFile(file);
});

const proposalBar = document.querySelector("#proposalBar");
const proposalTitle = document.querySelector("#proposalTitle");
const proposalButtons = document.querySelector("#proposalButtons");
const proposalLayer = document.querySelector("#proposalLayer");
const proposalMap = document.querySelector("#proposalMap");
const switchProposal = document.querySelector("#switchProposal");
let proposalRun = null;

function clearProposals() {
  proposalRun = null;
  inputPane.classList.remove("with-choices", "picking-by-hand");
  proposalBar.hidden = proposalLayer.hidden = switchProposal.hidden = true;
  proposalMap.replaceChildren();
  proposalButtons.replaceChildren();
  for (const pin of proposalLayer.querySelectorAll(".proposal-pin")) pin.remove();
  for (const tab of tabs) tab.disabled = false;
}

function positionProposals(proposalLayer) {
  if (proposalLayer.hidden) return;
  const {width, height} = proposalLayer.querySelector("svg").viewBox.baseVal;
  if (!width || !height) return;
  const {clientWidth: w, clientHeight: h} = proposalLayer;
  const scale = Math.min(w / width, h / height);
  for (const pin of proposalLayer.querySelectorAll(".proposal-pin")) {
    const {x, y} = pin.dataset;
    pin.style.left = (w / 2 + (x - width / 2) * scale) + "px";
    pin.style.top = (h / 2 + (y - height / 2) * scale) + "px";
  }
}

function markCurrentArea(layer, buttons, id) {
  for (const container of [layer, buttons]) {
    for (const target of container.querySelectorAll("[data-proposal]")) {
      const picked = target.dataset.proposal === String(id);
      target.classList.toggle("chosen", picked);
      if (target.tagName === "BUTTON") target.setAttribute("aria-pressed", String(picked));
    }
  }
}

// Shared by generation and comparison. All listeners stay inside the
// current picker, even when a different map has choices in the background.
function drawChoices(summary, proposalLayer, proposalButtons, chooseProposal, current) {
  const {image_width: width, image_height: height, proposals} = summary;
  const proposalMap = proposalLayer.querySelector("svg");
  proposalMap.replaceChildren();
  proposalButtons.replaceChildren();
  for (const pin of proposalLayer.querySelectorAll(".proposal-pin")) pin.remove();
  const targets = [];
  function highlightProposal(id) {
    for (const element of targets) {
      element.classList.toggle("highlight", element.dataset.proposal === String(id));
    }
  }

  function proposalTarget(node, item) {
    targets.push(node);
    node.dataset.proposal = item.id;
    node.addEventListener("pointerenter", () => highlightProposal(item.id));
    node.addEventListener("pointerleave", () => highlightProposal(null));
    node.addEventListener("focus", () => highlightProposal(item.id));
    node.addEventListener("blur", () => highlightProposal(null));
    node.addEventListener("click", () => chooseProposal(item));
  }

  proposalMap.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const svg = tag => document.createElementNS("http://www.w3.org/2000/svg", tag);
  const position = ([x, y]) => [
    y < height / 3 ? "Upper" : y > height * 2 / 3 ? "Lower" : "",
    x < width * .4 ? "left" : x > width * .6 ? "right" : "center",
  ].filter(Boolean).join(" ");
  const parts = proposals.map(item => position(item.anchor));
  for (const item of proposals) {
    const button = document.createElement("button");
    button.type = "button";
    const percent = Math.round(item.coverage_ratio * 100) + "%";
    const number = document.createElement("span");
    number.className = "proposal-number";
    number.textContent = item.id;
    button.append(number);
    if (item.color) {
      const color = document.createElement("span");
      color.className = "proposal-color";
      color.style.backgroundColor = `rgb(${item.color.join(",")})`;
      button.append(color);
    }
    const part = position(item.anchor);
    // A bare percentage reads like confidence. Prefer a location, and
    // qualify the size if two numbered pins land in the same region.
    const label = document.createElement("span");
    label.className = "proposal-position";
    label.textContent = parts.indexOf(part) === parts.lastIndexOf(part)
      ? part[0].toUpperCase() + part.slice(1)
      : `${percent} of image`;
    button.append(label);
    button.title = `Boundary ${item.id}, ${part.toLowerCase()}, ${percent} of the image`;
    button.setAttribute("aria-label", button.title);
    button.setAttribute("aria-keyshortcuts", String(item.id));
    button.addEventListener("keydown", event => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      const buttons = [...proposalButtons.querySelectorAll("[data-proposal]")];
      const i = buttons.indexOf(button);
      const next = {ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: buttons.length - 1}[event.key];
      if (Number.isInteger(next)) {
        event.preventDefault();
        buttons[(next + buttons.length) % buttons.length].focus();
      }
    });
    proposalTarget(button, item);
    proposalButtons.append(button);

    const group = svg("g");
    const outline = svg("path");
    outline.setAttribute("d", tracePath(item.pixel_geometry));
    const hit = outline.cloneNode();
    hit.classList.add("hit");
    group.append(outline, hit);
    proposalTarget(group, item);
    proposalMap.append(group);
    const pin = document.createElement("span");
    pin.className = "proposal-pin";
    pin.textContent = item.id;
    [pin.dataset.x, pin.dataset.y] = item.anchor;
    proposalTarget(pin, item);
    proposalLayer.append(pin);
  }
  markCurrentArea(proposalLayer, proposalButtons, current);
  positionProposals(proposalLayer);
}

function showProposals(status) {
  stopEstimatedProgress();
  hideNeedsCityPanel();
  hideFailureReport();
  clearGeneratedArtifacts();
  resetSeed();
  proposalRun = status;
  latestRunId = status.id;
  latestRunStatus = "needs_selection";
  proposalTitle.textContent = "Choose a boundary";
  latestRunSummary = status.summary;
  latestRunError = null;
  // A choice for this upload must not become the default on a fresh upload.
  pendingRunCacheKey = null;
  pendingRunCacheKeys = [];
  pendingRunCacheKeysPromise = null;
  const {image_width: width, image_height: height, preview_url} = status.summary;
  inputPane.style.setProperty("--source-aspect", width + " / " + height);
  inputPane.classList.add("with-choices");
  if (preview_url && !inputPreview.naturalWidth) {
    releasePreview();
    inputPreview.src = preview_url;
    inputPreview.classList.add("ready");
  }
  setImageMode("original");
  activateTab("input");
  for (const tab of tabs) tab.disabled = tab.dataset.tab !== "input";
  proposalBar.hidden = proposalLayer.hidden = false;
  drawChoices(status.summary, proposalLayer, proposalButtons, chooseProposal, status.selected);
  const manual = document.createElement("button");
  manual.type = "button";
  manual.className = "manual-pick";
  manual.title = "Mark another area on the image";
  manual.textContent = "Mark manually";
  manual.addEventListener("click", () => {
    proposalRun.selected = null;
    proposalBar.hidden = proposalLayer.hidden = true;
    switchProposal.hidden = false;
    for (const tab of tabs) tab.disabled = false;
    latestRunStatus = "idle";
    updateRunButton();
    inputPane.classList.add("picking-by-hand");
    switchProposal.focus({preventScroll: true});
  });
  proposalButtons.append(manual);
  positionProposals(proposalLayer);
  setStatus("Choose a boundary", status.pending ? 56 : 100, "needs_selection");
  updateRunButton();
  proposalTitle.focus({preventScroll: true});
  proposalBar.scrollIntoView({block: "nearest"});
}

function chooseProposal({id}) {
  if (!proposalRun || proposalBar.hidden) return;
  // The picker can arrive before the shared camera. Resolve by ID again
  // on every click so its original handlers see the final outcomes.
  const item = proposalRun.summary.proposals.find(p => p.id === id);
  if (!item) return;
  proposalRun.selected = id;
  if (proposalRun.pending) {
    markCurrentArea(proposalLayer, proposalButtons, id);
    // Keep the map under the user's finger while the camera finishes.
    proposalTitle.textContent = `Placing boundary ${id}…`;
    return;
  }
  proposalLayer.hidden = proposalBar.hidden = true;
  switchProposal.hidden = false;
  for (const tab of tabs) tab.disabled = false;
  const status = {...item.outcome, id: proposalRun.id + "-" + item.id,
                  filename: selectedFile?.name, profile: proposalRun.profile};
  if (status.status === "complete") {
    applyInlineRun(status);
    switchProposal.focus({preventScroll: true});
  } else if (status.status === "needs_city") {
    status.id = proposalRun.id;
    applyNeedsCityStatus(status);
  } else {
    finishWithError(status.summary.message || "Could not place this boundary.");
  }
  updateRunButton();
}

function finishProposals(runId, summary) {
  const result = {id: runId, summary};
  if (!proposalRun?.pending || proposalRun.id !== runId) {
    showProposals(result);
    return;
  }
  // Preserve focus, scroll position and any in-progress manual pick.
  const selected = proposalRun.selected;
  proposalRun = result;
  if (proposalBar.hidden) return;
  latestRunStatus = "needs_selection";
  latestRunSummary = summary;
  if (selected) {
    chooseProposal({id: selected});
  } else {
    setStatus("Choose a boundary", 100, "needs_selection");
    updateRunButton();
  }
}

switchProposal.addEventListener("click", () => {
  if (proposalRun) showProposals(proposalRun);
});
new ResizeObserver(() => positionProposals(proposalLayer)).observe(proposalLayer);
document.addEventListener("keydown", event => {
  if (!proposalRun || event.altKey || event.metaKey || event.ctrlKey
      || event.repeat || document.querySelector("dialog[open]") || isEditablePasteTarget(event.target)) return;
  if (proposalBar.hidden) {
    if (event.key === "Escape" && latestRunStatus === "idle" && !switchProposal.hidden) {
      event.preventDefault();
      showProposals(proposalRun);
    }
    return;
  }
  const item = proposalRun.summary.proposals.find(p => String(p.id) === event.key);
  if (item) {
    event.preventDefault();
    chooseProposal(item);
  }
});

function imageFrame() {
  const {left, top, width, height} = inputPreview.getBoundingClientRect();
  const scale = Math.min(width / inputPreview.naturalWidth, height / inputPreview.naturalHeight);
  const dx = (width - inputPreview.naturalWidth * scale) / 2;
  const dy = (height - inputPreview.naturalHeight * scale) / 2;
  return {left, top, scale, dx, dy};
}

function updateSeed() {
  const visible = selectedFile && inputPreview.naturalWidth && activeImageMode === "original"
    && seedXInput.value && seedYInput.value && !isRunButtonRunning();
  seedDot.hidden = clearSeed.hidden = !visible;
  if (!visible) return;
  const {dx, dy, scale} = imageFrame();
  seedDot.style.left = (dx + (Number(seedXInput.value) + .5) * scale) + "px";
  seedDot.style.top = (dy + (Number(seedYInput.value) + .5) * scale) + "px";
}

function resetSeed() {
  seedXInput.value = seedYInput.value = "";
  updateSeed();
}

clearSeed.addEventListener("click", resetSeed);
for (const field of [seedXInput, seedYInput]) field.addEventListener("input", updateSeed);
new ResizeObserver(updateSeed).observe(inputPreview);
inputPreview.addEventListener("click", event => {
  if (!selectedFile || isRunButtonRunning() || !inputPreview.naturalWidth) return;
  const {left, top, scale, dx, dy} = imageFrame();
  const x = Math.floor((event.clientX - left - dx) / scale);
  const y = Math.floor((event.clientY - top - dy) / scale);
  if (x < 0 || y < 0 || x >= inputPreview.naturalWidth || y >= inputPreview.naturalHeight) return;
  inputPane.classList.remove("picking-by-hand");
  seedXInput.value = String(x);
  seedYInput.value = String(y);
  updateSeed();
});

document.addEventListener("paste", handleClipboardPaste);

replaceButton.addEventListener("click", () => imageInput.click());

runButton.addEventListener("click", (event) => {
  if (selectedFile || isRunButtonRunning()) return;
  event.preventDefault();
  imageInput.click();
});

dropTargets.forEach((target) => {
  target.addEventListener("dragover", (event) => {
    event.preventDefault();
    target.classList.add("dragging");
  });

  target.addEventListener("dragleave", () => target.classList.remove("dragging"));

  target.addEventListener("drop", (event) => {
    event.preventDefault();
    target.classList.remove("dragging");
    const [file] = event.dataTransfer.files;
    if (!file) return;
    setSelectedFile(file);
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedFile) {
    imageInput.click();
    return;
  }

  const proposal = latestRunStatus === "needs_city" ? latestRunSummary?.selected_proposal : null;
  const resumeId = latestRunStatus === "needs_city" && latestRunSummary?.can_resume !== false ? latestRunId : null;
  stopUpload();
  currentUpload = new AbortController();
  const {signal} = currentUpload;
  resetRun();
  setRunButtonState("running");
  scheduleGenerationRuntimePrewarm({ eager: true, allowDuringRun: true });
  startEstimatedProgress();

  try {
    const preparedFile = await prepareRunImage(selectedFile);
    if (signal.aborted) return;
    const uploadFile = await fitUploadSizeLimit(preparedFile);
    if (signal.aborted) return;
    const formData = new FormData(form);
    formData.set("image", uploadFile, uploadFile.name);
    if (proposal && !seedXInput.value && !formData.get("target_color")) formData.set("proposal", String(proposal));
    if (uploadFile !== selectedFile && seedXInput.value && seedYInput.value && inputPreview.naturalWidth) {
      const encoded = await createImageBitmap(uploadFile);
      if (signal.aborted) { encoded.close(); return; }
      formData.set("seed_x", String(Math.floor(+seedXInput.value * encoded.width / inputPreview.naturalWidth)));
      formData.set("seed_y", String(Math.floor(+seedYInput.value * encoded.height / inputPreview.naturalHeight)));
      encoded.close();
    }
    const cityValue = cityForSelectedImage || cityInput.value.trim();
    if (cityValue) {
      formData.set("city", cityValue);
    } else {
      formData.delete("city");
    }
    // The public app is image-derived only. Explicitly strip legacy catalog
    // controls so an old form, extension, or restored page cannot re-enable
    // exact historical geometry substitution.
    formData.set("no_catalog", "1");
    formData.set("manual_placement", "1");
    // A vector trace needs a decodable background image. Keep the
    // rendered preview for server conversions and unsupported formats.
    if (inputPreview.naturalWidth && !isCompressedSvgFile(uploadFile) && !isTiffFile(uploadFile)) {
      formData.set("preview", "vector");
    }
    formData.delete("allow_catalog");
    formData.delete("catalog_probe_only");
    formData.delete("catalog_probe_missed");
    formData.delete("catalog_probe_miss_low_iou");
    formData.delete("fast_catalog_handoff");
    if (isSvgFile(selectedFile) && !isCompressedSvgFile(selectedFile)) {
      formData.set("source_was_svg", "1");
    }
    if (shouldUseServerNormalizedCacheLookup(uploadFile)) {
      formData.set("normalized_cache_lookup", "1");
    }
    markProgressStep("prepare", "running", "Checking local cache.");
    setStatus("Checking browser cache", 6, "running", {
      step: "prepare",
      note: "Looking for a matching image and settings in this browser.",
    });
    const cacheLookupPromise = buildRunCacheKeys(uploadFile, formData);
    const cacheLookup = await cacheLookupPromise;
    if (signal.aborted) return;
    pendingRunCacheKeys = cacheLookup.lookupKeys;
    pendingRunCacheKey = pendingRunCacheKeys[0] || null;
    pendingRunCacheKeysPromise = cacheLookup.cacheKeysPromise;
    const cachedEntry = await cachedHistoryEntryFromLookupPromise(cacheLookupPromise, {
      includeDeferred: true,
      deferredWaitMs: RUN_CACHE_DEFERRED_HISTORY_WAIT_MS,
    });
    if (signal.aborted) return;
    if (cachedEntry) {
      restoreCachedHistoryEntry(cachedEntry);
      pendingRunCacheKey = null;
      pendingRunCacheKeys = [];
      pendingRunCacheKeysPromise = null;
      return;
    }
    markProgressStep("prepare", "running", "Uploading image.");
    setStatus("Uploading image", 8, "running", {
      step: "prepare",
      note: "Sending screenshot to the builder.",
    });
    const resumed = resumeId && cityValue && await tryCityRetry(resumeId, formData, uploadFile, signal, showRunProgress);
    const {response, payload, terminal} = resumed || await postRunUpload(formData, uploadFile, {signal}, showRunProgress);
    if (signal.aborted) return;
    if (!response.ok) {
      if (isFailedRunPayload(payload)) {
        finishWithFailedRunPayload(payload);
        return;
      }
      throw new Error(payload?.error || uploadErrorMessage(response, "Run failed to start."));
    }
    if (terminal) {
      await finishRunStream(payload.id, terminal);
    } else if (payload.status === "complete" && payload.artifacts) {
      applyInlineRun(payload, {
        cacheKey: pendingRunCacheKey,
        cacheKeys: pendingRunCacheKeys,
        cacheKeysPromise: pendingRunCacheKeysPromise,
      });
    } else if (payload.status === "needs_selection") {
      showProposals(payload);
    } else if (payload.status === "needs_city") {
      stopEstimatedProgress();
      applyNeedsCityStatus(payload);
    } else {
      latestRunId = payload.id || null;
      connectEvents(payload.id);
    }
  } catch (error) {
    if (signal.aborted) return;
    pendingRunCacheKey = null;
    pendingRunCacheKeys = [];
    pendingRunCacheKeysPromise = null;
    finishWithError(error.message);
  }
});

tabs.forEach((tab) => {
  tab.addEventListener("click", () => activateTab(tab.dataset.tab));
});

imageModeButtons.forEach((button) => {
  button.addEventListener("click", () => setImageMode(button.dataset.imageMode));
});

copyButton.addEventListener("click", async () => {
  if (!latestGeojson) return;
  await navigator.clipboard.writeText(JSON.stringify(latestGeojson, null, 2));
  setCopyCommandCopied(true);
  copyFeedbackTimeout = setTimeout(() => {
    setCopyCommandCopied(false);
  }, 1000);
});

brandButton.addEventListener("click", startNewRun);
brandHomeLink.addEventListener("click", (event) => {
  event.preventDefault();
  startNewRun();
});
reportButton.addEventListener("click", () => openReportDialog("failed"));
reportTrigger.addEventListener("click", () => {
  openReportDialog("completed");
});
cityInput.addEventListener("input", () => { cityForSelectedImage = ""; });
needsCityButton.addEventListener("click", () => {
  if (!selectedFile || isRunButtonRunning()) return;
  const city = needsCityInput.value.trim();
  if (!city) {
    needsCityInput.focus();
    return;
  }
  // An answer to this image's question must not become a setting for
  // subsequent uploads. A deliberate hint in Settings remains reusable.
  cityForSelectedImage = city;
  hideNeedsCityPanel();
  form.requestSubmit();
});
needsCityInput.addEventListener("keydown", (event) => {
  if (event.key !== "Enter") return;
  event.preventDefault();
  needsCityButton.click();
});
reportForm.addEventListener("submit", submitGenerationReport);
reportCloseButton.addEventListener("click", closeReportDialog);
reportCancelButton.addEventListener("click", closeReportDialog);

historyList.addEventListener("click", (event) => {
  const menuSummary = event.target.closest(".history-menu summary");
  if (menuSummary) {
    window.setTimeout(() => {
      const menu = menuSummary.closest(".history-menu");
      if (menu?.open) openHistoryMenu(menu);
    }, 0);
    return;
  }

  const actionButton = event.target.closest("[data-history-action]");
  if (actionButton) {
    event.preventDefault();
    const item = actionButton.closest("[data-history-id]");
    const id = item?.dataset.historyId;
    if (!id) return;
    const action = actionButton.dataset.historyAction;
    if (action === "star") toggleHistoryStar(id);
    if (action === "rename") startHistoryRename(id);
    if (action === "download") downloadHistoryGeojson(id);
    if (action === "delete") deleteHistoryEntry(id);
    return;
  }

  const cancelRenameButton = event.target.closest("[data-history-rename-cancel]");
  if (cancelRenameButton) {
    event.preventDefault();
    cancelHistoryRename();
    return;
  }

  const loadButton = event.target.closest("[data-history-load]");
  if (loadButton) {
    const entry = historyEntries.find((item) => item.id === loadButton.dataset.historyLoad);
    if (entry) restoreHistoryEntry(entry);
  }
});

historyList.addEventListener("submit", (event) => {
  const form = event.target.closest("[data-history-rename]");
  if (!form) return;
  event.preventDefault();
  const input = form.querySelector(".history-rename-input");
  const title = normalizeHistoryTitle(input?.value || "");
  if (!title) {
    input?.focus();
    input?.select();
    return;
  }
  renameHistoryEntry(form.dataset.historyRename, title);
});

historyList.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (!event.target.closest("[data-history-rename]")) return;
  event.preventDefault();
  cancelHistoryRename();
});

historyList.addEventListener("toggle", (event) => {
  const menu = event.target;
  if (!menu.matches?.(".history-menu") || !menu.open) return;
  openHistoryMenu(menu);
}, true);

historyList.addEventListener("scroll", closeHistoryMenus);
window.addEventListener("resize", closeHistoryMenus);

document.addEventListener("click", (event) => {
  if (event.target.closest(".history-menu")) return;
  closeHistoryMenus();
});

function loadThemeMode() {
  try {
    const storedMode = localStorage.getItem(THEME_STORAGE_KEY);
    return THEME_MODES.has(storedMode) ? storedMode : "dark";
  } catch (error) {
    return "dark";
  }
}

function applyThemeMode(mode, options = {}) {
  const nextMode = THEME_MODES.has(mode) ? mode : "system";
  const resolvedMode = resolvedThemeMode(nextMode);
  activeThemeMode = nextMode;
  document.documentElement.dataset.theme = nextMode;
  document.documentElement.dataset.resolvedTheme = resolvedMode;
  themeModeButtons.forEach((button) => {
    const isActive = button.dataset.themeMode === nextMode;
    button.classList.toggle("active", isActive);
    button.setAttribute("aria-pressed", String(isActive));
  });
  if (themeColorMeta) {
    themeColorMeta.content = resolvedMode === "dark" ? "#0a0a0a" : "#ffffff";
  }
  if (options.persist !== false) {
    try {
      localStorage.setItem(THEME_STORAGE_KEY, nextMode);
    } catch (error) {
      console.warn("Could not save theme preference", error);
    }
  }
  syncBoundaryMapTheme();
}

function resolvedThemeMode(mode = activeThemeMode) {
  if (mode === "dark" || mode === "light") return mode;
  return systemThemeMedia?.matches ? "dark" : "light";
}

function boundaryMapStyleUrl() {
  return resolvedThemeMode() === "dark"
    ? "/static/openfreemap-dark.json"
    : "/static/openfreemap-boundary.json";
}

function syncBoundaryMapTheme() {
  if (!boundaryMap) return;
  const nextStyle = boundaryMapStyleUrl();
  if (currentBoundaryMapStyle === nextStyle) {
    updateBoundaryLayerPaint();
    return;
  }
  currentBoundaryMapStyle = nextStyle;
  const redraw = () => {
    if (latestGeojson) renderBoundaryMap(latestGeojson);
  };
  boundaryMap.once("styledata", () => window.setTimeout(redraw, 0));
  boundaryMap.setStyle(nextStyle);
}

function openSettingsDialog() {
  settingsButton.setAttribute("aria-expanded", "true");
  if (settingsDialog.showModal) {
    settingsDialog.showModal();
  } else {
    settingsDialog.setAttribute("open", "");
  }
}

function closeSettingsDialog() {
  if (settingsDialog.open && settingsDialog.close) {
    settingsDialog.close();
  } else {
    settingsDialog.removeAttribute("open");
    settingsButton.setAttribute("aria-expanded", "false");
  }
}

function handleClipboardPaste(event) {
  if (document.querySelector("#studio")?.open) return;
  const file = clipboardImageFile(event.clipboardData);
  if (!file) return;
  if (isEditablePasteTarget(event.target) && event.clipboardData?.getData("text/plain")) return;

  event.preventDefault();
  if (isRunButtonRunning()) {
    setStatus("Run in progress", progressValue, latestRunStatus, {
      note: "Finish the active run before adding another screenshot.",
    });
    return;
  }
  setSelectedFile(file);
}

function clipboardImageFile(clipboardData) {
  const items = Array.from(clipboardData?.items || []);
  const fileItem = items.find((item) => item.kind === "file" && isImageMime(item.type));
  const pastedFile = fileItem?.getAsFile?.()
    || Array.from(clipboardData?.files || []).find((file) => isImageMime(file.type));
  if (!pastedFile) return null;

  const type = pastedFile.type || fileItem?.type || "image/png";
  const name = pastedFile.name || clipboardImageName(type);
  return new File([pastedFile], name, {
    type,
    lastModified: pastedFile.lastModified || Date.now(),
  });
}

function isImageMime(type) {
  return typeof type === "string" && type.toLowerCase().startsWith("image/");
}

function clipboardImageName(type) {
  const extension = CLIPBOARD_IMAGE_EXTENSIONS.get(type) || "png";
  const timestamp = new Date().toISOString().replace(/\.\d{3}Z$/, "Z").replace(/[:.]/g, "-");
  return `clipboard-map-${timestamp}.${extension}`;
}

function isEditablePasteTarget(target) {
  if (!(target instanceof Element)) return false;
  return Boolean(target.closest("input, textarea, select, [contenteditable=''], [contenteditable='true']"));
}

function setSelectedFile(file) {
  if (!file) return;
  stopUpload();
  releasePreview();
  // The upload uses selectedFile. Let the same file trigger a new change event.
  imageInput.value = "";
  resetSeed();
  selectedFile = file;
  cityForSelectedImage = "";
  activeHistoryId = null;
  renamingHistoryId = null;
  latestRunId = null;
  latestRunError = null;
  latestRunEvents = [];
  latestRunStatus = "idle";
  latestRunSummary = null;
  latestRunProfile = null;
  pendingRunCacheKey = null;
  pendingRunCacheKeys = [];
  pendingRunCacheKeysPromise = null;
  void loadMapRenderer();
  selectedImageHashTask = createImageHashTask(file);
  progressValue = 0;
  stopEstimatedProgress();
  resetProgressSteps();
  stepStates.set("prepare", {
    state: "pending",
    message: "Ready to run.",
  });
  renderProgressSteps();
  clearGeneratedArtifacts();
  dropTitle.textContent = file.name;
  dropMeta.textContent = `${formatBytes(file.size)} · ${file.type || "image"}`;
  inputPreview.src = URL.createObjectURL(file);
  vectorPreparation = isSvgFile(file) ? prepareVector(file, inputPreview) : null;
  inputPreview.classList.add("ready");
  setImageMode("original");
  updateImagePane();
  dropZone.classList.add("has-file");
  workspaceTitle.textContent = file.name;
  updateRunButton();
  updateReportTrigger();
  hideFailureReport();
  hideNeedsCityPanel();
  setStatus("Image ready", 0, "idle", {
    note: "Review settings, then run the boundary export.",
  });
  scheduleGenerationRuntimePrewarm({ eager: true });
  scheduleSelectedImageHashWarmup();
  renderHistory();
  activateTab("input");
}

function scheduleGenerationRuntimePrewarm(options = {}) {
  const allowDuringRun = Boolean(options.allowDuringRun);
  if (generationRuntimePrewarm || (!allowDuringRun && isRunButtonRunning())) return;
  const connection = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
  if (connection?.saveData) return;

  if (generationRuntimePrewarmScheduled) {
    if (!options.eager) return;
    clearScheduledGenerationRuntimePrewarm();
  }

  generationRuntimePrewarmScheduled = true;
  generationRuntimePrewarmScheduleToken += 1;
  const scheduleToken = generationRuntimePrewarmScheduleToken;

  const start = () => {
    if (scheduleToken !== generationRuntimePrewarmScheduleToken) return;
    generationRuntimePrewarmIdleCallbackId = null;
    generationRuntimePrewarmTimeoutId = null;
    if (!allowDuringRun && isRunButtonRunning()) {
      generationRuntimePrewarmScheduled = false;
      return;
    }
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    generationRuntimePrewarmAbortController = controller;
    // Wake the container without competing with the upload for inference time.
    generationRuntimePrewarm = fetch("/api/health", {
      cache: "no-store",
      ...(controller ? { signal: controller.signal } : {}),
    })
      .then((response) => (response.ok ? response.json() : null))
      .then((payload) => {
        const runtimeVersion = runCacheRuntimeVersionFromHealthPayload(payload);
        if (runtimeVersion) {
          cachedRunCacheRuntimeVersion = runtimeVersion;
        }
        return payload;
      })
      .catch((error) => {
        if (error?.name !== "AbortError") {
          console.warn("Could not prewarm generation runtime", error);
        }
        if (generationRuntimePrewarmAbortController === controller) {
          generationRuntimePrewarm = null;
          generationRuntimePrewarmScheduled = false;
        }
        return null;
      })
      .finally(() => {
        if (generationRuntimePrewarmAbortController === controller) {
          generationRuntimePrewarmAbortController = null;
        }
      });
  };

  if (!options.eager && typeof window.requestIdleCallback === "function") {
    generationRuntimePrewarmIdleCallbackId = window.requestIdleCallback(start, { timeout: 1500 });
  } else {
    const delayMs = options.eager ? 0 : 400;
    generationRuntimePrewarmTimeoutId = window.setTimeout(start, delayMs);
  }
}

function clearScheduledGenerationRuntimePrewarm() {
  generationRuntimePrewarmScheduleToken += 1;
  generationRuntimePrewarmScheduled = false;
  if (generationRuntimePrewarmIdleCallbackId !== null) {
    if (typeof window.cancelIdleCallback === "function") {
      window.cancelIdleCallback(generationRuntimePrewarmIdleCallbackId);
    }
    generationRuntimePrewarmIdleCallbackId = null;
  }
  if (generationRuntimePrewarmTimeoutId !== null) {
    window.clearTimeout(generationRuntimePrewarmTimeoutId);
    generationRuntimePrewarmTimeoutId = null;
  }
}

function cancelPendingGenerationRuntimePrewarm() {
  clearScheduledGenerationRuntimePrewarm();
  if (generationRuntimePrewarmAbortController) {
    generationRuntimePrewarmAbortController.abort();
    generationRuntimePrewarmAbortController = null;
  }
  generationRuntimePrewarm = null;
}

let vectorPreparation = null;

async function prepareVector(file, preview) {
  if (isCompressedSvgFile(file) || file.size < 256000) return file;
  // Outlined type no longer carries letters. For these path-heavy
  // exports the visible image is already parsed by the browser and
  // typically costs much less to transfer than the XML.
  if (file.size <= MAX_UPLOAD_BODY_BYTES && preview) {
    try {
      const text = await file.text();
      if (!/<(?:[\w.-]+:)?text\b/i.test(text) && !/<!DOCTYPE|<!ENTITY/.test(text)) {
        await preview.decode();
        if (file !== selectedFile) return file;
        return await canvasToPngFile(await svgFileToCanvas(file, preview, text), file, "Could not render SVG.");
      }
    } catch { /* Fall through to the vector reader. */ }
  }
  return packVector(file);
}

async function packVector(file) {
  // Keep editable type and vector paths intact over the wire. Compress
  // large exports without blocking the main thread on a full XML parse.
  if (file.size < 256000 || !window.CompressionStream || !file.stream) return file;
  try {
    const stream = file.stream().pipeThrough(new CompressionStream("gzip"));
    const blob = await new Response(stream).blob();
    if (blob.size < file.size) return new File([blob], fileBaseName(file.name) + ".svgz",
      {type: "image/svg+xml-compressed", lastModified: file.lastModified});
  } catch { /* The server also reads the original SVG. */ }
  return file;
}

async function prepareRunImage(file) {
  if (isCompressedSvgFile(file)) return file;
  if (isSvgFile(file)) {
    const prepared = await (vectorPreparation || prepareVector(file, inputPreview));
    if (!isSvgFile(prepared) || (!seedXInput.value && prepared.size <= MAX_UPLOAD_BODY_BYTES)) return prepared;
    // A browser tap is in the preview's coordinate system. Preserve
    // that correspondence even when SVG CSS overrides the viewBox.
    const canvas = await svgFileToCanvas(file, inputPreview);
    return canvasToPngFile(canvas, file, "Could not rasterize SVG upload.");
  }
  if (isBmpFile(file)) {
    markProgressStep("prepare", "running", "Converting bitmap map.");
    setStatus("Converting BMP map", 4, "running", {
      step: "prepare",
      note: "Converting bitmap upload before extraction.",
    });
    const canvas = await imageFileToCanvas(file);
    return canvasToPngFile(canvas, file, "Could not convert BMP upload.");
  }
  if (requiresJsonUpload(file)) {
    markProgressStep("prepare", "running", "Encoding image map.");
    setStatus("Encoding TIFF map", 4, "running", {
      step: "prepare",
      note: "Preparing raw image upload before extraction.",
    });
  }
  return file;
}

// The server accepts up to 50 MB; keep a client-side ceiling below that so
// pathological uploads still get downscaled in the browser. (The old 3.8 MB
// value worked around Vercel's 4.5 MB body cap; Cloudflare has no such cap,
// and a 413 response still triggers the shrink-and-retry fallback.)
const MAX_UPLOAD_BODY_BYTES = 24_000_000;

async function fitUploadSizeLimit(file) {
  if (!file || file.size <= MAX_UPLOAD_BODY_BYTES || requiresJsonUpload(file)) {
    return file;
  }
  let canvas;
  try {
    canvas = await imageFileToCanvas(file);
  } catch {
    return file;
  }
  markProgressStep("prepare", "running", "Shrinking large upload.");
  setStatus("Shrinking large upload", 4, "running", {
    step: "prepare",
    note: "Downscaling the image to fit the upload size limit.",
  });
  const attempts = [
    { maxDimension: 2048, type: "image/webp", quality: 0.92, extension: "webp" },
    { maxDimension: 2048, type: "image/png", quality: undefined, extension: "png" },
    { maxDimension: 1600, type: "image/jpeg", quality: 0.9, extension: "jpg" },
    { maxDimension: 1280, type: "image/jpeg", quality: 0.85, extension: "jpg" },
  ];
  for (const attempt of attempts) {
    const scaled = downscaleCanvas(canvas, attempt.maxDimension, attempt.type === "image/jpeg");
    const blob = await canvasToBlob(scaled, attempt.type, attempt.quality);
    if (!blob || blob.size > MAX_UPLOAD_BODY_BYTES) continue;
    // Safari silently falls back to PNG when WebP encoding is unsupported.
    const extension = blob.type === "image/webp" ? "webp" : blob.type === "image/jpeg" ? "jpg" : "png";
    if (blob.type !== attempt.type && blob.size > MAX_UPLOAD_BODY_BYTES) continue;
    return new File([blob], `${fileBaseName(file.name)}.${extension}`, {
      type: blob.type,
      lastModified: file.lastModified,
    });
  }
  return file;
}

function downscaleCanvas(canvas, maxDimension, flattenBackground) {
  const scale = Math.min(1, maxDimension / Math.max(canvas.width, canvas.height));
  const target = document.createElement("canvas");
  target.width = Math.max(1, Math.round(canvas.width * scale));
  target.height = Math.max(1, Math.round(canvas.height * scale));
  const context = target.getContext("2d");
  if (flattenBackground) {
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, target.width, target.height);
  }
  context.drawImage(canvas, 0, 0, target.width, target.height);
  return target;
}

async function buildRunCacheKeys(file, formData) {
  if (!window.crypto?.subtle || !file?.arrayBuffer || typeof TextEncoder === "undefined") {
    return { lookupKeys: [], cacheKeysPromise: Promise.resolve([]) };
  }
  try {
    const settingsSignatures = runCacheSettingsSignatures(file, formData);
    const successThresholds = runCacheSuccessThresholds(formData);
    if (!hasCurrentRunCacheHistoryEntries()) {
      return {
        lookupKeys: [],
        compatibleLookupKeys: [],
        cacheKeysPromise: lazyRunCacheKeys(file, settingsSignatures),
        successThresholds,
      };
    }
    const runCacheVersion = await fetchRunCacheRuntimeVersion();
    if (!runCacheVersion) return { lookupKeys: [], cacheKeysPromise: Promise.resolve([]) };
    const [rawImageHash, settingsHash, successSettingsHash] = await Promise.all([
      rawImageContentHash(file),
      sha256Hex(new TextEncoder().encode(settingsSignatures.exact)),
      sha256Hex(new TextEncoder().encode(settingsSignatures.successThresholdCompatible)),
    ]);
    const rawKey = runCacheKey(RUN_CACHE_RAW_VERSION, runCacheVersion, rawImageHash, settingsHash);
    const compatibleRawKey = runCacheKey(
      RUN_CACHE_RAW_VERSION,
      runCacheVersion,
      rawImageHash,
      successSettingsHash,
    );
    if (requiresJsonUpload(file) || isSvgFile(file)) {
      return {
        lookupKeys: [rawKey],
        compatibleLookupKeys: [compatibleRawKey],
        cacheKeysPromise: Promise.resolve(normalizedCacheKeys([rawKey, compatibleRawKey])),
        successThresholds,
      };
    }
    if (!hasCurrentRunCacheHistoryEntries()) {
      return {
        lookupKeys: [rawKey],
        compatibleLookupKeys: [compatibleRawKey],
        cacheKeysPromise: Promise.resolve(normalizedCacheKeys([rawKey, compatibleRawKey])),
        successThresholds,
      };
    }
    const pixelHashPromise = pixelImageContentHash(file);
    const exactCacheKeysPromise = pixelHashPromise
      .then((pixelImageHash) => cacheKeysForHashes({
        runCacheVersion,
        settingsHash,
        rawImageHash,
        pixelImageHash,
      }))
      .catch(() => [rawKey]);
    const compatibleCacheKeysPromise = pixelHashPromise
      .then((pixelImageHash) => cacheKeysForHashes({
        runCacheVersion,
        settingsHash: successSettingsHash,
        rawImageHash,
        pixelImageHash,
      }))
      .catch(() => [compatibleRawKey]);
    const cacheKeysPromise = Promise.all([exactCacheKeysPromise, compatibleCacheKeysPromise])
      .then(([exactKeys, compatibleKeys]) => normalizedCacheKeys([...exactKeys, ...compatibleKeys]));
    const quickPixelHash = await promiseWithTimeout(pixelHashPromise, RUN_CACHE_PIXEL_HASH_WAIT_MS);
    const lookupKeys = cacheKeysForHashes({
      runCacheVersion,
      settingsHash,
      rawImageHash,
      pixelImageHash: quickPixelHash,
    });
    const compatibleLookupKeys = cacheKeysForHashes({
      runCacheVersion,
      settingsHash: successSettingsHash,
      rawImageHash,
      pixelImageHash: quickPixelHash,
    });
    return {
      lookupKeys,
      compatibleLookupKeys,
      cacheKeysPromise,
      lookupKeysPromise: exactCacheKeysPromise,
      compatibleLookupKeysPromise: compatibleCacheKeysPromise,
      successThresholds,
    };
  } catch (error) {
    console.warn("Could not build local run cache key", error);
    return { lookupKeys: [], cacheKeysPromise: Promise.resolve([]) };
  }
}

function runCacheSettingsSignatures(file, formData) {
  return {
    exact: runCacheSettingsSignature(file, formData),
    successThresholdCompatible: runCacheSettingsSignature(file, formData, {
      successThresholdCompatible: true,
    }),
  };
}

function runCacheSettingsSignature(file, formData, options = {}) {
  return JSON.stringify({
    filename_hint: filenameHintCacheValue(file.name || ""),
    settings: Object.fromEntries(
      RUN_CACHE_SETTING_FIELDS.map((field) => [field, normalizedRunCacheSettingValue(field, formData, options)]),
    ),
  });
}

function normalizedRunCacheSettingValue(field, formData, options = {}) {
  const rawValue = formData.has(field) ? String(formData.get(field) ?? "") : null;
  if (field === "city") return normalizedRunCacheCity(rawValue);
  if (field === "include_overlay") return normalizedRunCacheBoolean(rawValue, true);
  if (field === "source_was_svg") return normalizedRunCacheBoolean(rawValue, false);
  if (options.successThresholdCompatible && (field === "min_confidence" || field === "min_control_points")) {
    return RUN_CACHE_SUCCESS_THRESHOLD_TOKEN;
  }
  if (field === "min_confidence") return normalizedRunCacheFloat(rawValue, 0.55, 0, 1);
  if (field === "simplify_px") return normalizedRunCacheFloat(rawValue, 6, 0, 10);
  if (field === "min_control_points") return normalizedRunCacheInteger(rawValue, 3, 0, 12);
  return rawValue;
}

function runCacheSuccessThresholds(formData) {
  return {
    minConfidence: Number(normalizedRunCacheFloat(formData.get("min_confidence"), 0.55, 0, 1)),
    minControlPoints: Number(normalizedRunCacheInteger(formData.get("min_control_points"), 3, 0, 12)),
  };
}

function normalizedRunCacheCity(value) {
  const city = String(value || "").trim();
  if (!city) return "";
  const token = city.toLowerCase().replace(/[^a-z0-9]+/g, "");
  return RUN_CACHE_AUTO_CITY_TOKENS.has(token) ? "" : city;
}

function normalizedRunCacheBoolean(value, defaultValue) {
  if (value === null || value === undefined) return String(Boolean(defaultValue));
  return String(!RUN_CACHE_FALSE_BOOLEAN_TOKENS.has(String(value).trim().toLowerCase()));
}

function normalizedRunCacheFloat(value, defaultValue, minimum, maximum) {
  const text = String(value || "").trim();
  const parsed = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(text)
    ? Number(text)
    : defaultValue;
  const number = Number.isFinite(parsed) ? parsed : defaultValue;
  const clamped = Math.max(minimum, Math.min(maximum, number));
  return String(Math.round(clamped * 10000) / 10000);
}

function normalizedRunCacheInteger(value, defaultValue, minimum, maximum) {
  const text = String(value).trim();
  const parsed = /^[+-]?\d+$/.test(text) ? Number.parseInt(text, 10) : defaultValue;
  const number = Number.isFinite(parsed) ? parsed : defaultValue;
  return String(Math.max(minimum, Math.min(maximum, number)));
}

function lazyRunCacheKeys(file, settingsSignatures) {
  let cacheKeysPromise = null;
  return () => {
    cacheKeysPromise ||= runCacheKeysFromImage(file, settingsSignatures);
    return cacheKeysPromise;
  };
}

async function runCacheKeysFromImage(file, settingsSignatures) {
  const runCacheVersion = await fetchRunCacheRuntimeVersion();
  if (!runCacheVersion) return [];
  const [rawImageHash, settingsHash, successSettingsHash] = await Promise.all([
    rawImageContentHash(file),
    sha256Hex(new TextEncoder().encode(settingsSignatures.exact)),
    sha256Hex(new TextEncoder().encode(settingsSignatures.successThresholdCompatible)),
  ]);
  const rawKey = runCacheKey(RUN_CACHE_RAW_VERSION, runCacheVersion, rawImageHash, settingsHash);
  const compatibleRawKey = runCacheKey(
    RUN_CACHE_RAW_VERSION,
    runCacheVersion,
    rawImageHash,
    successSettingsHash,
  );
  if (requiresJsonUpload(file) || isSvgFile(file)) return normalizedCacheKeys([rawKey, compatibleRawKey]);
  try {
    const pixelImageHash = await pixelImageContentHash(file);
    return normalizedCacheKeys([
      ...cacheKeysForHashes({
        runCacheVersion,
        settingsHash,
        rawImageHash,
        pixelImageHash,
      }),
      ...cacheKeysForHashes({
        runCacheVersion,
        settingsHash: successSettingsHash,
        rawImageHash,
        pixelImageHash,
      }),
    ]);
  } catch (error) {
    return normalizedCacheKeys([rawKey, compatibleRawKey]);
  }
}

function runCacheKey(version, runCacheVersion, imageHash, settingsHash) {
  return [
    version,
    runCacheVersion,
    imageHash,
    settingsHash,
  ].join(":");
}

function cacheKeysForHashes({ runCacheVersion, settingsHash, rawImageHash, pixelImageHash }) {
  const keys = [];
  if (pixelImageHash) {
    keys.push(runCacheKey(RUN_CACHE_PIXEL_VERSION, runCacheVersion, pixelImageHash, settingsHash));
  }
  if (rawImageHash) {
    keys.push(runCacheKey(RUN_CACHE_RAW_VERSION, runCacheVersion, rawImageHash, settingsHash));
  }
  return [...new Set(keys)];
}

function filenameHintCacheValue(filename) {
  if (!filename) return "";
  const baseName = filename.split(/[\\/]/).pop() || "";
  const extensionMatch = baseName.match(/\.([^.]+)$/);
  const extension = extensionMatch ? extensionMatch[1].toLowerCase() : "";
  const stem = extensionMatch ? baseName.slice(0, -extensionMatch[0].length) : baseName;
  const rawTokens = stem
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((token) => token.length >= 2 && !/[0-9]/.test(token));
  const protectedIndexes = filenameHintCachePhraseIndexes(rawTokens);
  const seen = new Set();
  const tokens = [];
  rawTokens.forEach((token, index) => {
    if (!protectedIndexes.has(index) && FILENAME_HINT_CACHE_NOISE_TOKENS.has(token)) return;
    if (seen.has(token)) return;
    seen.add(token);
    tokens.push(token);
  });
  const tokenPart = tokens.join(" ");
  return extension ? `${extension}:${tokenPart}` : tokenPart;
}

function filenameHintCachePhraseIndexes(tokens) {
  const protectedIndexes = new Set();
  FILENAME_HINT_CACHE_ALLOWED_PHRASES.forEach((phrase) => {
    const size = phrase.length;
    for (let index = 0; index <= tokens.length - size; index += 1) {
      if (phrase.every((token, offset) => tokens[index + offset] === token)) {
        phrase.forEach((_token, offset) => protectedIndexes.add(index + offset));
      }
    }
  });
  return protectedIndexes;
}

async function rawImageContentHash(file) {
  return `bytes:${await sha256Hex(await file.arrayBuffer())}`;
}

async function pixelImageContentHash(file) {
  const task = selectedImageHashTask;
  if (task?.file === file) return task.pixelHash();
  return pixelImageContentHashFromFile(file);
}

function createImageHashTask(file) {
  let pixelHashPromise = null;
  return {
    file,
    pixelHash() {
      pixelHashPromise ||= pixelImageContentHashFromFile(file);
      return pixelHashPromise;
    },
  };
}

function scheduleSelectedImageHashWarmup() {
  const task = selectedImageHashTask;
  if (!task || isSvgFile(task.file) || requiresJsonUpload(task.file)) return;
  if (!hasCurrentRunCacheHistoryEntries()) return;
  const start = () => {
    if (selectedImageHashTask === task) {
      task.pixelHash().catch((error) => {
        console.warn("Could not prepare visual cache key", error);
      });
    }
  };
  if (typeof window.requestIdleCallback === "function") {
    window.requestIdleCallback(start, { timeout: 1600 });
  } else {
    window.setTimeout(start, 350);
  }
}

async function pixelImageContentHashFromFile(file) {
  const canvas = await imageFileToCanvas(file);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const header = new TextEncoder().encode(`${canvas.width}x${canvas.height}:rgba:`);
  const bytes = new Uint8Array(header.length + pixels.length);
  bytes.set(header);
  bytes.set(pixels, header.length);
  return `pixels:${await sha256Hex(bytes)}`;
}

function promiseWithTimeout(promise, timeoutMs) {
  return new Promise((resolve) => {
    let settled = false;
    const timer = window.setTimeout(() => {
      if (settled) return;
      settled = true;
      resolve(null);
    }, timeoutMs);
    promise.then(
      (value) => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        resolve(value);
      },
      () => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timer);
        resolve(null);
      },
    );
  });
}

function embeddedRunCachePipelineVersion() {
  const version = window.__MAP_BOUNDARY_PIPELINE_VERSION__;
  if (typeof version !== "string" || !version || version === "__MAP_BOUNDARY_PIPELINE_VERSION__") {
    return null;
  }
  return version;
}

async function fetchRunCacheRuntimeVersion() {
  if (cachedRunCacheRuntimeVersion) return cachedRunCacheRuntimeVersion;
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    if (!response.ok) return null;
    const payload = await response.json();
    cachedRunCacheRuntimeVersion = runCacheRuntimeVersionFromHealthPayload(payload);
    return cachedRunCacheRuntimeVersion;
  } catch (error) {
    console.warn("Could not verify runtime version for local run cache", error);
    return null;
  }
}

function runCacheRuntimeVersionFromHealthPayload(payload) {
  const pipelineVersion = payload?.pipeline_version;
  const runtimeSignature = runCacheRuntimeSignature({
    generation_env: payload?.generation_env,
    ocr: payload?.ocr,
    runtime_dependencies: payload?.runtime_dependencies,
  });
  if (typeof pipelineVersion !== "string" || !pipelineVersion || !runtimeSignature) {
    return null;
  }
  return `${pipelineVersion}|runtime=${runtimeSignature}`;
}

function runCacheRuntimeSignature(runtimeConfig) {
  const stableConfig = stableRunCacheValue(runtimeConfig);
  if (!stableConfig || Object.keys(stableConfig).length === 0) {
    return null;
  }
  return encodeURIComponent(JSON.stringify(stableConfig));
}

function stableRunCacheValue(value) {
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
    return value;
  }
  if (Array.isArray(value)) {
    const items = [];
    for (const item of value) {
      const stableItem = stableRunCacheValue(item);
      if (stableItem === undefined) return undefined;
      items.push(stableItem);
    }
    return items;
  }
  if (!value || typeof value !== "object") return undefined;
  const entries = Object.entries(value)
    .filter(([name]) => typeof name === "string" && name)
    .sort(([leftName], [rightName]) => leftName.localeCompare(rightName));
  const stableObject = {};
  for (const [name, nestedValue] of entries) {
    const stableNestedValue = stableRunCacheValue(nestedValue);
    if (stableNestedValue === undefined) return undefined;
    stableObject[name] = stableNestedValue;
  }
  return stableObject;
}

async function sha256Hex(bytes) {
  const digest = await window.crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)]
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");
}

function isSvgFile(file) {
  return file?.type === "image/svg+xml" || /\.svgz?$/i.test(file?.name || "");
}

function isCompressedSvgFile(file) {
  const type = String(file?.type || "").toLowerCase();
  return type === "image/svg+xml-compressed" || /\.svgz$/i.test(file?.name || "");
}

function isBmpFile(file) {
  const type = String(file?.type || "").toLowerCase();
  return type === "image/bmp" || type === "image/x-ms-bmp" || /\.bmp$/i.test(file?.name || "");
}

function isTiffFile(file) {
  const type = String(file?.type || "").toLowerCase();
  return type === "image/tiff" || type === "image/x-tiff" || /\.tiff?$/i.test(file?.name || "");
}

function isAvifFile(file) {
  const type = String(file?.type || "").toLowerCase();
  return type === "image/avif" || /\.avif$/i.test(file?.name || "");
}

function requiresJsonUpload(file) {
  return isTiffFile(file);
}

function shouldUseServerNormalizedCacheLookup(file) {
  return isAvifFile(file);
}

function fileBaseName(filename) {
  return (filename || "map-upload").replace(/\.[^.]+$/, "") || "map-upload";
}

async function svgFileToCanvas(file, preview, text) {
  // Discover the root viewport without constructing a DOM for the road network.
  const head = (text || await file.slice(0, 64000).text()).slice(0, 64000);
  const root = head.replace(/<!--[\s\S]*?-->/g, "").match(/<svg\b[^>]+>/);
  const size = svgRasterSize(root ? root[0] + "</svg>" : head);
  if (!preview?.naturalWidth || file !== selectedFile) return imageFileToCanvas(file, size);
  const canvas = Object.assign(document.createElement("canvas"), size);
  canvas.getContext("2d").drawImage(preview, 0, 0, size.width, size.height);
  return canvas;
}

function svgRasterSize(svgText) {
  const fallback = { width: 1600, height: 1000 };
  const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
  const svg = doc.documentElement;
  if (!svg || svg.nodeName.toLowerCase() !== "svg") return fallback;

  const viewBox = (svg.getAttribute("viewBox") || "")
    .trim()
    .split(/[\s,]+/)
    .map((value) => Number.parseFloat(value));
  const viewBoxWidth = viewBox.length === 4 && Number.isFinite(viewBox[2]) ? viewBox[2] : null;
  const viewBoxHeight = viewBox.length === 4 && Number.isFinite(viewBox[3]) ? viewBox[3] : null;
  const width = parseSvgLength(svg.getAttribute("width")) || viewBoxWidth || fallback.width;
  const height = parseSvgLength(svg.getAttribute("height")) || viewBoxHeight || fallback.height;
  const maxDimension = SVG_RASTER_MAX_DIMENSION;
  const scale = Math.min(1, maxDimension / Math.max(width, height));
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

function parseSvgLength(value) {
  if (!value) return null;
  const trimmed = value.trim();
  if (trimmed.endsWith("%")) return null;
  const parsed = Number.parseFloat(trimmed);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
}

function imageFileToCanvas(file, targetSize = null) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = targetSize?.width || image.naturalWidth || 1;
      canvas.height = targetSize?.height || image.naturalHeight || 1;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(image.src);
      resolve(canvas);
    };
    image.onerror = err => { URL.revokeObjectURL(image.src); reject(err); };
    image.src = URL.createObjectURL(file);
  });
}

function canvasToBlob(canvas, type, quality) {
  return new Promise((resolve) => canvas.toBlob(resolve, type, quality));
}

async function canvasToPngFile(canvas, sourceFile, failureMessage) {
  const blob = await canvasToBlob(canvas, "image/png");
  if (!blob) {
    throw new Error(failureMessage);
  }
  return new File([blob], `${fileBaseName(sourceFile.name)}.png`, {
    type: "image/png",
    lastModified: sourceFile.lastModified,
  });
}

async function uploadFetchOptions(formData, file, options = {}) {
  const requestOptions = {
    method: "POST",
    ...(options.signal ? { signal: options.signal } : {}),
  };
  if (!options.forceJson && !requiresJsonUpload(file)) {
    return { ...requestOptions, body: formData };
  }
  return {
    ...requestOptions,
    headers: { "Content-Type": "application/json" },
    body: await uploadJsonPayload(formData, file),
  };
}

async function uploadJsonPayload(formData, file) {
  const fields = {};
  formData.forEach((value, name) => {
    if (name === "image" || value instanceof File) return;
    fields[name] = String(value);
  });
  return JSON.stringify({
    image: {
      filename: file.name || "uploaded-image",
      content_type: file.type || "",
      data_base64: await fileToBase64(file),
    },
    fields,
  });
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || "");
      const comma = result.indexOf(",");
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.onerror = () => reject(reader.error || new Error("Could not read image upload."));
    reader.readAsDataURL(file);
  });
}

// This server emits one JSON data line per SSE event. A fetch chunk can
// split anywhere, including between the bytes of a non-ASCII place name.
const finalRunStatuses = new Set(["complete", "needs_city", "needs_selection", "failed", "error"]);

async function readRunEvents(body, signal, onProgress) {
  if (!body) return null;
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let tail = "", kind = "", data = "";
  try {
    while (true) {
      let chunk;
      try {
        chunk = await reader.read();
      } catch (error) {
        if (signal?.aborted) throw error;
        return null;
      }
      if (signal?.aborted) throw new DOMException("Run cancelled", "AbortError");
      if (chunk.done) return null;
      const {value} = chunk;
      const lines = decoder.decode(value, {stream: true}).split("\n");
      lines[0] = tail + lines[0];
      tail = lines.pop();
      for (const raw of lines) {
        const line = raw.endsWith("\r") ? raw.slice(0, -1) : raw;
        if (line.startsWith("event:")) kind = line.slice(6).trim();
        if (line.startsWith("data:")) data = line.slice(5);
        if (line !== "") continue;
        if (kind && data) {
          let event;
          try {
            event = JSON.parse(data);
          } catch {
            return null;
          }
          if (kind === "update" && finalRunStatuses.has(event.status)) return event;
          onProgress?.(kind, event);
        }
        kind = data = "";
      }
    }
  } finally {
    // Release a truncated response or a cancelled run even if the caller
    // stopped listening between chunks. The server keeps the run by ID.
    reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

async function requestRun(options, onProgress) {
  const headers = new Headers(options.headers);
  if (typeof ReadableStream === "function" && typeof TextDecoder === "function") {
    headers.set("Accept", "text/event-stream");
  }
  const response = await fetch("/api/runs", {...options, headers});
  if (!response.ok || !response.headers.get("Content-Type")?.startsWith("text/event-stream")) {
    // Older servers return a status URL. Serverless runs can return inline JSON.
    return {response, payload: await responseJsonOrNull(response)};
  }
  const id = response.headers.get("X-Run-Id");
  if (!id) throw new Error("The builder did not return a run ID.");
  const terminal = await readRunEvents(
    response.body, options.signal, (kind, event) => onProgress?.(id, kind, event),
  );
  // Reconnect by ID after truncation, never upload the same image again.
  if (!terminal) return {response, payload: {id}};
  const payload = terminal.result || {id, status: terminal.status, summary: terminal.details};
  return {response, payload, terminal};
}

async function tryCityRetry(runId, formData, file, signal, onProgress) {
  if (!window.crypto?.subtle || !file.arrayBuffer) return null;
  const retry = new FormData();
  for (const [key, value] of formData) {
    if (typeof value === "string") retry.append(key, value);
  }
  retry.set("resume_id", runId);
  retry.set("image_sha256", await sha256Hex(await file.arrayBuffer()));
  const run = await requestRun({method: "POST", body: retry, signal}, onProgress);
  // An expired container, changed settings, or an older server needs the image.
  if ([400, 404, 409].includes(run.response.status)) return null;
  return run;
}

async function postRunUpload(formData, file, options = {}, onProgress) {
  let run = await requestRun(await uploadFetchOptions(formData, file, options), onProgress);
  if (shouldRetryWithJsonUpload(run.response, run.payload, file, options)) {
    markProgressStep("prepare", "running", "Retrying upload.");
    setStatus("Retrying upload", 8, "running", {
      step: "prepare",
      note: "Switching to a raw image transport.",
    });
    run = await requestRun(await uploadFetchOptions(formData, file, {...options, forceJson: true}), onProgress);
  }
  return run;
}

async function postReportUpload(formData, file, options = {}) {
  let response = await fetch("/api/reports", await uploadFetchOptions(formData, file, options));
  let payload = await responseJsonOrNull(response);
  if (shouldRetryWithJsonUpload(response, payload, file, options)) {
    response = await fetch(
      "/api/reports",
      await uploadFetchOptions(formData, file, { ...options, forceJson: true }),
    );
    payload = await responseJsonOrNull(response);
  }
  return { response, payload };
}

function shouldRetryWithJsonUpload(response, payload, file, options = {}) {
  if (options.forceJson || requiresJsonUpload(file) || !file?.arrayBuffer) return false;
  if (response.status !== 403 || payload !== null) return false;
  return true;
}

async function responseJsonOrNull(response) {
  try {
    return await response.json();
  } catch (error) {
    return null;
  }
}

function uploadErrorMessage(response, fallback) {
  if (response.status === 403) return "Upload was blocked before it reached the builder.";
  if (response.status === 413) return "Upload is too large.";
  return fallback;
}

function showRunProgress(runId, kind, event) {
  latestRunId = runId;
  if (kind === "update") {
    if (!proposalRun?.pending || proposalRun.id !== runId) applyEvent(event);
    return;
  }
  if (latestRunStatus !== "running") return;
  if (kind === "proposals") {
    if (proposalRun?.id === runId || !inputPreview.naturalWidth) return;
    showProposals({id: runId, summary: event, pending: true});
  } else if (kind === "trace") {
    const first = !tracePreview.hasAttribute("viewBox");
    showTrace(event.geometry, event.width, event.height);
    imageToggle.querySelector('[data-image-mode="overlay"]').textContent = "Draft";
    setImageMode(first ? "overlay" : activeImageMode);
  }
}

async function finishRunStream(runId, event) {
  latestRunId = runId;
  stopEstimatedProgress();
  if (event.status === "needs_selection") {
    finishProposals(runId, event.details);
    return;
  }
  if (proposalRun?.pending && proposalRun.id === runId) clearProposals();
  applyEvent(event);
  if (event.status === "complete") {
    await loadArtifacts(runId, event.result);
    if (latestRunId !== runId) return;
    markAllProgressStepsDone();
  } else if (event.status === "needs_city") {
    if (event.vector_preview && event.details?.pixel_geometry) {
      applyNeedsCityStatus({id: runId, summary: event.details}, runId);
    } else {
      await loadNeedsCitySnapshot(runId);
    }
  } else if (event.status === "error") {
    finishWithError(event.message);
  } else {
    await loadFailureSnapshot(runId);
  }
  if (latestRunId === runId) updateRunButton();
}

function connectEvents(runId) {
  eventSource?.close();
  latestRunId = runId;
  const stream = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
  eventSource = stream;
  for (const kind of ["proposals", "trace", "update"]) {
    stream.addEventListener(kind, async message => {
      if (eventSource !== stream || latestRunId !== runId) return;
      const event = JSON.parse(message.data);
      if (kind === "update" && finalRunStatuses.has(event.status)) {
        stream.close();
        try {
          await finishRunStream(runId, event);
        } catch (error) {
          if (eventSource === stream && latestRunId === runId) finishWithError(error.message);
        }
      } else {
        showRunProgress(runId, kind, event);
      }
    });
  }
  stream.onerror = () => {
    if (eventSource === stream && latestRunId === runId && stream.readyState === EventSource.CLOSED) {
      finishWithError("Could not reconnect to this run.");
    }
  };
}

function applyInlineRun(status, options = {}) {
  stopEstimatedProgress();
  latestRunId = status.id || latestRunId;
  latestRunEvents = status.events || latestRunEvents;
  latestRunStatus = "completed";
  latestRunSummary = status.summary || null;
  latestRunProfile = status.profile || null;
  for (const event of status.events || []) {
    applyEvent(event);
  }
  const artifacts = status.artifacts || {};
  if (artifacts.overlay_data_url) {
    overlayPreview.src = artifacts.overlay_data_url;
    overlayPreview.classList.add("ready");
    setImageMode("overlay");
    updateImagePane();
  }
  if (artifacts.geojson_inline) {
    latestGeojson = artifacts.geojson_inline;
    if (!artifacts.overlay_data_url) showFinalTrace(latestGeojson.metadata, false);
    updateGeojsonPane(latestGeojson);
    downloadLink.href = URL.createObjectURL(
      new Blob([JSON.stringify(latestGeojson, null, 2)], {
        type: "application/geo+json",
      }),
    );
    setGeojsonDownloadName(downloadLink, historyTitle(status));
    downloadLink.classList.remove("disabled");
    downloadLink.removeAttribute("aria-disabled");
    copyButton.disabled = false;
    showOutputActions();
    renderBoundary(latestGeojson);
  }
  if (status.summary) workspaceTitle.textContent = `${status.summary.city || status.city} boundary`;
  setStatus("Boundary export ready", 100, "complete");
  markAllProgressStepsDone();
  activateTab(artifacts.overlay_data_url || tracePreview.hasAttribute("viewBox") ? "input" : "boundary");
  queueHistorySave({
    id: status.id,
    filename: status.filename,
    city: status.city,
    summary: status.summary,
    profile: status.profile,
    geojson: latestGeojson,
    overlaySrc: artifacts.overlay_data_url,
    cacheKey: options.cacheKey || pendingRunCacheKey,
    cacheKeys: options.cacheKeys || pendingRunCacheKeys,
    cacheKeysPromise: options.cacheKeysPromise || pendingRunCacheKeysPromise,
  });
  pendingRunCacheKey = null;
  pendingRunCacheKeys = [];
  pendingRunCacheKeysPromise = null;
  updateRunButton();
  updateReportTrigger();
}

function applyEvent(event) {
  const failed = isFailureEvent(event);
  if (event.status === "complete" || failed || event.stage !== "queued") {
    stopEstimatedProgress();
  }
  latestRunEvents = [...latestRunEvents, event].slice(-20);
  const label = stageLabels[event.stage] || event.stage;
  const displayMessage = failed ? event.details?.error || event.message || label : event.message || label;
  const step = progressStepForEvent(event);
  if (event.status === "complete") {
    latestRunStatus = "completed";
    markAllProgressStepsDone();
  } else if (event.status === "needs_city" || event.stage === "needs_city") {
    latestRunStatus = "needs_city";
    markPreviousProgressStepsDone("georeference");
    markProgressStep("georeference", "pending", "Waiting for a city name.");
  } else if (failed) {
    latestRunStatus = "failed";
    latestRunError = displayMessage || latestRunError;
    markProgressStep(step || activeProgressStep || "georeference", "error", displayMessage);
  } else if (step) {
    markPreviousProgressStepsDone(step);
    markProgressStep(step, "running", humanProgressMessage(event));
  }
  setStatus(displayMessage, progressPercentForEvent(event), failed ? "error" : event.status, {
    step,
    note: humanProgressNote(event),
  });
  if (failed) {
    clearDraft();
    updateImagePane();
    showFailureReport();
    updateRunButton();
  }
}

function isFailureEvent(event) {
  return event?.status === "error" || event?.status === "failed" || event?.stage === "failed";
}

function setStatus(message, percent, status = "running", options = {}) {
  setProgressPanelState(status);
  statusText.textContent = message;
  const clamped = Math.max(0, Math.min(100, Math.round(percent)));
  progressValue = status === "complete" ? 100 : Math.max(progressValue, clamped);
  const step = options.step || activeProgressStep;
  percentText.textContent = progressLabel(status, step);
  progressNote.textContent = options.note || defaultProgressNote(status, step);
  progressFill.style.width = `${progressValue}%`;
  progressMeter.setAttribute("aria-valuenow", String(progressValue));
  if (status === "error") {
    progressFill.style.background = "var(--ink)";
    progressMeter.classList.add("error");
  } else {
    progressFill.style.background = "";
    progressMeter.classList.remove("error");
  }
}

function setProgressPanelState(status) {
  const isRunning = status === "running" || status === "queued";
  const isError = status === "error";
  const needsCity = status === "needs_city";
  progressPanel.hidden = !(isRunning || isError || needsCity);
  progressPanel.classList.toggle("is-running", isRunning);
}

function startEstimatedProgress() {
  stopEstimatedProgress();
  estimatedProgressStartedAt = performance.now();
  applyEstimatedProgress();
  estimatedProgressTimer = window.setInterval(applyEstimatedProgress, 350);
}

function stopEstimatedProgress() {
  if (!estimatedProgressTimer) return;
  window.clearInterval(estimatedProgressTimer);
  estimatedProgressTimer = null;
}

function applyEstimatedProgress() {
  if (latestRunStatus !== "running") {
    stopEstimatedProgress();
    return;
  }
  const elapsed = performance.now() - estimatedProgressStartedAt;
  let milestone = estimatedProgressStages[0];
  for (const stage of estimatedProgressStages) {
    if (elapsed >= stage.afterMs) milestone = stage;
  }
  markPreviousProgressStepsDone(milestone.key);
  markProgressStep(milestone.key, "running", milestone.note);
  setStatus(milestone.message, milestone.percent, "running", {
    step: milestone.key,
    note: milestone.note,
  });
}

function resetProgressSteps() {
  stepStates = new Map(
    progressSteps.map((step) => [
      step.key,
      {
        state: "pending",
        message: step.idle,
      },
    ]),
  );
  activeProgressStep = null;
  renderProgressSteps();
}

function markProgressStep(key, state, message) {
  if (!key || !stepStates.has(key)) return;
  activeProgressStep = state === "done" ? activeProgressStep : key;
  const step = progressSteps.find((item) => item.key === key);
  stepStates.set(key, {
    state,
    message: message || step?.[state] || step?.running || "",
  });
  renderProgressSteps();
}

function markPreviousProgressStepsDone(key) {
  const index = progressSteps.findIndex((step) => step.key === key);
  if (index < 0) return;
  for (const step of progressSteps.slice(0, index)) {
    const old = stepStates.get(step.key);
    if (old?.state !== "done") {
      stepStates.set(step.key, {
        state: "done",
        message: step.done,
      });
    }
  }
  renderProgressSteps();
}

function markAllProgressStepsDone() {
  for (const step of progressSteps) {
    stepStates.set(step.key, {
      state: "done",
      message: step.done,
    });
  }
  activeProgressStep = "export";
  renderProgressSteps();
}

function renderProgressSteps() {
  timeline.innerHTML = progressSteps
    .map((step) => {
      const status = stepStates.get(step.key) || { state: "pending", message: step.idle };
      return `
        <li class="${escapeHtml(status.state)}" title="${escapeHtml(status.message)}">
          <span class="step-dot" aria-hidden="true"></span>
          <span>
            <b>${escapeHtml(step.shortTitle || step.title)}</b>
          </span>
        </li>
      `;
    })
    .join("");
}

function progressStepForEvent(event) {
  return {
    queued: "prepare",
    inspect: "prepare",
    extract: "extract",
    ocr: "labels",
    georeference: "georeference",
    export: "export",
    complete: "export",
  }[event.stage] || activeProgressStep;
}

function progressPercentForEvent(event) {
  const percent = Number(event.percent || 0);
  if (event.status === "complete" || event.stage === "complete") return 100;
  if (event.status === "error") return progressValue;
  if (event.stage === "queued") return 4;
  if (event.stage === "inspect") return 12;
  if (event.stage === "extract") return percent < 30 ? 28 : 38;
  if (event.stage === "ocr") return 52;
  if (event.stage === "georeference") {
    if (percent < 60) return 64;
    if (percent < 75) return 76;
    return 84;
  }
  if (event.stage === "export") return 92;
  return percent;
}

function humanProgressMessage(event) {
  if (event.stage === "queued") return "Run queued.";
  if (event.stage === "inspect") return "Preparing image.";
  if (event.stage === "extract") return event.percent < 30 ? "Tracing boundary." : "Area traced.";
  if (event.stage === "ocr") return "Reading labels.";
  if (event.stage === "georeference") return "Fitting map.";
  if (event.stage === "export") return "Finalizing export.";
  return event.message || stageLabels[event.stage] || "";
}

function humanProgressNote(event) {
  if (event.stage === "queued" || event.stage === "inspect") {
    return "The image is being prepared.";
  }
  if (event.stage === "ocr") {
    return "Reading labels for georeferencing.";
  }
  if (event.stage === "extract") {
    return "Separating the service area from the map.";
  }
  if (event.stage === "georeference") {
    return "Matching labels and roads.";
  }
  if (event.stage === "export") {
    return "Writing GeoJSON and preview.";
  }
  if (event.stage === "complete") {
    return "GeoJSON and preview are ready.";
  }
  return "";
}

function progressLabel(status, stepKey) {
  if (status === "complete") return "Done";
  if (status === "needs_city") return "Needs city";
  if (status === "error") return "Issue";
  const index = progressSteps.findIndex((step) => step.key === stepKey);
  return index >= 0 ? `Step ${index + 1}/${progressSteps.length}` : selectedFile ? "Ready" : "Idle";
}

function defaultProgressNote(status, stepKey) {
  if (status === "complete") return "GeoJSON and previews are ready.";
  if (status === "needs_city") return "Enter a city below to finish georeferencing.";
  if (status === "error") return "The run needs attention.";
  const step = progressSteps.find((item) => item.key === stepKey);
  if (!step) return selectedFile ? "Review settings, then run the boundary export." : "Add a map screenshot to start.";
  return stepStates.get(step.key)?.message || step.running;
}

async function loadArtifacts(runId, result) {
  const status = result ?? await fetchJson(`/api/runs/${runId}`);
  if (latestRunId !== runId) return;
  latestRunId = status.id || runId;
  latestRunStatus = status.status === "complete" ? "completed" : status.status || latestRunStatus;
  latestRunSummary = status.summary || null;
  latestRunProfile = status.profile || null;
  const artifacts = status.artifacts || {};
  // Keep the decoded local screenshot when it matches the processed raster.
  // Server-side conversions and resized inputs can have different dimensions.
  const {image_width: width, image_height: height} = status.summary || {};
  const localInput = inputPreview.src.startsWith("blob:") && inputPreview.naturalWidth > 0
    && Math.abs(inputPreview.naturalWidth * height / inputPreview.naturalHeight - width) < Math.max(1, .005 * width);
  if (artifacts.input && !localInput) {
    releasePreview();
    inputPreview.src = artifacts.input;
    inputPreview.classList.add("ready");
    updateImagePane();
  }
  const keepOriginal = tracePreview.hasAttribute("viewBox") && activeImageMode === "original";
  clearDraft();
  if (artifacts.overlay) {
    overlayPreview.src = artifacts.overlay;
    overlayPreview.classList.add("ready");
    setImageMode(keepOriginal ? "original" : "overlay");
    updateImagePane();
  }
  if (artifacts.geojson) {
    const geojson = status.geojson ?? await fetchJson(artifacts.geojson);
    if (latestRunId !== runId) return;
    latestGeojson = geojson;
    if (!artifacts.overlay) showFinalTrace(latestGeojson.metadata, keepOriginal);
    updateGeojsonPane(latestGeojson);
    // The container can go to sleep before the user downloads the file.
    // Retain the already decoded result for the lifetime of this preview.
    downloadLink.href = URL.createObjectURL(
      new Blob([JSON.stringify(geojson, null, 2)], {type: "application/geo+json"}),
    );
    setGeojsonDownloadName(downloadLink, historyTitle(status));
    downloadLink.classList.remove("disabled");
    downloadLink.removeAttribute("aria-disabled");
    copyButton.disabled = false;
    showOutputActions();
    renderBoundary(latestGeojson);
  }
  if (status.summary) workspaceTitle.textContent = `${status.summary.city || status.city} boundary`;
  activateTab(artifacts.overlay || tracePreview.hasAttribute("viewBox") ? "input" : "boundary");
  queueHistorySave({
    id: status.id,
    filename: status.filename,
    city: status.city,
    summary: status.summary,
    profile: status.profile,
    geojson: latestGeojson,
    overlaySrc: artifacts.overlay,
    cacheKey: pendingRunCacheKey,
    cacheKeys: pendingRunCacheKeys,
    cacheKeysPromise: pendingRunCacheKeysPromise,
  });
  pendingRunCacheKey = null;
  pendingRunCacheKeys = [];
  pendingRunCacheKeysPromise = null;
  updateReportTrigger();
}

async function loadFailureSnapshot(runId) {
  try {
    const status = await fetchJson(`/api/runs/${runId}`);
    if (latestRunId !== runId) return;
    latestRunId = status.id || runId;
    latestRunStatus = "failed";
    latestRunError = status.error || latestRunError;
    latestRunEvents = Array.isArray(status.events) ? status.events : latestRunEvents;
    latestRunSummary = status.summary || latestRunSummary;
    latestRunProfile = status.profile || latestRunProfile;
    showFailureReport();
  } catch (error) {
    console.warn("Could not load failed run details", error);
  }
}

async function loadNeedsCitySnapshot(runId) {
  try {
    const status = await fetchJson(`/api/runs/${runId}`);
    if (latestRunId !== runId) return;
    applyNeedsCityStatus(status, runId);
  } catch (error) {
    console.warn("Could not load run details for the city prompt", error);
    if (latestRunId === runId) applyNeedsCityStatus({}, runId);
  }
}

function applyNeedsCityStatus(status, runId = null) {
  stopEstimatedProgress();
  latestRunId = status.id || runId || latestRunId;
  latestRunStatus = "needs_city";
  latestRunError = null;
  latestRunEvents = Array.isArray(status.events) && status.events.length ? status.events : latestRunEvents;
  latestRunSummary = status.summary || latestRunSummary;
  latestRunProfile = status.profile || latestRunProfile;
  pendingRunCacheKey = null;
  pendingRunCacheKeys = [];
  pendingRunCacheKeysPromise = null;
  const artifacts = status.artifacts || {};
  if (artifacts.input && !inputPreview.classList.contains("ready")) {
    releasePreview();
    inputPreview.src = artifacts.input;
    inputPreview.classList.add("ready");
  }
  const keepOriginal = tracePreview.hasAttribute("viewBox") && activeImageMode === "original";
  clearDraft();
  const overlaySrc = artifacts.overlay || artifacts.overlay_data_url;
  if (!overlaySrc) showFinalTrace(latestRunSummary, keepOriginal);
  if (overlaySrc) {
    overlayPreview.src = overlaySrc;
    overlayPreview.classList.add("ready");
    setImageMode(keepOriginal ? "original" : "overlay");
  }
  updateImagePane();
  hideFailureReport();
  markPreviousProgressStepsDone("georeference");
  const proposal = latestRunSummary?.suggested_placement;
  markProgressStep("georeference", "pending",
    proposal ? "Review the suggested placement." : "Waiting for a city name.");
  showNeedsCityPanel(latestRunSummary?.needs_city || null);
  const manualButton = document.querySelector("#manualButton");
  manualButton.hidden = !latestRunSummary?.pixel_geometry;
  const options = latestRunSummary?.location_options;
  const nearby = options?.length === 1 && !options[0].suggestion && options[0].label;
  manualButton.textContent = proposal ? "Review placement" : nearby ? `Place near ${nearby}` : "Place manually";
  const area = latestRunSummary?.selected_proposal;
  const subject = area ? `area ${area}` : "the boundary";
  const attempted = latestRunSummary?.city_input;
  if (latestRunSummary?.not_to_scale) {
    setStatus("This map is marked as not to scale", 100, "needs_city", {
      note: `Placement will be approximate. Use landmarks to align ${subject} before saving.`,
    });
  } else if (proposal) {
    const reason = latestRunSummary?.placement_review_reason;
    let note = `We found ${proposal.matches} matches. Review ${subject} on the map or try another city.`;
    if (reason === "uneven_scale") {
      note = `The streets line up unevenly. Check ${subject} against landmarks before saving.`;
    } else if (reason === "limited_coverage") {
      note = `The matches cover only part of the map. Check the far edges of ${subject} before saving.`;
    } else if (reason === "approximate_labels") {
      note = `${proposal.matches} map labels suggest this area. Check ${subject} against landmarks before saving.`;
    }
    setStatus(`Check the placement near ${proposal.city}`, 100, "needs_city", { note });
  } else {
    setStatus(attempted ? `No reliable match near ${attempted}` : "Where is this map?", 100, "needs_city", {
      note: attempted ? `Try another city or place ${subject} manually.`
        : `We traced ${subject}. Enter a city and state or country to help locate it.`,
    });
  }
  activateTab("input");
  updateRunButton();
  updateReportTrigger();
}

function showNeedsCityPanel(needsCity) {
  const labels = Array.isArray(needsCity?.sample_labels)
    ? needsCity.sample_labels.filter((label) => typeof label === "string" && label.trim()).slice(0, 8)
    : [];
  const details = document.querySelector("#mapLabels");
  details.hidden = labels.length === 0;
  details.open = false;
  needsCityLabels.textContent = labels.join(", ");
  const unscaled = Boolean(latestRunSummary?.not_to_scale);
  needsCityPanel.querySelector("label").hidden = needsCityButton.hidden = unscaled;
  const hint = latestRunSummary?.suggested_placement;
  needsCityInput.value = cityForSelectedImage || cityInput.value.trim();
  needsCityButton.disabled = !selectedFile;
  needsCityPanel.hidden = false;
  if (!unscaled && !hint) window.setTimeout(() => needsCityInput.focus(), 0);
}

function hideNeedsCityPanel() {
  needsCityPanel.hidden = true;
}

function queueHistorySave(payload) {
  if (!payload.geojson) return;
  saveHistoryEntry(payload).catch((error) => {
    console.warn("Could not save generation history", error);
  });
}

async function saveHistoryEntry(payload) {
  const payloadId = String(payload.id || "");
  const title = historyTitle(payload);
  const fallbackFilename = selectedFile?.name || "Map screenshot";
  const inputImagePromise = imageUrlToStoredDataUrl(inputPreview.src);
  const overlayImagePromise = imageUrlToStoredDataUrl(payload.overlaySrc);
  const payloadCacheKeys = normalizedCacheKeys([
    ...(payload.cacheKeys || []),
    ...(await cacheKeysFromPromise(payload.cacheKeysPromise)),
    payload.cacheKey,
  ]);
  const existing = historyEntries.find((entry) => (
    entry.id === payloadId || cacheKeysOverlap(payloadCacheKeys, entryCacheKeys(entry))
  ));
  const [inputImage, overlayImage] = await Promise.all([
    inputImagePromise,
    overlayImagePromise,
  ]);
  const entry = {
    id: String(payload.id || existing?.id || Date.now()),
    title: existing?.renamedAt ? existing.title : title,
    filename: payload.filename || fallbackFilename,
    city: payload.summary?.city || payload.city || "Auto",
    createdAt: existing?.createdAt || Date.now(),
    starred: Boolean(existing?.starred),
    renamedAt: existing?.renamedAt || null,
    summary: payload.summary || null,
    profile: payload.profile || null,
    geojson: payload.geojson,
    inputImage,
    overlayImage,
    cacheKey: payloadCacheKeys[0] || existing?.cacheKey || null,
    cacheKeys: normalizedCacheKeys([...payloadCacheKeys, ...entryCacheKeys(existing)]),
  };
  upsertHistoryEntry(entry, latestRunId === payload.id);
}

function historyTitle(payload) {
  const city = payload.summary?.city || payload.city;
  const area = payload.summary?.selected_proposal;
  if (area) return `${city || "Map"} · Area ${area}`;
  if (city && city !== "Auto") return `${city} boundary`;
  if (payload.filename) return payload.filename;
  return selectedFile?.name || "Generated boundary";
}

function upsertHistoryEntry(entry, activate = true) {
  if (activate) activeHistoryId = entry.id;
  historyEntries = [
    entry,
    ...historyEntries.filter((item) => (
      item.id !== entry.id && !cacheKeysOverlap(entryCacheKeys(entry), entryCacheKeys(item))
    )),
  ];
  persistHistoryEntries();
  renderHistory();
}

function loadHistoryEntries() {
  try {
    const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return sortHistoryEntries(
      parsed.filter((entry) => entry && entry.id && entry.geojson).map((entry) => ({
        ...entry,
        id: String(entry.id),
        title: normalizeHistoryTitle(entry.title || entry.filename || "Generated boundary") || "Generated boundary",
        createdAt: Number(entry.createdAt) || Date.now(),
        starred: Boolean(entry.starred),
        renamedAt: Number(entry.renamedAt) || null,
        cacheKey: typeof entry.cacheKey === "string" ? entry.cacheKey : null,
        cacheKeys: Array.isArray(entry.cacheKeys)
          ? normalizedCacheKeys(entry.cacheKeys.filter((key) => typeof key === "string"))
          : [],
      })),
    );
  } catch (error) {
    console.warn("Could not load generation history", error);
    return [];
  }
}

function persistHistoryEntries() {
  let entries = sortHistoryEntries(historyEntries).slice(0, MAX_HISTORY_ENTRIES);
  entries = trimHistoryEntries(entries);
  try {
    localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(entries));
    historyEntries = entries;
  } catch (error) {
    const lighterEntries = trimHistoryEntries(entries.map((entry) => ({
      ...entry,
      inputImage: null,
      overlayImage: null,
    })));
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(lighterEntries));
      historyEntries = lighterEntries;
    } catch (retryError) {
      console.warn("Could not persist generation history", retryError);
    }
  }
}

function trimHistoryEntries(entries) {
  const next = [...entries];
  while (next.length > 1 && JSON.stringify(next).length > MAX_HISTORY_BYTES) {
    let removeIndex = next.length - 1;
    for (let index = next.length - 1; index >= 0; index -= 1) {
      if (!next[index].starred) {
        removeIndex = index;
        break;
      }
    }
    next.splice(removeIndex, 1);
  }
  return next;
}

function sortHistoryEntries(entries) {
  return [...entries].sort((a, b) => {
    if (Boolean(a.starred) !== Boolean(b.starred)) return a.starred ? -1 : 1;
    return Number(b.createdAt || 0) - Number(a.createdAt || 0);
  });
}

function findCachedHistoryEntry(cacheKeys) {
  const keys = normalizedCacheKeys(Array.isArray(cacheKeys) ? cacheKeys : [cacheKeys]);
  if (!keys.length) return null;
  return sortHistoryEntries(historyEntries).find((entry) => (
    cacheKeysOverlap(keys, entryCacheKeys(entry)) && entry.geojson
  )) || null;
}

function hasCachedRunHistoryEntries() {
  return historyEntries.some((entry) => entry?.geojson && entryCacheKeys(entry).length);
}

function hasCurrentRunCacheHistoryEntries() {
  const runtimeVersion = cachedRunCacheRuntimeVersion;
  if (runtimeVersion) {
    return historyEntries.some((entry) => (
      entry?.geojson && entryCacheKeys(entry).some((key) => (
        runCacheKeyMatchesPipelineVersion(key, runtimeVersion)
      ))
    ));
  }
  const pipelineVersion = embeddedRunCachePipelineVersionValue;
  if (!pipelineVersion) return hasCachedRunHistoryEntries();
  return historyEntries.some((entry) => (
    entry?.geojson && entryCacheKeys(entry).some((key) => (
      runCacheKeyMatchesPipelineVersion(key, pipelineVersion)
    ))
  ));
}

function runCacheKeyMatchesPipelineVersion(key, pipelineVersion) {
  return [
    RUN_CACHE_RAW_VERSION,
    RUN_CACHE_PIXEL_VERSION,
  ].some((version) => (
    key.startsWith(`${version}:${pipelineVersion}:`) ||
    key.startsWith(`${version}:${pipelineVersion}|`)
  ));
}

async function cacheKeysFromPromise(cacheKeysPromise) {
  if (!cacheKeysPromise) return [];
  try {
    const keys = typeof cacheKeysPromise === "function" ? await cacheKeysPromise() : await cacheKeysPromise;
    return Array.isArray(keys) ? keys : [];
  } catch (error) {
    return [];
  }
}

async function cacheKeysFromLookupPromise(cacheLookupPromise) {
  try {
    const lookup = await cacheLookupPromise;
    return normalizedCacheKeys([
      ...(Array.isArray(lookup?.lookupKeys) ? lookup.lookupKeys : []),
      ...(await cacheKeysFromPromise(lookup?.cacheKeysPromise)),
    ]);
  } catch (error) {
    return [];
  }
}

async function cachedHistoryEntryFromLookupPromise(cacheLookupPromise, options = {}) {
  try {
    const lookup = await cacheLookupPromise;
    const lookupKeys = normalizedCacheKeys(lookup?.lookupKeys || []);
    const cachedEntry = findCachedHistoryEntry(lookupKeys);
    if (cachedEntry) return cachedEntry;
    const compatibleEntry = findCompatibleCachedHistoryEntry(
      lookup?.compatibleLookupKeys || [],
      lookup?.successThresholds,
    );
    if (compatibleEntry || !options.includeDeferred || !hasCurrentRunCacheHistoryEntries()) {
      return compatibleEntry;
    }
    const exactDeferredKeysPromise = lookup?.lookupKeysPromise || Promise.resolve([]);
    const compatibleDeferredKeysPromise = lookup?.compatibleLookupKeysPromise;
    const [exactDeferredKeys, compatibleDeferredKeys] = await Promise.all([
      promiseWithTimeout(
        cacheKeysFromPromise(exactDeferredKeysPromise),
        Math.max(0, Number(options.deferredWaitMs || 0)),
      ),
      promiseWithTimeout(
        cacheKeysFromPromise(compatibleDeferredKeysPromise),
        Math.max(0, Number(options.deferredWaitMs || 0)),
      ),
    ]);
    const deferredCachedEntry = findCachedHistoryEntry([
      ...lookupKeys,
      ...(Array.isArray(exactDeferredKeys) ? exactDeferredKeys : []),
    ]);
    if (deferredCachedEntry) {
      return deferredCachedEntry;
    }
    return findCompatibleCachedHistoryEntry([
      ...(Array.isArray(lookup?.compatibleLookupKeys) ? lookup.compatibleLookupKeys : []),
      ...(Array.isArray(compatibleDeferredKeys) ? compatibleDeferredKeys : []),
    ], lookup?.successThresholds);
  } catch (error) {
    return null;
  }
}

function findCompatibleCachedHistoryEntry(cacheKeys, successThresholds) {
  const keys = normalizedCacheKeys(Array.isArray(cacheKeys) ? cacheKeys : [cacheKeys]);
  if (!keys.length) return null;
  return sortHistoryEntries(historyEntries).find((entry) => (
    cacheKeysOverlap(keys, entryCacheKeys(entry)) &&
    entry.geojson &&
    historyEntrySatisfiesSuccessThresholds(entry, successThresholds)
  )) || null;
}

function historyEntrySatisfiesSuccessThresholds(entry, successThresholds) {
  const minConfidence = Number(successThresholds?.minConfidence);
  const minControlPoints = Number(successThresholds?.minControlPoints);
  if (!Number.isFinite(minConfidence) || !Number.isFinite(minControlPoints)) {
    return false;
  }
  const summary = entry?.summary || {};
  const confidence = Number(summary.combined_confidence);
  const controlPoints = Number.parseInt(summary.georeference?.control_points ?? summary.control_points, 10);
  return Number.isFinite(confidence) &&
    Number.isFinite(controlPoints) &&
    confidence >= minConfidence &&
    controlPoints >= minControlPoints;
}

function entryCacheKeys(entry) {
  if (!entry) return [];
  return normalizedCacheKeys([
    ...(Array.isArray(entry.cacheKeys) ? entry.cacheKeys : []),
    entry.cacheKey,
  ]);
}

function normalizedCacheKeys(keys) {
  return [...new Set(keys.filter((key) => typeof key === "string" && key))];
}

function cacheKeysOverlap(left, right) {
  if (!left.length || !right.length) return false;
  const rightKeys = new Set(right);
  return left.some((key) => rightKeys.has(key));
}

function renderHistory() {
  const entries = sortHistoryEntries(historyEntries);
  historyEmpty.hidden = entries.length > 0;
  historyList.hidden = entries.length === 0;
  historyList.innerHTML = entries.map(renderHistoryEntry).join("");
}

function renderHistoryEntry(entry) {
  const thumb = entry.inputImage || entry.overlayImage;
  const detail = historyDetail(entry);
  const isRenaming = entry.id === renamingHistoryId;
  const starred = entry.starred
    ? `<svg class="history-star" viewBox="0 0 20 20" aria-label="Starred"><path d="M10 1.8l2.4 5 5.4.8-3.9 3.8.9 5.4-4.8-2.6-4.8 2.6.9-5.4-3.9-3.8 5.4-.8L10 1.8z"></path></svg>`
    : "";
  const classes = [
    "history-item",
    entry.starred ? "starred" : "",
    entry.id === activeHistoryId ? "active" : "",
  ].filter(Boolean).join(" ");
  return `
    <li class="${escapeHtml(classes)}" data-history-id="${escapeHtml(entry.id)}">
      ${isRenaming ? renderHistoryRenameEntry(entry, thumb) : renderHistoryLoadEntry(entry, thumb, starred, detail)}
      ${isRenaming ? "" : `
        <details class="history-menu">
          <summary aria-label="Generation actions"><span class="kebab-icon" aria-hidden="true"><span></span><span></span><span></span></span></summary>
          <div class="history-menu-panel">
            <button type="button" data-history-action="rename">Rename</button>
            <button type="button" data-history-action="download">Download GeoJSON</button>
            <button type="button" data-history-action="star">${entry.starred ? "Unstar" : "Star"}</button>
            <button type="button" data-history-action="delete">Delete</button>
          </div>
        </details>
      `}
    </li>
  `;
}

function renderHistoryLoadEntry(entry, thumb, starred, detail) {
  return `
    <button class="history-main" type="button" data-history-load="${escapeHtml(entry.id)}">
      <span class="history-thumb">${thumb ? `<img src="${escapeHtml(thumb)}" alt="" />` : ""}</span>
      <span class="history-copy">
        <strong><span class="history-title-row">${starred}<span class="history-title-text">${escapeHtml(entry.title)}</span></span></strong>
        <span class="history-meta">${escapeHtml(formatHistoryTime(entry.createdAt))}</span>
        <span class="history-detail">${escapeHtml(detail)}</span>
      </span>
    </button>
  `;
}

function renderHistoryRenameEntry(entry, thumb) {
  return `
    <div class="history-main history-main-edit">
      <span class="history-thumb">${thumb ? `<img src="${escapeHtml(thumb)}" alt="" />` : ""}</span>
      <form class="history-rename-form" data-history-rename="${escapeHtml(entry.id)}">
        <input
          class="history-rename-input"
          type="text"
          aria-label="Run name"
          maxlength="${MAX_HISTORY_TITLE_LENGTH}"
          value="${escapeHtml(entry.title)}"
          autocomplete="off"
        />
        <span class="history-rename-actions">
          <button class="history-rename-save" type="submit">Save</button>
          <button class="history-rename-cancel" type="button" data-history-rename-cancel>Cancel</button>
        </span>
      </form>
    </div>
  `;
}

function historyDetail(entry) {
  const summary = entry.summary || {};
  const pieces = [];
  if (summary.combined_confidence != null) pieces.push(`${formatNumber(summary.combined_confidence, 2)} confidence`);
  const points = summary.georeference?.control_points ?? summary.control_points;
  const roads = summary.georeference?.road_tie_points;
  if (roads) pieces.push(`${roads} road matches`);
  else if (points) pieces.push(`${points} points`);
  if (summary.geometry_type) pieces.push(summary.geometry_type);
  return pieces.join(" · ") || entry.filename || "GeoJSON saved";
}

function formatHistoryTime(timestamp) {
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  }).format(new Date(Number(timestamp) || Date.now()));
}

function toggleHistoryStar(id) {
  renamingHistoryId = null;
  historyEntries = historyEntries.map((entry) => (
    entry.id === id ? { ...entry, starred: !entry.starred } : entry
  ));
  persistHistoryEntries();
  renderHistory();
  closeHistoryMenus();
}

function startHistoryRename(id) {
  renamingHistoryId = id;
  closeHistoryMenus();
  renderHistory();
  window.setTimeout(() => {
    const input = [...historyList.querySelectorAll("[data-history-rename]")]
      .find((form) => form.dataset.historyRename === id)
      ?.querySelector(".history-rename-input");
    input?.focus();
    input?.select();
  }, 0);
}

function cancelHistoryRename() {
  renamingHistoryId = null;
  renderHistory();
}

function renameHistoryEntry(id, title) {
  const nextTitle = normalizeHistoryTitle(title);
  if (!nextTitle) return;
  let renamed = false;
  historyEntries = historyEntries.map((entry) => {
    if (entry.id !== id) return entry;
    renamed = true;
    return {
      ...entry,
      title: nextTitle,
      renamedAt: Date.now(),
    };
  });
  if (!renamed) return;
  renamingHistoryId = null;
  persistHistoryEntries();
  if (activeHistoryId === id) {
    workspaceTitle.textContent = nextTitle;
    if (!downloadLink.classList.contains("disabled")) {
      setGeojsonDownloadName(downloadLink, nextTitle);
    }
  }
  renderHistory();
}

function downloadHistoryGeojson(id) {
  const entry = historyEntries.find((item) => item.id === id);
  if (!entry?.geojson) return;
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(entry.geojson, null, 2)], {
      type: "application/geo+json",
    }),
  );
  const link = document.createElement("a");
  link.href = url;
  setGeojsonDownloadName(link, entry.title);
  link.style.display = "none";
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
  closeHistoryMenus();
}

function deleteHistoryEntry(id) {
  if (activeHistoryId === id) activeHistoryId = null;
  if (renamingHistoryId === id) renamingHistoryId = null;
  historyEntries = historyEntries.filter((entry) => entry.id !== id);
  persistHistoryEntries();
  renderHistory();
}

function restoreCachedHistoryEntry(entry) {
  const cachedEntry = {
    ...entry,
    createdAt: Date.now(),
  };
  upsertHistoryEntry(cachedEntry);
  restoreHistoryEntry(cachedEntry);
  setStatus("Loaded from browser cache", 100, "complete", {
    note: "Image pixels and settings match a completed run.",
  });
}

function restoreHistoryEntry(entry) {
  stopUpload();
  releasePreview();
  closeHistoryMenus();
  renamingHistoryId = null;
  activeHistoryId = entry.id;
  selectedFile = null;
  vectorPreparation = null;
  resetSeed();
  selectedImageHashTask = null;
  pendingRunCacheKey = null;
  pendingRunCacheKeys = [];
  pendingRunCacheKeysPromise = null;
  latestRunId = entry.id;
  latestRunError = null;
  latestRunEvents = [];
  latestRunStatus = "completed";
  latestRunSummary = entry.summary || null;
  latestRunProfile = entry.profile || null;
  imageInput.value = "";
  clearGeneratedArtifacts();
  latestGeojson = entry.geojson;
  updateGeojsonPane(latestGeojson);
  downloadLink.href = URL.createObjectURL(
    new Blob([JSON.stringify(latestGeojson, null, 2)], {
      type: "application/geo+json",
    }),
  );
  setGeojsonDownloadName(downloadLink, entry.title);
  downloadLink.classList.remove("disabled");
  downloadLink.removeAttribute("aria-disabled");
  copyButton.disabled = false;
  showOutputActions();

  if (entry.inputImage) {
    inputPreview.src = entry.inputImage;
    inputPreview.classList.add("ready");
  } else {
    inputPreview.removeAttribute("src");
    inputPreview.classList.remove("ready");
  }

  if (entry.overlayImage) {
    overlayPreview.src = entry.overlayImage;
    overlayPreview.classList.add("ready");
  }
  const meta = latestGeojson.metadata;
  if (!entry.overlayImage && entry.inputImage && meta?.pixel_geometry && meta.image_width && meta.image_height) {
    tracePreview.setAttribute("aria-label", "Saved boundary");
    showTrace(meta.pixel_geometry, meta.image_width, meta.image_height);
  }
  setImageMode(entry.overlayImage || tracePreview.hasAttribute("viewBox") ? "overlay" : "original");
  updateImagePane();

  dropTitle.textContent = EMPTY_DROP_TITLE;
  dropMeta.textContent = EMPTY_DROP_META;
  dropZone.classList.remove("has-file");
  workspaceTitle.textContent = entry.title;
  markAllProgressStepsDone();
  hideFailureReport();
  hideNeedsCityPanel();
  setStatus("Loaded from history", 100, "complete", {
    note: "Previous GeoJSON and previews are restored locally.",
  });
  activateTab("boundary");
  renderBoundary(latestGeojson);
  updateRunButton();
  updateReportTrigger();
  renderHistory();
}

function closeHistoryMenus() {
  document.querySelectorAll(".history-menu[open]").forEach((menu) => {
    menu.open = false;
    menu.style.removeProperty("--history-menu-left");
    menu.style.removeProperty("--history-menu-top");
  });
}

function openHistoryMenu(menu) {
  document.querySelectorAll(".history-menu[open]").forEach((openMenu) => {
    if (openMenu !== menu) openMenu.open = false;
  });
  positionHistoryMenu(menu);
}

function positionHistoryMenu(menu) {
  const summary = menu.querySelector("summary");
  if (!summary) return;
  const rect = summary.getBoundingClientRect();
  const panel = menu.querySelector(".history-menu-panel");
  const panelWidth = panel?.offsetWidth || 164;
  const panelHeight = panel?.offsetHeight || 120;
  const margin = 8;
  const left = Math.min(
    window.innerWidth - panelWidth - margin,
    Math.max(margin, rect.right - panelWidth),
  );
  let top = rect.bottom + 4;
  if (top + panelHeight > window.innerHeight - margin) {
    top = Math.max(margin, rect.top - panelHeight - 4);
  }
  menu.style.setProperty("--history-menu-left", `${left}px`);
  menu.style.setProperty("--history-menu-top", `${top}px`);
}

function normalizeHistoryTitle(value) {
  return String(value || "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, MAX_HISTORY_TITLE_LENGTH);
}

function geojsonDownloadName(title) {
  const safeTitle = normalizeHistoryTitle(title)
    .replace(/[\\/:*?"<>|]+/g, "-")
    .replace(/\.+$/g, "")
    .trim();
  return `${safeTitle || "boundary"}.geojson`;
}

function setGeojsonDownloadName(link, title) {
  link.download = geojsonDownloadName(title);
}

function imageUrlToStoredDataUrl(src) {
  return new Promise((resolve) => {
    if (!src) {
      resolve(null);
      return;
    }
    const image = new Image();
    // Match the visible preview's request mode so the browser coalesces
    // the thumbnail and preview into the same in-flight resource.
    if (new URL(src, location.href).origin !== location.origin) image.crossOrigin = "anonymous";
    image.onload = () => {
      try {
        const maxSize = 520;
        const scale = Math.min(1, maxSize / Math.max(image.naturalWidth, image.naturalHeight));
        const width = Math.max(1, Math.round(image.naturalWidth * scale));
        const height = Math.max(1, Math.round(image.naturalHeight * scale));
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const context = canvas.getContext("2d");
        context.fillStyle = cssVariable("--paper", "#ffffff");
        context.fillRect(0, 0, width, height);
        context.drawImage(image, 0, 0, width, height);
        resolve(canvas.toDataURL("image/jpeg", 0.78));
      } catch (error) {
        console.warn("Could not snapshot history image", error);
        resolve(null);
      }
    };
    image.onerror = () => resolve(null);
    image.src = src;
  });
}

// The editor and GeoJSON export work without the third-party map renderer.
let mapRendererReady;
let mapUnavailable = false;
function loadMapRenderer() {
  if (window.maplibregl) return Promise.resolve(true);
  if (!mapRendererReady) {
    mapRendererReady = new Promise((resolve) => {
      const base = "https://unpkg.com/maplibre-gl@5.24.0/dist/maplibre-gl";
      const style = document.createElement("link");
      style.rel = "stylesheet";
      style.href = base + ".css";
      const script = document.createElement("script");
      script.src = base + ".js";
      script.onload = () => resolve(Boolean(window.maplibregl));
      script.onerror = () => resolve(false);
      document.head.append(style, script);
    });
  }
  return mapRendererReady;
}

function renderBoundary(geojson) {
  boundaryPane.classList.add("has-content");
  if (mapUnavailable) {
    renderBoundarySvg(geojson);
    return;
  }
  if (window.maplibregl && boundaryMapEl) {
    boundarySvg.classList.remove("ready");
    boundarySvg.innerHTML = "";
    boundaryMapEl.classList.add("ready");
    if (boundaryPane.classList.contains("active")) {
      renderBoundaryMapWhenVisible(geojson);
    }
    return;
  }
  renderBoundarySvg(geojson);
  loadMapRenderer().then((loaded) => {
    if (loaded && latestGeojson === geojson) renderBoundary(geojson);
  });
}

function renderBoundaryMapWhenVisible(geojson) {
  window.requestAnimationFrame(() => {
    if (geojson !== latestGeojson) return;
    renderBoundaryMap(geojson);
    window.setTimeout(() => {
      if (geojson !== latestGeojson) return;
      if (boundaryMap && latestBoundaryBounds) {
        boundaryMap.resize();
        fitBoundaryMap(latestBoundaryBounds);
      } else {
        renderBoundaryMap(geojson);
      }
    }, 80);
  });
}

function renderBoundaryMap(geojson) {
  if (mapUnavailable || !window.maplibregl || !boundaryMapEl) {
    renderBoundarySvg(geojson);
    return;
  }
  const bounds = geojsonBounds(geojson);
  if (!bounds) {
    boundaryMapEl.classList.remove("ready");
    return;
  }
  latestBoundaryBounds = bounds;
  boundaryMapEl.classList.add("ready");
  boundaryEmpty.hidden = true;

  if (!boundaryMap) {
    currentBoundaryMapStyle = boundaryMapStyleUrl();
    try {
      boundaryMap = new maplibregl.Map({
        container: boundaryMapEl,
        style: currentBoundaryMapStyle,
        center: [(bounds.minLon + bounds.maxLon) / 2, (bounds.minLat + bounds.maxLat) / 2],
        zoom: 11,
        attributionControl: { compact: true },
      });
    } catch {
      // A browser with WebGL disabled can still preview the exported polygon.
      mapUnavailable = true;
      boundaryMapEl.classList.remove("ready");
      renderBoundarySvg(geojson);
      return;
    }
    boundaryMap.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
  } else if (currentBoundaryMapStyle !== boundaryMapStyleUrl()) {
    currentBoundaryMapStyle = boundaryMapStyleUrl();
    boundaryMap.once("styledata", () => {
      if (latestGeojson) window.setTimeout(() => renderBoundaryMap(latestGeojson), 0);
    });
    boundaryMap.setStyle(currentBoundaryMapStyle);
  }

  const draw = () => {
    try {
      // map.loaded() can be false after the one-time load event.
      // Defer only if the style itself is unavailable.
      boundaryMap.resize();
      upsertBoundaryLayers(geojson);
      fitBoundaryMap(bounds);
    } catch (error) {
      if (isBoundaryStyleLoadingError(error)) {
        boundaryMap.once("styledata", () => window.setTimeout(draw, 0));
        return;
      }
      throw error;
    }
  };

  draw();
}

function isBoundaryStyleLoadingError(error) {
  const message = String(error?.message || error || "");
  return message.includes("Style is not done loading") || message.includes("style is not loaded");
}

function updateBoundaryLayerPaint() {
  if (!boundaryMap) return;
  try {
    const color = cssVariable("--ink", "#171717");
    if (boundaryMap.getLayer(BOUNDARY_FILL_ID)) {
      boundaryMap.setPaintProperty(BOUNDARY_FILL_ID, "fill-color", color);
    }
    if (boundaryMap.getLayer(BOUNDARY_LINE_ID)) {
      boundaryMap.setPaintProperty(BOUNDARY_LINE_ID, "line-color", color);
    }
  } catch (error) {
    if (!isBoundaryStyleLoadingError(error)) throw error;
  }
}

function cssVariable(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

function upsertBoundaryLayers(geojson) {
  const source = boundaryMap.getSource(BOUNDARY_SOURCE_ID);
  if (source) {
    source.setData(geojson);
  } else {
    boundaryMap.addSource(BOUNDARY_SOURCE_ID, {
      type: "geojson",
      data: geojson,
    });
  }

  if (!boundaryMap.getLayer(BOUNDARY_FILL_ID)) {
    boundaryMap.addLayer({
      id: BOUNDARY_FILL_ID,
      type: "fill",
      source: BOUNDARY_SOURCE_ID,
      paint: {
        "fill-color": cssVariable("--ink", "#171717"),
        "fill-opacity": 0.24,
      },
    });
  }

  if (!boundaryMap.getLayer(BOUNDARY_LINE_ID)) {
    boundaryMap.addLayer({
      id: BOUNDARY_LINE_ID,
      type: "line",
      source: BOUNDARY_SOURCE_ID,
      paint: {
        "line-color": cssVariable("--ink", "#171717"),
        "line-width": 4,
        "line-opacity": 0.96,
      },
    });
  }
  updateBoundaryLayerPaint();
}

function fitBoundaryMap(bounds) {
  boundaryMap.fitBounds(
    [
      [bounds.minLon, bounds.minLat],
      [bounds.maxLon, bounds.maxLat],
    ],
    {
      padding: { top: 60, right: 60, bottom: 60, left: 60 },
      duration: 500,
      maxZoom: 14,
    },
  );
}

function renderBoundarySvg(geojson) {
  const rings = extractRings(geojson);
  if (!rings.length) {
    boundarySvg.innerHTML = "";
    return;
  }
  const points = rings.flat();
  const lons = points.map((point) => point[0]);
  const lats = points.map((point) => point[1]);
  const minLon = Math.min(...lons);
  const maxLon = Math.max(...lons);
  const minLat = Math.min(...lats);
  const maxLat = Math.max(...lats);
  const width = 1000;
  const height = 620;
  const padding = 44;
  const lonSpan = maxLon - minLon || 1;
  const latSpan = maxLat - minLat || 1;
  const scale = Math.min((width - padding * 2) / lonSpan, (height - padding * 2) / latSpan);
  const usedWidth = lonSpan * scale;
  const usedHeight = latSpan * scale;
  const offsetX = (width - usedWidth) / 2;
  const offsetY = (height - usedHeight) / 2;

  const pathData = rings
    .map((ring) =>
      ring
        .map(([lon, lat], index) => {
          const x = offsetX + (lon - minLon) * scale;
          const y = offsetY + (maxLat - lat) * scale;
          return `${index === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`;
        })
        .join(" ") + " Z",
    )
    .join(" ");

  boundarySvg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  boundarySvg.innerHTML = `
    <rect x="0" y="0" width="${width}" height="${height}" fill="transparent"></rect>
    <path d="${pathData}" fill-rule="evenodd" fill="var(--svg-boundary-fill)" stroke="var(--ink)" stroke-width="5" stroke-linejoin="round"></path>
    <circle cx="${offsetX}" cy="${offsetY + usedHeight}" r="5" fill="var(--ink)"></circle>
    <text x="${offsetX}" y="${offsetY + usedHeight + 28}" fill="var(--muted)" font-size="20">${minLon.toFixed(4)}, ${minLat.toFixed(4)}</text>
  `;
  boundarySvg.classList.add("ready");
  boundaryPane.classList.add("has-content");
}

function geojsonBounds(geojson) {
  const rings = extractRings(geojson);
  const points = rings.flat();
  if (!points.length) return null;
  const lons = points.map((point) => point[0]);
  const lats = points.map((point) => point[1]);
  return {
    minLon: Math.min(...lons),
    maxLon: Math.max(...lons),
    minLat: Math.min(...lats),
    maxLat: Math.max(...lats),
  };
}

function extractRings(geojson) {
  const features = geojson.features || [];
  return features.flatMap((feature) => {
    const geometry = feature.geometry || {};
    if (geometry.type === "Polygon") return geometry.coordinates;
    if (geometry.type === "MultiPolygon") return geometry.coordinates.flat();
    return [];
  });
}

function activateTab(name) {
  if (name === "overlay") name = "input";
  tabs.forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.tab === name);
    tab.setAttribute("aria-pressed", String(tab.dataset.tab === name));
  });
  panes.forEach((pane) => pane.classList.toggle("active", pane.dataset.pane === name));
  if (name === "boundary" && latestGeojson) {
    renderBoundaryMapWhenVisible(latestGeojson);
  } else if (boundaryMap && latestBoundaryBounds) {
    window.setTimeout(() => {
      boundaryMap.resize();
      fitBoundaryMap(latestBoundaryBounds);
    }, 0);
  }
}

function setImageMode(mode) {
  activeImageMode = mode === "overlay" ? "overlay" : "original";
  updateImagePane();
}

function updateImagePane() {
  updateSeed();
  const hasOriginal = inputPreview.classList.contains("ready");
  const draft = tracePreview.hasAttribute("viewBox") && !overlayPreview.classList.contains("ready");
  const hasOverlay = draft || overlayPreview.classList.contains("ready");
  if (activeImageMode === "overlay" && !hasOverlay) activeImageMode = "original";
  if (activeImageMode === "original" && !hasOriginal && hasOverlay) activeImageMode = "overlay";
  inputPane.classList.toggle("has-content", hasOriginal || hasOverlay);
  imageToggle.hidden = !(hasOriginal && hasOverlay);
  imageModeButtons.forEach((button) => {
    const mode = button.dataset.imageMode;
    button.classList.toggle("active", mode === activeImageMode);
    button.disabled = mode === "overlay" && !hasOverlay;
  });
  tracePreview.toggleAttribute("hidden", !draft || activeImageMode !== "overlay");
  inputPreview.classList.toggle("preview-visible", hasOriginal && (activeImageMode === "original" || draft));
  overlayPreview.classList.toggle("preview-visible", !draft && hasOverlay && activeImageMode === "overlay");
}

function startNewRun() {
  if (isRunButtonRunning()) return;
  resetSeed();
  stopUpload();
  releasePreview();
  stopEstimatedProgress();
  selectedFile = null;
  vectorPreparation = null;
  activeHistoryId = null;
  latestRunId = null;
  latestRunError = null;
  latestRunEvents = [];
  latestRunStatus = "idle";
  latestRunSummary = null;
  latestRunProfile = null;
  pendingRunCacheKey = null;
  pendingRunCacheKeys = [];
  pendingRunCacheKeysPromise = null;
  selectedImageHashTask = null;
  imageInput.value = "";
  progressValue = 0;
  resetProgressSteps();
  clearGeneratedArtifacts();
  inputPreview.removeAttribute("src");
  inputPreview.classList.remove("ready");
  updateImagePane();
  dropZone.classList.remove("has-file");
  dropTitle.textContent = EMPTY_DROP_TITLE;
  dropMeta.textContent = EMPTY_DROP_META;
  workspaceTitle.textContent = "Ready for a screenshot";
  setCopyCommandCopied(false);
  hideFailureReport();
  hideNeedsCityPanel();
  setStatus("Idle", 0, "idle", {
    note: "Add a map screenshot to start.",
  });
  renderHistory();
  updateRunButton();
  updateReportTrigger();
  activateTab("input");
}

function resetRun() {
  stopEstimatedProgress();
  progressValue = 0;
  latestRunId = null;
  latestRunError = null;
  latestRunEvents = [];
  latestRunStatus = "running";
  latestRunSummary = null;
  latestRunProfile = null;
  pendingRunCacheKey = null;
  pendingRunCacheKeys = [];
  pendingRunCacheKeysPromise = null;
  hideFailureReport();
  hideNeedsCityPanel();
  resetProgressSteps();
  markProgressStep("prepare", "running", "Preparing image.");
  clearGeneratedArtifacts();
  setStatus("Preparing image", 2, "running", {
    step: "prepare",
    note: "Queued for processing.",
  });
}

function showFinalTrace(meta, keepOriginal) {
  if (!meta?.pixel_geometry || !meta.image_width || !meta.image_height) return;
  tracePreview.setAttribute("aria-label", "Extracted boundary");
  showTrace(meta.pixel_geometry, meta.image_width, meta.image_height);
  setImageMode(keepOriginal ? "original" : "overlay");
}

function tracePath(geometry) {
  const rings = geometry.type === "Polygon" ? geometry.coordinates : geometry.coordinates.flat();
  return rings.map(r => "M" + r.join("L") + "Z").join("");
}

function showTrace(geometry, width, height) {
  tracePreview.setAttribute("viewBox", `0 0 ${width} ${height}`);
  tracePreview.firstElementChild.setAttribute("d", tracePath(geometry));
}

function clearDraft() {
  tracePreview.setAttribute("aria-label", "Preliminary boundary");
  tracePreview.removeAttribute("viewBox");
  tracePreview.firstElementChild.removeAttribute("d");
  tracePreview.setAttribute("hidden", "");
  imageToggle.querySelector('[data-image-mode="overlay"]').textContent = "Overlay";
}

function clearGeneratedArtifacts() {
  clearProposals();
  clearDraft();
  latestGeojson = null;
  overlayPreview.removeAttribute("src");
  overlayPreview.classList.remove("ready");
  setImageMode("original");
  updateImagePane();
  boundaryPane.classList.remove("has-content");
  boundaryMapEl.classList.remove("ready");
  boundarySvg.innerHTML = "";
  boundarySvg.classList.remove("ready");
  boundaryEmpty.hidden = false;
  latestBoundaryBounds = null;
  if (boundaryMap?.getSource(BOUNDARY_SOURCE_ID)) {
    boundaryMap.getSource(BOUNDARY_SOURCE_ID).setData({ type: "FeatureCollection", features: [] });
  }
  updateGeojsonPane(null);
  hideOutputActions();
}

function updateGeojsonPane(geojson) {
  const tools = document.querySelector("#boundaryTools");
  if (tools) {
    tools.hidden = !geojson;
    document.querySelector("#alignButton").disabled = !geojson?.metadata?.pixel_geometry;
    const fit = latestRunSummary?.georeference;
    const streets = latestRunSummary?.street_evidence?.count;
    const evidence = streets >= 3 ? `${streets} named streets`
      : fit?.source === "landmark-symbol-consensus" ? fit.control_points + " landmark markers"
      : ["ocr-georeference:civic-markers", "osm-landmark-markers", "symbol-consensus",
        "landmark-consensus", "public-landmark-consensus", "caption-offset-consensus"].includes(fit?.source)
      ? fit.control_points + " landmarks · Approximate"
      : fit?.road_tie_points ? fit.road_tie_points + " road matches"
      : fit?.control_points ? fit.control_points + " labels" : "";
    const props = geojson?.features?.[0]?.properties;
    const city = props?.city_basis === "near_center" ? "Near " + props.city : props?.city;
    const inferred = props?.estimated_islands;
    const note = inferred ? `${inferred} ${inferred === 1 ? "island" : "islands"} estimated under text` : "";
    document.querySelector("#resultEvidence").textContent = [city, note, evidence].filter(Boolean).join(" · ");
  }
  geojsonPane.textContent = geojson ? JSON.stringify(geojson, null, 2) : "";
  geojsonPaneWrapper.classList.toggle("has-content", Boolean(geojson));
}

function finishWithError(message, options = {}) {
  clearDraft();
  updateImagePane();
  stopEstimatedProgress();
  pendingRunCacheKey = null;
  pendingRunCacheKeys = [];
  pendingRunCacheKeysPromise = null;
  const displayMessage = message || "Generation failed.";
  latestRunError = displayMessage;
  latestRunStatus = "failed";
  markProgressStep(options.step || activeProgressStep || "georeference", "error", displayMessage);
  setStatus(displayMessage, progressValue, "error", {
    note: "The run stopped before a reliable boundary could be exported.",
  });
  showFailureReport();
  updateRunButton();
}

function finishWithFailedRunPayload(payload) {
  latestRunId = payload.id || latestRunId;
  latestRunEvents = Array.isArray(payload.events) ? payload.events : [];
  latestRunSummary = payload.summary || null;
  latestRunProfile = payload.profile || null;
  const terminalEvent = latestRunEvents[latestRunEvents.length - 1] || null;
  const message = payload.error || terminalEvent?.details?.error || terminalEvent?.message || "Generation failed.";
  finishWithError(message, {
    step: failedRunProgressStep(latestRunEvents),
  });
}

function failedRunProgressStep(events) {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    if (isFailureEvent(event)) continue;
    const step = progressStepForEvent(event);
    if (step) return step;
  }
  return activeProgressStep || "georeference";
}

function isFailedRunPayload(payload) {
  return payload?.status === "failed" && typeof payload.error === "string";
}

function showFailureReport() {
  if (!selectedFile) return;
  reportPanel.hidden = false;
  reportButton.hidden = false;
  reportButton.disabled = false;
  reportButton.textContent = "Report issue";
  reportLink.hidden = true;
  reportLink.href = "#";
  reportText.textContent = "Tell us what went wrong. Your uploaded screenshot will be public in the GitHub issue.";
}

function hideFailureReport() {
  reportPanel.hidden = true;
  reportButton.disabled = false;
  reportButton.hidden = false;
  reportButton.textContent = "Report issue";
  reportLink.hidden = true;
  reportLink.href = "#";
  reportText.textContent = "Tell us what went wrong. Your uploaded screenshot will be public in the GitHub issue.";
}

function openReportDialog(status) {
  if (!canReportGeneration(status)) return;
  activeReportStatus = status;
  reportForm.reset();
  reportIssueType.value = status === "failed" ? "Generation failed" : "Boundary shape is wrong";
  reportFormStatus.textContent = "";
  reportFormStatus.className = "report-form-status";
  reportIssueLink.hidden = true;
  reportIssueLink.href = "#";
  reportSubmitButton.disabled = false;
  reportSubmitButton.textContent = "Create Issue";
  if (reportDialog.showModal) {
    reportDialog.showModal();
  } else {
    reportDialog.setAttribute("open", "");
  }
}

function closeReportDialog() {
  if (reportDialog.open && reportDialog.close) {
    reportDialog.close();
  } else {
    reportDialog.removeAttribute("open");
  }
}

async function submitGenerationReport(event) {
  event.preventDefault();
  if (!canReportGeneration(activeReportStatus)) return;
  reportSubmitButton.disabled = true;
  reportSubmitButton.textContent = "Creating";
  reportFormStatus.className = "report-form-status";
  reportFormStatus.textContent = "Uploading the screenshot and run details to a public GitHub issue.";
  try {
    const reportImage = await reportImageFile();
    const formData = new FormData();
    formData.set("image", reportImage, reportImage.name || reportFilename());
    formData.set("issue_type", reportIssueType.value);
    formData.set("generation_status", activeReportStatus);
    formData.set("user_note", reportUserNote.value.trim());
    formData.set("error", latestRunError || reportStatusMessage(activeReportStatus));
    formData.set("run_id", latestRunId || "");
    formData.set("events", JSON.stringify(latestRunEvents));
    formData.set("settings", JSON.stringify(collectRunSettings()));
    formData.set("summary", JSON.stringify(latestRunSummary || {}));
    formData.set("profile", JSON.stringify(latestRunProfile || {}));
    formData.set("user_agent", navigator.userAgent);
    formData.set("page_url", window.location.href);
    const { response, payload } = await postReportUpload(formData, reportImage);
    if (!response.ok) throw new Error(payload?.error || uploadErrorMessage(response, "Report failed."));
    reportFormStatus.textContent = "Issue created. The screenshot is now public in GitHub for debugging.";
    reportFormStatus.classList.add("success");
    reportIssueLink.href = payload.issue_url;
    reportIssueLink.hidden = false;
    if (activeReportStatus === "failed") {
      reportText.textContent = "Issue created. The screenshot is now public in GitHub for debugging.";
      reportLink.href = payload.issue_url;
      reportLink.hidden = false;
      reportButton.hidden = true;
    }
    reportSubmitButton.textContent = "Created";
  } catch (error) {
    reportFormStatus.textContent = error.message || "Could not create the GitHub issue.";
    reportFormStatus.classList.add("error");
    reportSubmitButton.disabled = false;
    reportSubmitButton.textContent = "Try Again";
    if (activeReportStatus === "failed") {
      reportText.textContent = reportFormStatus.textContent;
      reportButton.disabled = false;
      reportButton.textContent = "Try Again";
    }
  }
}

function canReportGeneration(status) {
  if (status === "failed") return Boolean(selectedFile);
  return Boolean(latestGeojson && reportImageSource());
}

function updateReportTrigger() {
  const canReport = canReportGeneration("completed");
  reportTrigger.disabled = !canReport;
  reportTrigger.hidden = !canReport;
}

function showOutputActions() {
  if (!latestGeojson) {
    hideOutputActions();
    return;
  }
  outputActions.hidden = false;
  downloadLink.classList.remove("disabled");
  downloadLink.removeAttribute("aria-disabled");
  copyButton.disabled = false;
  setCopyCommandCopied(false);
  updateReportTrigger();
}

function hideOutputActions() {
  outputActions.hidden = true;
  if (downloadLink.href.startsWith("blob:")) URL.revokeObjectURL(downloadLink.href);
  downloadLink.href = "#";
  downloadLink.classList.add("disabled");
  downloadLink.setAttribute("aria-disabled", "true");
  copyButton.disabled = true;
  setCopyCommandCopied(false);
  updateReportTrigger();
}

function setCopyCommandCopied(copied) {
  if (copyFeedbackTimeout) {
    clearTimeout(copyFeedbackTimeout);
    copyFeedbackTimeout = null;
  }
  copyButton.innerHTML = copied
    ? `
      <svg class="output-action-icon output-action-icon-check" viewBox="0 0 24 24" aria-hidden="true">
        <path d="m5 12.5 4.2 4.2L19 6.8"></path>
      </svg>
      <span class="output-action-label">Copied</span>
    `
    : COPY_BUTTON_IDLE_HTML;
}

async function reportImageFile() {
  const source = reportImageSource();
  if (!source) throw new Error("No screenshot is available to report.");
  if (source instanceof File) return prepareReportImage(source);
  if (source.startsWith("data:")) {
    return prepareReportImage(dataUrlToFile(source, reportFilename()));
  }
  const response = await fetch(source);
  if (!response.ok) throw new Error("Could not read the screenshot for the report.");
  const blob = await response.blob();
  return prepareReportImage(new File([blob], reportFilename(), { type: blob.type || "image/png" }));
}

function reportImageSource() {
  if (selectedFile) return selectedFile;
  const src = inputPreview.getAttribute("src");
  return src || null;
}

function reportFilename() {
  const base = selectedFile?.name || workspaceTitle.textContent || "generation";
  const safe = String(base)
    .replace(/[\\/:*?"<>|]+/g, "-")
    .replace(/\.+$/g, "")
    .trim();
  return `${safe || "generation"}.png`;
}

function reportStatusMessage(status) {
  if (status === "failed") return latestRunError || "Generation failed.";
  return "Completed generation was reported by the user.";
}

function dataUrlToFile(dataUrl, filename) {
  const [header, data] = dataUrl.split(",");
  const mime = /data:([^;]+)/.exec(header)?.[1] || "image/png";
  const binary = atob(data || "");
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return new File([bytes], filename, { type: mime });
}

async function prepareReportImage(file) {
  if (isBmpFile(file)) {
    const canvas = await imageFileToCanvas(file);
    return canvasToPngFile(canvas, file, "Could not convert BMP report image.");
  }
  if (requiresJsonUpload(file)) return file;
  if (file.size <= 7_500_000) return file;
  const canvas = await imageFileToCanvas(file);
  const maxSize = 2200;
  const scale = Math.min(1, maxSize / Math.max(canvas.width, canvas.height));
  const output = document.createElement("canvas");
  output.width = Math.max(1, Math.round(canvas.width * scale));
  output.height = Math.max(1, Math.round(canvas.height * scale));
  const context = output.getContext("2d");
  context.drawImage(canvas, 0, 0, output.width, output.height);
  const blob = await new Promise((resolve) => output.toBlob(resolve, "image/jpeg", 0.82));
  if (!blob) return file;
  return new File([blob], `${file.name.replace(/\.[^.]+$/, "") || "generation"}-report.jpg`, {
    type: "image/jpeg",
  });
}

function collectRunSettings() {
  return Object.fromEntries(
    [...new FormData(form).entries()]
      .filter(([key]) => key !== "image")
      .map(([key, value]) => [key, String(value)]),
  );
}

function updateRunButton() {
  const isRunning = isRunButtonRunning();
  brandButton.disabled = isRunning;
  brandHomeLink.setAttribute("aria-disabled", String(isRunning));
  if (isRunning) {
    brandHomeLink.setAttribute("tabindex", "-1");
  } else {
    brandHomeLink.removeAttribute("tabindex");
  }
  if (isRunning) return;
  setRunButtonState(selectedFile ? "ready" : "empty");
}

function setRunButtonState(state) {
  const nextState = Object.prototype.hasOwnProperty.call(RUN_BUTTON_LABELS, state) ? state : "empty";
  runButton.dataset.state = nextState;
  updateSeed();
  runButton.disabled = nextState === "running";
  runButton.hidden = latestRunStatus === "needs_selection";
  replaceButton.disabled = runButton.disabled;
  runButtonLabel.textContent = RUN_BUTTON_LABELS[nextState];
  if (nextState === "empty") {
    runButton.title = "Choose a map screenshot";
  } else {
    runButton.removeAttribute("title");
  }
}

function isRunButtonRunning() {
  return runButton.dataset.state === "running" && (latestRunStatus === "running" || latestRunStatus === "queued");
}

function hasResettableWorkspaceState() {
  return Boolean(
    selectedFile ||
    latestGeojson ||
    activeHistoryId ||
    latestRunId ||
    latestRunStatus !== "idle" ||
    inputPreview.classList.contains("ready") ||
    overlayPreview.classList.contains("ready"),
  );
}

async function fetchJson(url) {
  const response = await fetch(url);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Request failed.");
  return payload;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatNumber(value, digits = 2) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "n/a";
  return number.toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits > 0 ? Math.min(1, digits) : 0,
  });
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}
