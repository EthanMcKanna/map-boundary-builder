// Interactive tools share the current run and history, but keep draft geometry isolated.
(() => {
  const $ = id => document.getElementById(id);
  const dialog = $("studio");
  const canvas = $("studioDrawing");
  const ctx = canvas.getContext("2d");
  const workerURL = new URL(document.currentScript.src);
  workerURL.pathname = "/static/registration.js";
  const radius = 6378137, rad = Math.PI / 180;
  const colors = { added: "#23ba92", removed: "#f17452", retained: "#989eaa" };
  const project = ([lon, lat]) => [radius * lon * rad, -radius * Math.asinh(Math.tan(lat * rad))];
  const unproject = ([x, y]) => [x / radius / rad, -Math.atan(Math.sinh(y / radius)) / rad];
  const plus = ([x, y], [u, v]) => [x + u, y + v];
  const minus = ([x, y], [u, v]) => [x - u, y - v];
  const length = p => Math.hypot(...p);
  const bearing = ([x, y]) => Math.atan2(y, x);
  function rotate([x, y], degrees, scale) {
    const a = Math.cos(degrees * rad) * scale, b = Math.sin(degrees * rad) * scale;
    return [a * x - b * y, b * x + a * y];
  }
  function rings(g) {
    return g.type === "Polygon" ? g.coordinates : g.coordinates.flat();
  }
  function transform(g, fn) {
    const out = structuredClone(g);
    for (const ring of rings(out)) ring.forEach((p, i) => { ring[i] = fn(p); });
    return out;
  }
  let map, session, mode, draft, initial, drag, image, manual, undo, pins, suggestion, worker;
  let pair, changes, metric = false, busy, pendingFile;
  let locationSearch, chosenPlace;
  const locationQuery = $("jumpCoordinates"), locationResults = $("locationResults");
  let brushMode = "add";
  const message = text => { $("studioMessage").textContent = text; };
  const notice = text => { $("mapNotice").textContent = text; $("mapNotice").hidden = !text; };
  const center = () => [initial.width / 2, initial.height / 2];
  const toWorld = p => plus(draft.origin, rotate(minus(p, center()), draft.angle, draft.mpp));
  const toPixel = p => plus(center(), rotate(minus(p, draft.origin), -draft.angle, 1 / draft.mpp));
  const dims = () => [canvas.clientWidth, canvas.clientHeight];
  const drawing = () => transform(draft.pixels, p => unproject(toWorld(p)));
  const current = () => ({
    name: historyEntries.find(e => e.id === activeHistoryId)?.title || latestGeojson.features[0].properties.city || "Current map",
    geojson: latestGeojson,
  });
  const geometry = entry => entry.geojson.features[0].geometry;
  let view;
  function screen(p) {
    if (!map) return plus(view.offset, rotate(minus(p, view.origin), 0, view.zoom));
    const point = map.project(unproject(p));
    return [point.x, point.y];
  }
  function world(p) {
    if (!map) return plus(view.origin, rotate(minus(p, view.offset), 0, 1 / view.zoom));
    return project(map.unproject(p).toArray());
  }
  function fitView() {
    const data = pair ? pair.filter(Boolean).map(geometry) : [drawing()];
    const points = data.flatMap(g => rings(g).flat()).map(project);
    const low = [Infinity, Infinity], high = [-Infinity, -Infinity];
    for (const p of points) for (let i = 0; i < 2; i++) {
      low[i] = Math.min(low[i], p[i]);
      high[i] = Math.max(high[i], p[i]);
    }
    const [w, h] = dims();
    view = { offset: [w / 2, h / 2], origin: plus(low, rotate(minus(high, low), 0, 0.5)),
      zoom: Math.min((w - 80) / (high[0] - low[0]), (h - 100) / (high[1] - low[1])) };
    if (map) map.fitBounds([unproject([low[0], high[1]]), unproject([high[0], low[1]])],
      {padding: {top: 62, bottom: 36, left: 38, right: 38}, duration: 0, maxZoom: 18});
    draw();
  }
  function path(g, convert, color, opacity, weight = 2) {
    ctx.beginPath();
    for (const ring of rings(g)) {
      ring.forEach((p, i) => {
        const [x, y] = screen(convert(p));
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      });
      ctx.closePath();
    }
    ctx.fillStyle = color;
    ctx.globalAlpha = opacity;
    ctx.fill("evenodd");
    ctx.globalAlpha = 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.stroke();
  }
  function dot(p, size = 4) {
    ctx.beginPath();
    ctx.arc(...p, size, 0, 2 * Math.PI);
    ctx.fillStyle = "#fff";
    ctx.fill();
    ctx.strokeStyle = "#111";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  function draw() {
    if (!session || (!view && !map)) return;
    const [w, h] = dims(), ratio = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const ink = cssVariable("--ink", "#fff");
    if (pair) {
      if (!changes) path(geometry(pair[0]), project, ink, 0.18);
      else for (const f of [...changes.features].reverse()) {
        const key = f.properties.change;
        path(f.geometry, project, colors[key], key === "retained" ? 0.23 : 0.65, 1.5);
      }
      return;
    }
    if (!draft.placed) return;
    const target = mode === "points" && pins.length % 2;
    if (image && !target) {
      const a = screen(toWorld([0, 0]));
      const b = minus(screen(toWorld([initial.width, 0])), a);
      ctx.save();
      ctx.translate(...a);
      ctx.rotate(bearing(b));
      const scale = length(b) / initial.width;
      ctx.scale(scale, scale);
      ctx.globalAlpha = Number($("opacity").value) / 100;
      ctx.drawImage(image, -0.5, -0.5, initial.width, initial.height);
      ctx.restore();
    }
    if (!target) {
      path(draft.pixels, toWorld, ink === "#fafafa" ? "#151515" : "#fff", 0, 4);
      path(draft.pixels, toWorld, ink, 0.06, 2);
    }
    if (drag?.stroke) {
      ctx.save();
      ctx.strokeStyle = brushMode === "add" ? colors.added : colors.removed;
      ctx.lineWidth = drag.size;
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.globalAlpha = 0.75;
      ctx.beginPath();
      ctx.moveTo(...drag.stroke[0]);
      for (const p of drag.stroke) ctx.lineTo(...p);
      ctx.stroke();
      ctx.restore();
    }
    if (mode === "vertices") for (const ring of rings(draft.pixels)) {
      for (const p of ring.slice(1)) dot(screen(toWorld(p)));
    }
    if (mode === "points") pins.forEach((p, i) => {
      if (Boolean(i % 2) === Boolean(target)) dot(screen(i % 2 ? p : toWorld(p)), 6);
    });
  }
  function invalidate() {
    worker?.terminate();
    worker = null;
    suggestion = null;
    $("takeFit").hidden = true;
    $("checkFit").disabled = !map || !image || !draft?.placed;
    $("checkNote").textContent = "Check a close fit against visible map features.";
  }
  function remember() {
    undo.push(structuredClone(draft));
    if (undo.length > 40) undo.shift();
    pins = [];
    invalidate();
    message("");
  }
  function refresh() {
    const placing = !draft.placed;
    $("locationJump").hidden = $("placeHere").hidden = !placing;
    $("saveEdit").hidden = placing;
    if (manual && !initial.placed) $("fitName").textContent = draft.name || "Manual placement";
    if (placing) updatePlacement();
    $("fitView").hidden = placing;
    $("peek").hidden = !image || placing;
    $("opacity").disabled = !image || placing;
    $("scale").disabled = $("angle").disabled = $("saveEdit").disabled = placing;
    $("undoEdit").disabled = !undo.length;
    $("scale").value = 100 * draft.mpp / draft.baseScale;
    $("angle").value = draft.angle;
    $("angleText").textContent = draft.angle.toFixed(1) + "°";
    $("scaleText").textContent = (100 * draft.mpp / draft.baseScale).toFixed(1) + "%";
    $("opacityText").textContent = $("opacity").value + "%";
    $("peek").textContent = Number($("opacity").value) ? "Hide image" : "Show image";
    for (const button of $("editMode").children) {
      button.setAttribute("aria-pressed", button.dataset.mode === mode);
      button.disabled = placing || (button.dataset.mode === "points" && !image);
    }
    $("brushTools").hidden = placing || mode !== "brush";
    canvas.classList.toggle("editing", mode !== "pan");
    canvas.classList.toggle("moving", mode === "move");
    $("editHelp").textContent = placing ? "Pan and zoom to the approximate area, then place the screenshot." : {
      pan: "Pan and zoom the basemap to inspect the fit.",
      move: "Drag the screenshot and boundary together. Use Pan to move the map.",
      brush: "Tap or drag to add areas or erase holes. Undo reverses a stroke.",
      vertices: "Drag a corner to adjust the boundary without moving the image.",
      points: ["Pick a landmark on the screenshot.", "Pick the same landmark on the basemap.",
        "Pick a second, distant landmark on the screenshot.", "Pick its match on the basemap."][pins.length],
    }[mode];
    draw();
  }
  function chooseMode(value) {
    pins = [];
    mode = value;
    if (mode === "points") $("opacity").value = 90;
    refresh();
  }
  function position(e) {
    const rect = canvas.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
  }
  function addPin(p) {
    if (pins.length % 2) pins.push(p);
    else {
      const [x, y] = toPixel(p);
      if (x < 0 || y < 0 || x >= initial.width || y >= initial.height) return message("Choose a point inside the screenshot.");
      pins.push([x, y]);
    }
    message("");
    if (pins.length === 4) {
      const [a, b, c, d] = pins;
      const from = minus(c, a), to = minus(d, b);
      if (length(from) < 12 || length(to) < draft.mpp * 12) {
        pins.splice(2);
        message("Choose landmarks farther apart.");
      } else {
        remember();
        draft.mpp = length(to) / length(from);
        draft.angle = ((bearing(to) - bearing(from)) / rad + 540) % 360 - 180;
        draft.origin = minus(b, rotate(minus(a, center()), draft.angle, draft.mpp));
        draft.baseScale = draft.mpp;
        $("opacity").value = 55;
        mode = "pan";
        message("Aligned with two landmarks. Check a third before saving.");
      }
    }
    refresh();
  }
  function setBrush(value) {
    brushMode = value;
    $("addArea").setAttribute("aria-pressed", value === "add");
    $("eraseArea").setAttribute("aria-pressed", value === "erase");
  }
  $("addArea").onclick = () => setBrush("add");
  $("eraseArea").onclick = () => setBrush("erase");
  async function paint({stroke, size}) {
    const run = session;
    const pixel = p => toPixel(world(p));
    const radius = length(minus(pixel([size / 2, 0]), pixel([0, 0])));
    const stride = Math.ceil((stroke.length - 1) / 127) || 1;
    const samples = stroke.filter((_, i) => i % stride === 0 || i === stroke.length - 1);
    $("alignment").inert = canvas.inert = $("saveEdit").disabled = true;
    message("Applying stroke…");
    try {
      const response = await fetch("/api/geometry", {
        method: "POST", signal: run.signal, headers: {"Content-Type": "application/json"},
        body: JSON.stringify({pixels: draft.pixels, mode: brushMode, stroke: samples.map(pixel), radius}),
      });
      const result = await response.json();
      if (session !== run) return;
      if (!response.ok || !result.pixels) throw new Error(result.error || "Stroke failed.");
      remember();
      draft.pixels = result.pixels;
    } catch (error) {
      if (!run.signal.aborted) message(error.message);
    } finally {
      if (session === run) {
        $("alignment").inert = canvas.inert = false;
        refresh();
      }
    }
  }
  canvas.onpointerdown = e => {
    if (!draft || !draft.placed || !e.isPrimary || e.button !== 0) return;
    const pos = position(e);
    if (mode === "brush") {
      canvas.setPointerCapture(e.pointerId);
      drag = {stroke: [pos], size: Number($("brushSize").value)};
      return draw();
    }
    if (mode === "points") return addPin(world(pos));
    if (mode === "pan") return;
    let vertex;
    if (mode === "vertices") {
      let best = 20;
      for (const ring of rings(draft.pixels)) for (let i = 0; i < ring.length - 1; i++) {
        const distance = length(minus(screen(toWorld(ring[i])), pos));
        if (distance < best) { vertex = {ring, i}; best = distance; }
      }
      if (!vertex) return;
    }
    canvas.setPointerCapture(e.pointerId);
    remember();
    drag = {start: world(pos), origin: draft.origin, vertex};
    refresh();
  };
  canvas.onpointermove = e => {
    if (!drag || !canvas.hasPointerCapture(e.pointerId)) return;
    if (drag.stroke) {
      const pt = position(e);
      if (length(minus(pt, drag.stroke.at(-1))) > 1.5) drag.stroke.push(pt);
      return draw();
    }
    const p = world(position(e));
    if (drag.vertex) {
      const {ring, i} = drag.vertex;
      ring[i] = toPixel(p);
      if (!i) ring[ring.length - 1] = [...ring[0]];
    } else draft.origin = plus(drag.origin, minus(p, drag.start));
    draw();
  };
  canvas.onpointerup = e => {
    if (drag?.stroke && canvas.hasPointerCapture(e.pointerId)) void paint(drag);
  };
  canvas.onlostpointercapture = () => { drag = null; draw(); };
  $("editMode").onclick = e => { if (e.target.dataset.mode) chooseMode(e.target.dataset.mode); };
  for (const id of ["angle", "scale", "opacity"]) {
    const slider = $(id);
    let started = false;
    slider.oninput = () => {
      if (id !== "opacity" && !started) { remember(); started = true; }
      if (id === "angle") draft.angle = +slider.value;
      if (id === "scale") draft.mpp = draft.baseScale * slider.value / 100;
      refresh();
    };
    slider.onchange = () => { started = false; };
  }
  $("peek").onclick = () => { $("opacity").value = Number($("opacity").value) ? 0 : 65; refresh(); };
  $("undoEdit").onclick = () => {
    draft = undo.pop();
    invalidate();
    chooseMode(draft.placed ? (mode === "brush" ? "brush" : "move") : "pan");
  };
  $("resetEdit").onclick = () => {
    remember();
    draft = structuredClone(initial);
    $("opacity").value = 55;
    chooseMode(draft.placed ? "move" : "pan");
    if (draft.placed) fitView();
    else message("Pan and zoom to position the image again.");
  };
  function updatePlacement() {
    $("placeHere").disabled = !map || map.getZoom() < 4;
    $("jumpTo").disabled = !map;
  }
  function clearSearch() {
    locationSearch?.abort();
    locationSearch = null;
    locationResults.replaceChildren();
    message("");
  }
  function showPlace(place, explicit) {
    if (!map || draft?.placed) return;
    clearSearch();
    const {lon, lat, zoom, label} = place;
    chosenPlace = explicit && label ? place : null;
    if (label) locationQuery.value = label;
    map.jumpTo({center: [lon, lat], zoom});
    updatePlacement();
    if (explicit) $("placeHere").focus();
  }
  function offerPlaces(places, explicit) {
    if (!places.length) return message("No matches. Add a state or country, or enter latitude and longitude.");
    if (places.length === 1 && !places[0].suggestion) return showPlace(places[0], explicit);
    const hint = document.createElement("p");
    hint.textContent = places[0].suggestion ? "Did you mean…" : "Choose a location";
    locationResults.append(hint);
    for (const place of places) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = place.label;
      button.onclick = () => showPlace(place, true);
      locationResults.append(button);
    }
    if (explicit) locationResults.querySelector("button").focus();
  }
  locationQuery.oninput = () => { clearSearch(); chosenPlace = null; };
  locationQuery.onkeydown = e => {
    if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); $("jumpTo").click(); }
  };
  $("jumpTo").onclick = async () => {
    clearSearch();
    const query = locationQuery.value.trim();
    if (!query) return message("Enter a city or a latitude and longitude.");
    if (/^[+\-\d.,\s]+$/.test(query)) {
      const coords = query.split(/\s*,\s*|\s+/);
      if (coords.length !== 2 || !coords.every(t => t && Number.isFinite(+t)) ||
          Math.abs(+coords[0]) > 85 || Math.abs(+coords[1]) > 180) {
        return message("Enter latitude first, for example 37.77, -122.42.");
      }
      return showPlace({lon: +coords[1], lat: +coords[0], zoom: 10}, true);
    }
    const request = locationSearch = new AbortController();
    message("Finding city…");
    try {
      const response = await fetch("/api/places?q=" + encodeURIComponent(query), {signal: request.signal});
      if (!response.ok) throw new Error();
      const {places} = await response.json();
      if (request.signal.aborted) return;
      message("");
      offerPlaces(places, true);
    } catch {
      if (!request.signal.aborted) message("City search unavailable. Enter coordinates or pan to the area.");
    }
  };
  $("placeHere").onclick = () => {
    if (!map) return message("A basemap is required to place an unlocated image.");
    const [w, h] = dims();
    if (map.getZoom() < 4) return message("Zoom in to a region or enter coordinates first.");
    clearSearch();
    const origin = world([w / 2, h / 2]);
    const mpp = length(minus(world([w, h / 2]), origin)) * 1.6 / initial.width;
    draft = {...structuredClone(initial), origin, mpp, baseScale: mpp, placed: true, name: chosenPlace?.label};
    undo = [];
    invalidate();
    chooseMode("move");
  };
  $("fitView").onclick = () => { if (pair || draft.placed) fitView(); };
  $("studioClose").onclick = () => dialog.close();
  dialog.onclose = () => {
    clearSecond();
    clearSearch();
    session?.abort();
    session = null;
    map?.remove();
    map = view = drag = image = draft = pair = pendingFile = null;
    worker?.terminate();
    worker = null;
  };
  const observer = new ResizeObserver(() => {
    if (!session) return;
    map?.resize();
    if (map) draw(); else if (pair || draft?.placed) fitView();
  });
  observer.observe(canvas.parentElement);

  async function openStudio(kind) {
    const compare = kind === "compare";
    manual = kind === "manual";
    const run = session = new AbortController();
    message("");
    notice("");
    changes = null;
    busy = false;
    $("comparison").hidden = !compare;
    $("alignment").hidden = compare;
    $("alignment").inert = canvas.inert = false;
    setBrush("add");
    $("studioTitle").textContent = compare ? "Compare maps" : "Align boundary";
    $("peek").hidden = true;
    $("saveEdit").disabled = true;
    $("saveEdit").hidden = compare;
    $("exportChanges").hidden = true;
    $("fitView").hidden = false;
    chosenPlace = null;
    locationQuery.value = manual ? needsCityInput.value.trim() : "";
    canvas.className = "";
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    dialog.querySelector("aside").scrollTop = 0;
    if (compare) {
      pair = [current(), null];
      $("compareHistory").replaceChildren(new Option("Choose from history…", ""));
      for (const entry of historyEntries) {
        if (entry.id !== activeHistoryId) $("compareHistory").add(new Option(entry.title + " · " + formatHistoryTime(entry.createdAt), entry.id));
      }
      $("compareHint").hidden = $("compareRetry").hidden = true;
      $("compareCity").value = "";
      updateComparison();
    } else {
      const meta = manual ? latestRunSummary : latestGeojson.metadata;
      if (!meta?.pixel_geometry) {
        session = null;
        return;
      }
      const hint = manual && meta.suggested_placement;
      const props = manual ? hint || {} : latestGeojson.features[0].properties;
      const located = !manual || Boolean(hint);
      const { image_width: width, image_height: height } = meta;
      const mpp = props.meters_per_pixel || 1;
      const angle = -(props.rotation_degrees || 0);
      const origin = !located ? [0, 0] : plus(project([props.origin_lon, props.origin_lat]),
        rotate([width * (0.5 - props.origin_x_ratio), height * (0.5 - props.origin_y_ratio)], angle, mpp));
      initial = {width, height, origin, angle, mpp, baseScale: mpp, placed: located, pixels: meta.pixel_geometry};
      draft = structuredClone(initial);
      undo = [];
      $("fitName").textContent = props.city_basis === "near_center" ? "Near " + props.city : props.city || "Manual placement";
      const fit = latestRunSummary?.georeference;
      const basis = fit?.residual_basis?.startsWith("street_") ? "Streets" : "Points";
      $("fitEvidence").textContent = Number.isFinite(fit?.residual_median_px)
        ? `${basis} · ${fit.residual_median_px.toFixed(1)} px median` : "";
      if (hint) {
        $("studioTitle").textContent = "Review placement";
        $("fitEvidence").textContent = meta.not_to_scale ? "Not to scale" : "Approximate";
        message("Check landmarks against the basemap. Use Pins to correct the fit.");
      }
      $("fitEvidence").title = hint ? "Check the suggested position before saving."
        : "Median alignment residual in projected meters, not absolute position error.";
      $("opacity").value = 55;
      invalidate();
      chooseMode("pan");
      if (inputPreview.getAttribute("src")) {
        inputPreview.decode().then(() => {
          if (session !== run) return;
          image = inputPreview;
          invalidate();
          refresh();
        }).catch(() => { if (session === run) message("Screenshot unavailable. You can still adjust the outline."); });
      }
    }
    dialog.showModal();
    if (!manual || draft?.placed) fitView();
    const ready = await loadMapRenderer();
    if (session !== run) return;
    if (ready) {
      try {
        map = new maplibregl.Map({container: "studioMap", style: boundaryMapStyleUrl(),
          center: [0, 20], zoom: 1, dragRotate: false, maxPitch: 0, renderWorldCopies: false,
          attributionControl: {compact: true}});
        map.touchZoomRotate.disableRotation();
        map.keyboard.disableRotation();
        map.addControl(new maplibregl.NavigationControl({showCompass: false}), "top-right");
        map.on("move", draw);
        map.on("zoom", updatePlacement);
        map.on("error", e => {
          if (session === run && !e.tile) notice("Some map data could not load. Check the background before saving.");
        });
      } catch {
        map?.remove();
        map = null;
      }
    }
    if (!map) notice(manual && !draft?.placed ? "A basemap is required for manual placement. Check your connection and reopen." :
      "Basemap unavailable. Showing boundary coordinates only.");
    if (!manual || draft?.placed) fitView();
    else if (map) {
      const options = latestRunSummary.location_options;
      if (locationQuery.value && locationQuery.value !== latestRunSummary.city_input) $("jumpTo").click();
      else if (options?.length) offerPlaces(options, false);
    }
    if (!compare) { invalidate(); refresh(); }
  }
  $("alignButton").onclick = () => openStudio("edit");
  $("compareButton").onclick = () => openStudio("compare");
  $("manualButton").onclick = () => openStudio("manual");

  async function measure(before, after) {
    const response = await fetch("/api/geometry", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({before, after}), signal: session.signal});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not validate boundary.");
    return result;
  }
  $("saveEdit").onclick = async () => {
    const run = session;
    const source = inputPreview.getAttribute("src");
    if (pins.length) return message("Finish matching the landmarks or switch to Pan before saving.");
    const shape = transform(draft.pixels, p => unproject(toWorld(p)).map(n => +n.toFixed(7)));
    const original = manual ? {} : latestGeojson.features[0].properties;
    const nearby = chosenPlace && length(minus(project([chosenPlace.lon, chosenPlace.lat]), draft.origin)) < 50000;
    const city = original.city || (nearby && chosenPlace.label) || latestRunSummary?.suggested_placement?.city || "Manual placement";
    const [lon, lat] = unproject(draft.origin);
    const properties = {...original, city, origin_lon: lon, origin_lat: lat, origin_x_ratio: 0.5,
      origin_y_ratio: 0.5, rotation_degrees: -draft.angle, meters_per_pixel: draft.mpp,
      georeference_source: "manual", source_image: selectedFile?.name || "screenshot"};
    delete properties.georeference_confidence;
    if (manual && latestRunSummary?.not_to_scale) properties.source_not_to_scale = true;
    if (manual && latestRunSummary?.suggested_placement) properties.placement_reviewed = true;
    // The original mask's area, contour count and confidence no longer
    // describe a hand-edited shape.
    for (const key of ["coverage_ratio", "contour_count", "extraction_confidence", "target_selection_confidence", "estimated_islands"]) {
      delete properties[key];
    }
    const geojson = {type: "FeatureCollection", features: [{type: "Feature", properties, geometry: shape}],
      metadata: {generator: "map-boundary-builder", attribution: latestGeojson?.metadata?.attribution || "© OpenStreetMap contributors · GeoNames (CC BY 4.0)",
        image_width: initial.width, image_height: initial.height, pixel_geometry: structuredClone(draft.pixels)}};
    $("saveEdit").disabled = true;
    $("alignment").inert = canvas.inert = true;
    message("Checking geometry…");
    try {
      const [stats, inputImage] = await Promise.all([measure(shape), imageUrlToStoredDataUrl(source)]);
      if (session !== run) return;
      properties.area_km2 = stats.area_km2;
      const entry = {id: "edit-" + crypto.randomUUID(), title: city + " · Edited", city,
        filename: properties.source_image, createdAt: Date.now(), geojson, inputImage,
        summary: {city, georeference: {source: "manual"}}, cacheKeys: []};
      dialog.close();
      upsertHistoryEntry(entry);
      restoreHistoryEntry(entry);
    } catch (err) {
      if (!run.signal.aborted) message(err.message);
    } finally {
      $("alignment").inert = canvas.inert = false;
      $("saveEdit").disabled = false;
    }
  };

  function updateComparison() {
    $("beforeName").textContent = pair[0].name;
    $("afterName").textContent = pair[1]?.name || "Choose a map";
    $("exportChanges").hidden = $("changes").hidden = !changes;
    $("compareHelp").hidden = Boolean(changes);
    $("compareUpload").disabled = $("compareHistory").disabled = $("compareRetry").disabled = $("compareSwitch").disabled = busy;
    $("compareFile").value = "";
    if (!changes) return;
    const stats = changes.summary;
    const area = n => (n * (metric ? 1 : 0.3861021585)).toLocaleString("en-US", {maximumFractionDigits: 3}) + (metric ? " km²" : " mi²");
    $("compareUnit").textContent = metric ? "Use mi²" : "Use km²";
    $("delta").textContent = (stats.net_km2 > 0 ? "+" : "") + area(stats.net_km2);
    $("areas").replaceChildren();
    for (const key of ["before", "after", "added", "removed", "retained", "percent"]) {
      const row = document.createElement("div");
      const title = document.createElement("span");
      title.textContent = key === "percent" ? "Net change" : key[0].toUpperCase() + key.slice(1);
      if (colors[key]) {
        const legend = document.createElement("i");
        legend.style.background = colors[key];
        title.prepend(legend);
      }
      const value = document.createElement("b");
      value.textContent = key === "percent" ? (stats.percent == null ? "—" : stats.percent.toFixed(2) + "%") : area(stats[key + "_km2"]);
      row.append(title, value);
      $("areas").append(row);
    }
  }
  async function compareTo(next, swap = false) {
    const run = session;
    const before = swap ? pair[1] : pair[0];
    busy = true;
    changes = null;
    updateComparison();
    draw();
    message("Measuring differences…");
    try {
      const result = await measure(geometry(before), geometry(next));
      if (session !== run) return;
      changes = result;
      pair = [before, next];
      $("compareHint").hidden = $("compareRetry").hidden = true;
      $("compareHistory").value = "";
      message(changes.summary.retained_km2 === 0 ? "No overlap. Check that both maps cover the same place." : "");
      fitView();
    } catch (err) {
      if (!run.signal.aborted) message(err.message);
    } finally {
      if (session === run) { busy = false; updateComparison(); }
    }
  }
  // The second map has its own picker. Never replace the first map's
  // active history item, original image or outstanding boundary choices.
  const secondLayer = $("compareLayer");
  new ResizeObserver(() => positionProposals(secondLayer)).observe(secondLayer);
  function clearSecond() {
    if (pendingFile?.url) URL.revokeObjectURL(pendingFile.url);
    pendingFile = null;
    $("compareImage").removeAttribute("src");
    $("comparePreview").hidden = $("compareChoices").hidden = $("compareSwitch").hidden = true;
    $("compareHint").hidden = $("compareRetry").hidden = true;
    $("compareCity").value = "";
    $("compareButtons").replaceChildren();
    $("compareOutlines").replaceChildren();
    secondLayer.querySelectorAll(".proposal-pin").forEach(el => el.remove());
  }
  function secondChoices() {
    if (!pendingFile?.choices || busy) return;
    const {choices, url} = pendingFile;
    $("compareSwitch").hidden = $("compareHint").hidden = $("compareRetry").hidden = true;
    $("compareImage").src = choices.summary.preview_url || url;
    $("comparePreview").hidden = $("compareChoices").hidden = false;
    changes = null;
    pair[1] = null;
    updateComparison();
    $("afterName").textContent = pendingFile.file.name;
    message("");
    drawChoices(choices.summary, secondLayer, $("compareButtons"), pickSecond, pendingFile.proposal);
    $("compareChoiceTitle").focus({preventScroll: true});
    dialog.querySelector("aside").scrollTop = 0;
  }
  function pickSecond(item) {
    if (busy || $("compareChoices").hidden) return;
    const {choices} = pendingFile;
    pendingFile.proposal = item.id;
    $("comparePreview").hidden = $("compareChoices").hidden = true;
    $("compareSwitch").hidden = false;
    $("compareSwitch").focus({preventScroll: true});
    finishSecond({...item.outcome, id: choices.id + "-" + item.id}, session, choices.id);
  }
  dialog.addEventListener("keydown", event => {
    if ($("compareChoices").hidden || event.altKey || event.metaKey || event.ctrlKey ||
        event.repeat || isEditablePasteTarget(event.target)) return;
    const item = pendingFile?.choices?.summary.proposals.find(p => String(p.id) === event.key);
    if (item) { event.preventDefault(); pickSecond(item); }
  });
  $("compareHistory").onchange = e => {
    const entry = historyEntries.find(item => item.id === e.target.value);
    if (entry) {
      clearSecond();
      compareTo({name: entry.title, geojson: entry.geojson});
    }
  };
  $("compareSwitch").onclick = secondChoices;
  $("compareUpload").onclick = () => $("compareFile").click();
  $("compareFile").onchange = e => {
    const file = e.target.files[0];
    if (!file) return;
    clearSecond();
    pendingFile = {file, url: URL.createObjectURL(file)};
    buildSecond();
  };
  $("compareRetry").onclick = buildSecond;
  $("compareCity").onkeydown = e => {
    if (e.key === "Enter") { e.preventDefault(); buildSecond(); }
  };
  async function buildSecond() {
    if (busy || !pendingFile) return;
    const run = session;
    const upload = pendingFile;
    busy = true;
    changes = null;
    pair[1] = null;
    updateComparison();
    draw();
    message("Building the second boundary…");
    try {
      const {file, proposal, resumeId} = upload;
      upload.source ??= isSvgFile(file) && !isCompressedSvgFile(file) ? await packVector(file) : file;
      const body = new FormData();
      body.set("image", upload.source, upload.source.name);
      const vector = /\.(png|jpe?g|webp|gif)$/i.test(file.name);
      body.set("preview", vector ? "vector" : "compact");
      body.set("include_overlay", "0");
      body.set("no_catalog", "1");
      body.set("manual_placement", "1");
      body.set("min_confidence", "0.55");
      body.set("simplify_px", "6");
      if (proposal) body.set("proposal", String(proposal));
      const city = $("compareCity").value.trim();
      if (city) body.set("city", city);
      const resumed = resumeId && city && await tryCityRetry(resumeId, body, upload.source, run.signal);
      const request = resumed || await requestRun(await uploadFetchOptions(body, upload.source, {signal: run.signal}));
      const {response} = request;
      let result = request.payload;
      if (!response.ok) throw new Error(result?.error || "Could not upload the second image.");
      const deadline = Date.now() + 120000;
      let delay = 50;
      while (!finalRunStatuses.has(result.status)) {
        if (!result.id || Date.now() > deadline) throw new Error("The second run timed out. Try again.");
        await new Promise(resolve => setTimeout(resolve, delay));
        delay = Math.min(350, delay * 2);
        const poll = await fetch("/api/runs/" + encodeURIComponent(result.id), {signal: run.signal});
        if (!poll.ok) throw new Error("Could not load the second boundary.");
        result = await poll.json();
      }
      if (session !== run) return;
      if (result.status === "needs_selection") {
        busy = false;
        upload.choices = result;
        secondChoices();
        return;
      }
      await finishSecond(result, run, result.id);
    } catch (error) {
      if (session === run) { busy = false; message(error.message); updateComparison(); }
    }
  }
  async function finishSecond(result, run, resumeId) {
    const upload = pendingFile;
    busy = true;
    updateComparison();
    try {
      upload.resumeId = result.summary?.can_resume ? resumeId : null;
      if (result.status === "needs_city") {
        $("compareHint").hidden = $("compareRetry").hidden = false;
        $("compareCity").focus();
        throw new Error("Enter a city for the second map.");
      }
      if (result.status !== "complete") throw new Error(result.error || result.summary?.message || "Try a clearer map.");
      const geojson = result.artifacts?.geojson_inline || result.geojson ||
        await fetch(result.artifacts.geojson, {signal: run.signal}).then(r => r.json());
      const inputImage = await (upload.thumbnail ??= imageUrlToStoredDataUrl(upload.choices?.summary.preview_url || upload.url));
      if (session !== run) return;
      const name = upload.file.name + (upload.proposal ? " · Area " + upload.proposal : "");
      upsertHistoryEntry({id: result.id || crypto.randomUUID(), title: name, city: result.city, filename: upload.file.name,
        geojson, inputImage, summary: result.summary, createdAt: Date.now(), cacheKeys: []}, false);
      await compareTo({name, geojson});
    } catch (error) {
      if (session === run) { busy = false; message(error.message); updateComparison(); }
    }
  }
  $("swapMaps").onclick = () => { clearSecond(); compareTo(pair[0], true); };
  $("compareUnit").onclick = () => { metric = !metric; updateComparison(); };
  $("exportChanges").onclick = () => {
    const doc = {...changes, metadata: {before: pair[0].name, after: pair[1].name,
      attribution: "© OpenStreetMap contributors"}};
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2)], {type: "application/geo+json"}));
    link.download = "boundary-changes.geojson";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  };

  // Project the already-loaded vector tiles into the native pixel frame.
  // Filling the water polygons before finding edges removes tile seams.
  function registrationInputs() {
    const points = rings(draft.pixels).flat();
    const range = i => [Math.min(...points.map(p => p[i])), Math.max(...points.map(p => p[i]))];
    const [x0, x1] = range(0), [y0, y1] = range(1);
    const zoom = 260 / Math.max(x1 - x0, y1 - y0);
    const size = 300;
    const pivot = [(x0 + x1) / 2, (y0 + y1) / 2];
    const offset = minus([size / 2, size / 2], rotate(pivot, 0, zoom));
    const layer = document.createElement("canvas");
    layer.width = layer.height = size;
    const c = layer.getContext("2d", {willReadFrequently: true});
    c.setTransform(zoom, 0, 0, zoom, ...offset);
    c.drawImage(image, -0.5, -0.5, initial.width, initial.height);
    const photo = c.getImageData(0, 0, size, size).data;
    function raster(sourceLayer) {
      const water = sourceLayer === "water";
      c.resetTransform();
      c.clearRect(0, 0, size, size);
      c.lineWidth = 1.8;
      for (const feature of map.querySourceFeatures("openmaptiles", {sourceLayer})) {
        if (!water && !["motorway", "primary", "trunk", "secondary"].includes(feature.properties.class)) continue;
        const g = feature.geometry;
        if (water && !["Polygon", "MultiPolygon"].includes(g.type)) continue;
        if (!water && !["LineString", "MultiLineString"].includes(g.type)) continue;
        const lines = water ? rings(g) : g.type === "LineString" ? [g.coordinates] : g.coordinates;
        c.beginPath();
        for (const line of lines) {
          line.forEach((p, i) => {
            const [x, y] = plus(offset, rotate(toPixel(project(p)), 0, zoom));
            if (i) c.lineTo(x, y); else c.moveTo(x, y);
          });
          if (water) c.closePath();
        }
        if (water) c.fill("evenodd"); else c.stroke();
      }
      return c.getImageData(0, 0, size, size).data;
    }
    return {photo, roads: raster("transportation"), water: raster("water"), size, zoom, pivot};
  }
  $("checkFit").onclick = () => {
    invalidate();
    if (!map?.isStyleLoaded() || !map.areTilesLoaded()) return message("Wait for the basemap to finish loading, then check again.");
    message("");
    $("checkFit").disabled = true;
    $("checkNote").textContent = "Matching independent patches…";
    const fail = () => {
      invalidate();
      message("The fit check is unavailable. Try matching landmarks with Pins.");
    };
    try {
      const data = registrationInputs();
      worker = new Worker(workerURL);
      worker.onerror = fail;
      worker.onmessage = ({data: match}) => {
        invalidate();
        if (!match) {
          $("checkNote").textContent = "No reliable match. Fit the map to the boundary or try two landmark pins.";
          return;
        }
        const pivot = plus(data.pivot, rotate(match.offset, 0, 1 / data.zoom));
        const angle = draft.angle + match.angle;
        const mpp = draft.mpp * match.scale;
        const origin = minus(toWorld(pivot), rotate(minus(data.pivot, center()), angle, mpp));
        const meters = draft.mpp * Math.cos(unproject(draft.origin)[1] * rad);
        const shift = Math.round(length(match.offset) / data.zoom * meters);
        const resolution = meters / data.zoom;
        const residual = match.error < 0.5 ? "under " + Math.ceil(0.5 * resolution) : Math.round(match.error * resolution);
        if (length(match.offset) < 0.5 && Math.abs(match.scale - 1) < 0.005 && Math.abs(match.angle) < 0.2) {
          $("checkNote").textContent = match.count + " matching patches · " + match.coast +
            " shoreline · " + residual + " m median residual. No meaningful shift detected.";
          return;
        }
        suggestion = {origin, angle, mpp};
        $("checkNote").textContent = match.count + " matching patches · " + match.coast + " shoreline · " +
          residual + " m median residual. Suggested shift " + shift + " m, scale " +
          (match.scale * 100).toFixed(1) + "%, rotation " + match.angle.toFixed(1) + "°.";
        $("takeFit").hidden = false;
      };
      worker.postMessage(data, [data.photo.buffer, data.roads.buffer, data.water.buffer]);
    } catch { fail(); }
  };
  $("takeFit").onclick = () => {
    const fit = suggestion;
    remember();
    Object.assign(draft, fit);
    chooseMode("pan");
    message("Suggestion applied. Inspect the result before saving.");
  };
})();
