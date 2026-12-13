(() => {
  const plot = document.getElementById("alignmentPlot");
  if (!plot) return;

  const checkpoint = document.getElementById("checkpoint");
  const checkpointTokens = document.getElementById("checkpointTokens");
  const checkpointScore = document.getElementById("checkpointScore");
  const domainSelect = document.getElementById("referenceDomain");
  const modes = ["trajectory", "reference"].map(name => ({
    name,
    tab: document.getElementById(`${name}Tab`),
    tools: document.getElementById(`${name}Tools`),
    note: document.getElementById(`${name}Note`)
  }));

  // Billions of training tokens and mean three-domain sample CKA at relative depth 0.8.
  const checkpoints = [
    [5, 0.0946],
    [26, 0.2239],
    [101, 0.2459],
    [248, 0.2523],
    [500, 0.3211],
    [999, 0.3650],
    [2001, 0.3288],
    [3499, 0.3724],
    [4050, 0.6812]
  ];

  // Table 1 peak-layer CKA and the reported 95% interval in each domain.
  const domains = {
    quant: "Quantifier",
    order: "Arithmetic order",
    modal: "Modal/temporal"
  };
  const referenceRows = [
    { name: "Random Initialization", quant: [0.730, 0.69, 0.74], order: [0.394, 0.38, 0.41], modal: [0.475, 0.47, 0.49] },
    { name: "Phi-3.5-Mini", quant: [0.792, 0.77, 0.81], order: [0.975, 0.97, 0.98], modal: [0.957, 0.94, 0.97] },
    { name: "Llama-3-8B-Instruct", quant: [0.860, 0.84, 0.88], order: [0.996, 0.99, 1.00], modal: [0.907, 0.89, 0.92] },
    { name: "Qwen2.5-1.5B-Instruct", quant: [0.747, 0.72, 0.76], order: [0.679, 0.67, 0.69], modal: [0.911, 0.90, 0.92] },
    { name: "Qwen2.5-7B-Instruct", quant: [0.950, 0.93, 0.96], order: [0.985, 0.98, 0.99], modal: [0.944, 0.93, 0.95] },
    { name: "Qwen2.5-7B (+RL)", quant: [0.941, 0.91, 0.96], order: [0.994, 0.99, 1.00], modal: [0.932, 0.92, 0.94] },
    { name: "Qwen2.5-32B-Instruct", quant: [0.952, 0.93, 0.96], order: [0.992, 0.99, 0.99], modal: [0.913, 0.89, 0.93] }
  ];

  const ink = "#181A20";
  const muted = "#545965";
  const rules = "#DADCE4";
  const blue = "#3049AE";
  const white = "#FFF";
  const height = 310;
  const axisY = 258;
  const number = new Intl.NumberFormat("en-US");
  let mode = "trajectory";
  let renderedWidth = 0;
  let selected = checkpoints.length - 1;
  let moveMarker = null;

  function svgElement(parent, tag, attributes = {}) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) {
      element.setAttribute(name, value);
    }
    parent?.append(element);
    return element;
  }

  function line(parent, x1, y1, x2, y2, stroke, attributes = {}) {
    return svgElement(parent, "line", { x1, y1, x2, y2, stroke, ...attributes });
  }

  function label(parent, value, x, y, attributes = {}) {
    const element = svgElement(parent, "text", { x, y, fill: muted, "font-size": 12, ...attributes });
    element.textContent = value;
    return element;
  }

  function setCheckpoint(index) {
    selected = index;
    const [tokens, score] = checkpoints[index];
    checkpoint.value = index;
    checkpoint.style.setProperty("--fill", `${index / (checkpoints.length - 1) * 100}%`);
    checkpointTokens.textContent = `${number.format(tokens)}B tokens`;
    checkpointScore.textContent = score.toFixed(3);
    checkpoint.setAttribute("aria-valuetext", `${checkpointTokens.textContent}, sample CKA ${checkpointScore.textContent}`);
    moveMarker?.(index);
  }

  function drawTrajectory(svg, width) {
    const left = 38;
    const right = width - 16;
    const top = 27;
    const x = tokens => left + tokens * (right - left) / 4200;
    const y = score => axisY - score * (axisY - top) / 0.8;
    const points = checkpoints.map(([tokens, score]) => [x(tokens), y(score)]);

    label(svg, "Sample CKA", left, 13, { fill: ink, "font-weight": 550 });
    for (const tick of [0, 0.2, 0.4, 0.6, 0.8]) {
      const position = y(tick);
      line(svg, left, position, right, position, rules);
      label(svg, tick.toFixed(1), left - 9, position, {
        "dominant-baseline": "central", "text-anchor": "end"
      });
    }
    for (const tick of [0, 1000, 2000, 3000, 4000]) {
      const position = x(tick);
      line(svg, position, axisY, position, axisY + 5, rules);
      label(svg, number.format(tick), position, axisY + 19, { "text-anchor": "middle" });
    }
    label(svg, "Training tokens (billions)", (left + right) / 2, height - 8, {
      "text-anchor": "middle", fill: ink, "font-weight": 550
    });

    const guide = line(svg, left, top, left, axisY, blue, {
      "stroke-dasharray": "3 4", opacity: 0.45
    });
    svgElement(svg, "polyline", {
      points: points.map(point => point.join(",")).join(" "),
      fill: "none", stroke: blue, "stroke-width": 2.1,
      "stroke-linecap": "round", "stroke-linejoin": "round"
    });
    for (const [cx, cy] of points) {
      svgElement(svg, "circle", { cx, cy, r: 3.4, fill: blue, stroke: white, "stroke-width": 1.2 });
    }
    const marker = svgElement(svg, "g", { "aria-hidden": "true" });
    svgElement(marker, "circle", { r: 7, fill: white, stroke: blue, "stroke-width": 1.4 });
    svgElement(marker, "circle", { r: 3.6, fill: blue });

    moveMarker = index => {
      const [cx, cy] = points[index];
      guide.setAttribute("x1", cx);
      guide.setAttribute("x2", cx);
      guide.setAttribute("y1", cy);
      marker.setAttribute("transform", `translate(${cx} ${cy})`);
    };
    moveMarker(selected);

    let activePointer = null;
    svg.style.touchAction = "pan-y";
    svg.style.userSelect = "none";
    svg.style.webkitUserSelect = "none";

    function selectAt(event, scrub) {
      const bounds = svg.getBoundingClientRect();
      const px = (event.clientX - bounds.left) * width / bounds.width;
      const py = (event.clientY - bounds.top) * height / bounds.height;
      if (!scrub && (px < left - 12 || px > right + 12 || py < top - 12 || py > axisY + 12)) return;

      let closest = 0;
      let distance = Infinity;
      let nearestOnAxis = 0;
      let axisDistance = Infinity;
      for (const [index, [cx, cy]] of points.entries()) {
        const dx = Math.abs(px - cx);
        const separation = Math.hypot(dx, py - cy);
        if (separation < distance) {
          distance = separation;
          closest = index;
        }
        if (dx < axisDistance) {
          axisDistance = dx;
          nearestOnAxis = index;
        }
      }
      if (distance <= 16) setCheckpoint(closest);
      else if (scrub) setCheckpoint(nearestOnAxis);
    }

    svg.addEventListener("pointerdown", event => {
      if (activePointer !== null || event.button !== 0) return;
      const bounds = svg.getBoundingClientRect();
      const py = (event.clientY - bounds.top) * height / bounds.height;
      if (py < top || py > axisY) return;
      activePointer = event.pointerId;
      svg.setPointerCapture(event.pointerId);
      selectAt(event, true);
    });
    svg.addEventListener("pointermove", event => {
      if (event.pointerId === activePointer) selectAt(event, true);
      else if (activePointer === null && event.pointerType !== "touch") selectAt(event, false);
    });
    svg.addEventListener("lostpointercapture", () => { activePointer = null; });
  }

  function drawReference(svg, width, domain) {
    const compact = width < 460;
    const left = compact ? 138 : 172;
    const right = width - (compact ? 43 : 59);
    const x = score => left + (score - 0.35) * (right - left) / 0.65;
    const fontSize = compact ? 12 : 13;
    const interval = label(svg, "", width - 2, 14, { "text-anchor": "end" });
    let hoveredRow = null;
    let focusedRow = null;

    const grid = svgElement(svg, "g", { "aria-hidden": "true" });
    for (const tick of [0.4, 0.6, 0.8, 1.0]) {
      const position = x(tick);
      line(grid, position, 24, position, axisY, rules);
      label(grid, tick.toFixed(1), position, axisY + 19, { "text-anchor": "middle" });
    }
    line(grid, left, axisY, right, axisY, rules);
    label(grid, "Peak-layer CKA", (left + right) / 2, height - 8, {
      "text-anchor": "middle", fill: ink, "font-weight": 550
    });

    function showInterval(row) {
      if (row) row.highlight.setAttribute("fill-opacity", row === focusedRow ? 0.085 : 0.045);
      const active = hoveredRow || focusedRow;
      interval.textContent = active ? `95% CI [${active.low}, ${active.high}]` : "";
    }

    for (const [index, model] of referenceRows.entries()) {
      const [score, low, high] = model[domain];
      const value = score.toFixed(3);
      const y = 39 + index * 33;
      const row = { low: low.toFixed(2), high: high.toFixed(2) };
      const group = svgElement(svg, "g", {
        tabindex: 0, role: "img",
        "aria-label": `${model.name}, peak-layer CKA ${value}, 95% confidence interval ${row.low} to ${row.high}`
      });
      group.style.outline = "none";
      row.highlight = svgElement(group, "rect", {
        x: 0, y: y - 14, width, height: 28, rx: 2,
        fill: blue, "fill-opacity": 0, stroke: blue, "stroke-opacity": 0
      });

      label(group, model.name, 3, y, { "dominant-baseline": "central", fill: ink, "font-size": fontSize });
      line(group, x(low), y, x(high), y, blue, { "stroke-width": 1.5 });
      line(group, x(low), y - 5, x(low), y + 5, blue);
      if (high !== low) line(group, x(high), y - 5, x(high), y + 5, blue);
      svgElement(group, "circle", { cx: x(score), cy: y, r: 3.2, fill: blue });
      label(group, value, width - 3, y, {
        "dominant-baseline": "central", "text-anchor": "end",
        fill: ink, "font-size": fontSize, "font-weight": 550
      });

      group.addEventListener("pointerenter", () => { hoveredRow = row; showInterval(row); });
      group.addEventListener("pointerleave", () => {
        hoveredRow = null;
        if (row !== focusedRow) row.highlight.setAttribute("fill-opacity", 0);
        showInterval(focusedRow);
      });
      group.addEventListener("focus", () => {
        focusedRow = row;
        row.highlight.setAttribute("stroke-opacity", 0.55);
        showInterval(row);
      });
      group.addEventListener("blur", () => {
        focusedRow = null;
        row.highlight.setAttribute("stroke-opacity", 0);
        row.highlight.setAttribute("fill-opacity", 0);
        showInterval(hoveredRow);
      });
    }
  }

  function render() {
    const width = plot.getBoundingClientRect().width;
    if (!width) return;
    renderedWidth = width;
    moveMarker = null;

    const trajectory = mode === "trajectory";
    const svg = svgElement(null, "svg", {
      width, height, viewBox: `0 0 ${width} ${height}`, role: trajectory ? "img" : "group"
    });
    Object.assign(svg.style, {
      display: "block", width: "100%", height: "auto",
      fontFamily: "DM, Arial, sans-serif", fontVariantNumeric: "tabular-nums"
    });

    if (trajectory) {
      svg.setAttribute("aria-label", "Mean sample CKA with Llama-3-8B-Instruct across nine OLMo-2 7B checkpoints. The checkpoint slider lists each value.");
      drawTrajectory(svg, width);
    } else {
      const domain = domainSelect.value;
      svg.setAttribute("aria-label", `${domains[domain]} peak-layer CKA with the reference hexagon`);
      drawReference(svg, width, domain);
    }
    plot.replaceChildren(svg);
  }

  function setMode(name) {
    mode = name;
    for (const controls of modes) {
      const active = controls.name === name;
      controls.tab.setAttribute("aria-pressed", active);
      controls.tools.hidden = !active;
      controls.note.hidden = !active;
    }
    render();
  }

  for (const { name, tab } of modes) {
    tab.addEventListener("click", () => {
      if (mode !== name) setMode(name);
    });
  }
  checkpoint.addEventListener("input", () => setCheckpoint(Number(checkpoint.value)));
  domainSelect.addEventListener("change", render);
  setCheckpoint(selected);
  setMode(mode);

  new ResizeObserver(() => {
    if (plot.getBoundingClientRect().width !== renderedWidth) render();
  }).observe(plot);
})();
