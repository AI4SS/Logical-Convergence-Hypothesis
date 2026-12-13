"use strict";

const $ = selector => document.querySelector(selector);
const all = selector => Array.from(document.querySelectorAll(selector));
const { operators, truth, compute } = Geometry;
const ideal = compute();
const names = ["All", "At least one", "Some but not all", "Not all", "None", "All or none"];
const ink = "#162e30", teal = "#00695e", orange = "#cb471c", paper = "#f8f8f2";
const clamp = x => Math.min(1, Math.max(0, x));
const mix = (a, b, f) => a + (b - a) * f;
const smooth = x => clamp(x) ** 2 * (3 - 2 * clamp(x));
const canvas = $("#plot");
const ctx = canvas.getContext("2d");
const progress = $("#progress");
const playButton = $("#playButton");
const steps = all(".stops button");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const captions = [
  "Each group shows eight coordinates of a hidden state. Read a claim across three worlds.",
  "Subtract each claim’s average vector across worlds. Opposite claims now have inverted patterns.",
  "Join the three vectors in each row. PCA maps each 24-dimensional profile to one point in a plane.",
  "Select a vertex to see its opposite, or drag the timeline to build the hexagon."
];
let value = 300, pinned = -1, hovered = -1, previousStage = -1;
let playing = false, startTime = 0, frameId = 0, elapsed = 0;
let scale = 1, compact = false;
const vertices = ideal.points.map(([x, y]) => [x * 192, y * 192]);
const opposite = i => (i + 3) % 6;
const buttons = operators.map((op, i) => {
  const button = document.createElement("button");
  button.innerHTML = op + "<span>" + names[i] + "</span>";
  button.setAttribute("aria-label", op + ", " + names[i] + ". Show opposite");
  button.addEventListener("pointerenter", event => {
    if (event.pointerType === "mouse") { hovered = i; render(); }
  });
  button.addEventListener("pointerleave", () => { hovered = -1; render(); });
  button.addEventListener("click", () => {
    if (pinned === i) { pinned = -1; hovered = -1; } else { pinned = i; }
    render();
  });
  $("#labels").append(button);
  return button;
});

function dot(x, y, size, color) {
  ctx.beginPath();
  ctx.arc(x, y, size, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
}

function line(x, y, X, Y, color, weight = 1) {
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(X, Y);
  ctx.strokeStyle = color;
  ctx.lineWidth = weight;
  ctx.stroke();
}

function text(string, x, y, font, color = ink) {
  ctx.font = font;
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(string, x, y);
}

// A decorative sweep of fine lines follows each edge. Only the six nodes
// are measurements. Their positions come from PCA of the synthetic profiles.
function filaments(amount) {
  const count = compact ? 37 : 58;
  ctx.save();
  ctx.globalAlpha = amount;
  for (let i = 0; i < 6; i++) {
    const [x, y] = vertices[i], [X, Y] = vertices[(i + 1) % 6];
    const grad = ctx.createLinearGradient(x, y, X, Y);
    grad.addColorStop(0, i % 2 ? "#005652" : "#148276");
    grad.addColorStop(.52, i % 2 ? "#0c9684" : "#187b83");
    grad.addColorStop(1, i % 2 ? "#327e73" : "#005753");
    ctx.strokeStyle = grad;
    ctx.lineWidth = compact ? 1.5 : 1;
    for (let j = 0; j < count; j++) {
      const t = j / (count - 1);
      const bend = Math.cos(t * Math.PI);
      const twist = Math.sin(Math.PI * t);
      const a = .655 + bend * .435 + twist * .48;
      const b = .655 + bend * .435 - twist * .48;
      const z = .24 + .15 * bend;
      ctx.globalAlpha = amount * (.37 + .38 * t);
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.bezierCurveTo(a * x + z * X, a * y + z * Y, b * X + z * x, b * Y + z * y, X, Y);
      ctx.stroke();
    }
  }
  ctx.restore();
}

function drawHex(amount, selected) {
  ctx.save();
  ctx.globalAlpha = amount;
  const radius = 192;
  for (let i = 0; i < 180; i++) {
    const theta = i * Math.PI / 90;
    const dx = Math.cos(theta), dy = Math.sin(theta);
    const end = i % 15 === 0 ? 219 : i % 5 === 0 ? 215 : 212;
    line(dx * 208, dy * 208, dx * end, dy * end, "#95b0a7", .8);
  }
  for (const r of [64, 128, radius]) {
    ctx.strokeStyle = "#9bb7af";
    ctx.lineWidth = .75;
    ctx.setLineDash([1.4, 4]);
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  filaments(amount * (selected < 0 ? 1 : .65));
  vertices.forEach(([x, y], i) => {
    const [nx, ny] = vertices[(i + 1) % 6];
    line(x, y, nx, ny, "#095952", 1.65);
    if (i < 3) {
      ctx.setLineDash([4, 5]);
      line(x, y, -x, -y, "#4d8c86", 1.2);
      ctx.setLineDash([]);
    }
  });
  const [sx, sy] = vertices[selected < 0 ? 0 : selected];
  line(sx, sy, -sx, -sy, orange, 1.65);
  dot(0, 0, 5, paper);
  dot(0, 0, 2.5, ink);
  vertices.forEach(([x, y], i) => {
    const primary = (selected < 0 ? 0 : selected) % 3 === i % 3;
    const color = primary ? orange : teal;
    dot(x, y, 11, paper);
    dot(x, y, 9, color);
    dot(x, y, 3, paper);
  });
  ctx.restore();
}

function drawVectors(v) {
  const centered = smooth(v / 100);
  const joined = smooth((v - 100) / 100);
  const font = compact ? '500 21px DM, sans-serif' : '500 16px DM, sans-serif';
  const mono = compact ? '20px monospace' : '16px monospace';
  ctx.save();
  ctx.globalAlpha = 1 - smooth((v - 200) / 37);
  const top = v < 55 ? "Hidden states" : v < 150 ? "World-centered states" : "Operator profiles";
  text(top, 0, -222, '430 34px Newsreader, Georgia, serif');
  ["α   All", "β   None", "γ   Mixed"].forEach((label, w) => {
    text(label, 22 + (w - 1) * mix(173, 128, joined), -172, font, teal);
  });
  const dimensions = v < 55 ? "3 worlds × 6 claims × 8 features" : v < 150 ? "h − mean(h) over the three worlds" : "6 profiles × 24 features → PCA";
  text(dimensions, 0, 222, mono, teal);
  ctx.restore();
  ideal.states.forEach((worlds, i) => {
    const [X, Y] = vertices[i];
    const rowY = i * 58 - 119;
    ctx.save();
    ctx.globalAlpha = 1 - smooth((v - 200) / 53);
    if (joined > 0) {
      ctx.save();
      ctx.globalAlpha *= joined;
      ctx.fillStyle = i % 3 === 0 ? "#e0ece4" : "#edf1ea";
      ctx.fillRect(-196, rowY - 25, 436, 50);
      ctx.restore();
    }
    text(operators[i], mix(-251, -224, joined), rowY + 3, 'italic 500 29px Newsreader, Georgia, serif');
    ctx.restore();
    worlds.forEach((vector, w) => {
      const baseX = 22 + (w - 1) * mix(173, 128, joined);
      ctx.save();
      ctx.globalAlpha = 1 - smooth((v - 200) / 44);
      line(baseX - 65, rowY, baseX + 65, rowY, "#90ada4", 1);
      ctx.restore();
      vector.forEach((a, d) => {
        const b = ideal.centered[i][w][d];
        const amplitude = mix(a * 17, b * 68, centered);
        const originX = baseX + (d - 3.5) * 16;
        const t = smooth((v - 200 - 1.55 * d - w * 4) / 77);
        const x = mix(originX, X, t);
        const y = mix(rowY, Y, t) - 47 * Math.sin(t * Math.PI) * (w - 1);
        ctx.fillStyle = amplitude > 0 ? teal : orange;
        ctx.globalAlpha = 1 - smooth((v - 282) / 15);
        const width = mix(11, 3, t);
        const height = mix(Math.abs(amplitude), 3, t);
        ctx.fillRect(x - width / 2, amplitude > 0 ? y - height : y, width, height);
      });
    });
  });
  ctx.globalAlpha = 1;
}

function render() {
  const selected = hovered < 0 ? pinned : hovered;
  const stage = value < 285 ? Math.min(2, Math.round(value / 100)) : 3;
  const shown = value >= 295;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  ctx.save();
  ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, canvas.width / 2, canvas.height / 2);
  ctx.clearRect(-width / 2, -height / 2, width, height);
  ctx.scale(scale, scale);
  const alpha = smooth((value - 245) / 55);
  if (alpha) drawHex(alpha, selected);
  if (value < 300) drawVectors(value);
  ctx.restore();

  buttons.forEach((btn, i) => {
    const [x, y] = ideal.points[i];
    const distance = compact ? 252 : 244;
    const side = Math.sign(Math.round(x));
    btn.style.left = (width / 2 + side * distance * scale) + "px";
    btn.style.top = (height / 2 + y * (side ? 207 : compact ? 253 : 249) * scale) + "px";
    btn.style.opacity = alpha;
    btn.hidden = !alpha;
    btn.disabled = !shown;
    btn.classList.toggle("accent", (selected < 0 ? 0 : selected) % 3 === i % 3);
    btn.setAttribute("aria-pressed", String(pinned === i));
  });
  const note = $("#inspect");
  note.hidden = !shown || selected < 0;
  if (!note.hidden) {
    const j = opposite(selected);
    note.innerHTML = "<strong>" + names[selected] + " ↔ " + names[j] + "</strong><span>" +
      operators[selected] + " " + truth[selected].join("") + "  /  " + operators[j] + " " + truth[j].join("") + "</span>";
  }
  $(".rail").style.setProperty("--progress", value / 3 + "%");
  progress.value = value;
  if (stage !== previousStage) {
    $("#stageText").textContent = captions[stage];
    progress.setAttribute("aria-valuetext", steps[stage].textContent);
    canvas.setAttribute("aria-label", steps[stage].textContent + ". " + captions[stage]);
    steps.forEach((button, i) => {
      if (stage === i) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
    });
    previousStage = stage;
  }
  all(".track i").forEach((mark, i) => mark.classList.toggle("done", i * 100 < value));
}

function resize() {
  const {width, height} = canvas.getBoundingClientRect();
  const ratio = Math.max(2, Math.min(devicePixelRatio || 1, 2.5));
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  compact = width < 485;
  scale = Math.min(width / 660, height / (compact ? 588 : 560));
  render();
}

function stop() {
  cancelAnimationFrame(frameId);
  playing = false;
  playButton.querySelector("use").setAttribute("href", "#play");
  playButton.querySelector("span").textContent = value > 0 && value < 300 ? "Resume" : "Play construction";
}

function seek(v) {
  pinned = hovered = -1;
  value = v;
  const fraction = v % 100 / 100;
  elapsed = Math.floor(v / 100) * 3600 + (fraction ? 1950 + 1650 * fraction : 0);
  stop();
  render();
}

function animate(now) {
  if (!playing) return;
  elapsed = Math.max(0, now - startTime);
  const time = elapsed / 1000;
  const step = Math.floor(time / 3.6);
  const f = clamp((time % 3.6 - 1.95) / 1.65);
  const next = Math.min(300, (step + (reduced.matches ? 0 : f)) * 100);
  if (next !== value || time < .05) { value = next; render(); }
  if (value === 300) stop();
  else frameId = requestAnimationFrame(animate);
}

playButton.addEventListener("click", () => {
  if (playing) { stop(); return; }
  if (value >= 300) { value = 0; elapsed = 0; }
  pinned = hovered = -1;
  playing = true;
  startTime = performance.now() - elapsed;
  playButton.querySelector("span").textContent = "Pause";
  playButton.querySelector("use").setAttribute("href", "#pause");
  if (compact && matchMedia("(max-width:760px)").matches) {
    $(".actions").scrollIntoView({block:"start", behavior:reduced.matches ? "instant" : "smooth"});
  }
  render();
  frameId = requestAnimationFrame(animate);
});
progress.addEventListener("input", () => seek(+progress.value));
steps.forEach((b, i) => b.addEventListener("click", () => seek(i * 100)));
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { pinned = hovered = -1; render(); }
});
canvas.addEventListener("click", event => {
  const box = canvas.getBoundingClientRect();
  const position = [event.clientX - box.left - box.width / 2, event.clientY - box.top - box.height / 2];
  const hit = vertices.findIndex(([x,y]) => Math.hypot(position[0] - x * scale, position[1] - y * scale) < 22);
  pinned = hit === pinned || value < 295 ? -1 : hit;
  render();
});
new ResizeObserver(resize).observe(canvas);
document.fonts.ready.then(resize);
resize();

// The truth table and the worked example use the same cyclic order as the plot.
const domains = [
  {
    intro: "Imagine four lamps. In one world every lamp is lit, in another none are, and in the third only some are.",
    claims: ["All are lit", "At least one is lit", "Some but not all are lit", "At least one is off", "None are lit", "All are lit or all are off"],
    worlds: ["All", "None", "Mixed"], note: "U means all or none."
  },
  {
    intro: "Compare two heights, x and y. The first can be taller, shorter or exactly the same height as the second.",
    claims: ["x > y", "x ≥ y", "x = y", "x ≤ y", "x < y", "x ≠ y"],
    worlds: ["x > y", "x < y", "x = y"], note: "U means unequal."
  },
  {
    intro: "Follow one lamp for four days. It could be lit every day, never lit, or lit on some days and off on others.",
    claims: ["Always lit", "Lit at least once", "Both lit and off", "Off at least once", "Never lit", "Always lit or never lit"],
    worlds: ["Always", "Never", "Mixed"], note: "U means constant."
  }
];
let domain = 0, row = 0;
const tabs = all(".tabs button");
const rows = operators.map((op, i) => {
  const tr = document.createElement("tr");
  tr.innerHTML = '<th scope="row"><button><em>' + op + '</em><span></span></button></th>' +
    truth[i].map(t => '<td><i class="' + (t ? "yes" : "") + '"></i><span class="sr">' + (t ? "True" : "False") + '</span></td>').join("");
  tr.addEventListener("click", () => { row = i; updateTable(); });
  $("#truthRows").append(tr);
  return tr;
});
function updateTable() {
  const picked = domains[domain];
  $("#worldIntro").textContent = picked.intro;
  $(".key span:last-child").textContent = picked.note;
  all("thead span").forEach((label, i) => label.textContent = picked.worlds[i]);
  tabs.forEach((tab, i) => tab.setAttribute("aria-pressed", String(domain === i)));
  rows.forEach((tr, i) => {
    tr.classList.toggle("active", i === row);
    tr.querySelector("button").setAttribute("aria-pressed", String(i === row));
    tr.querySelector("button span").textContent = picked.claims[i];
  });
  const v = truth[row], total = v.reduce((a,b) => a + b);
  const name = operators[row], j = opposite(row);
  const signs = v.map(t => (3 * t - total).toString().replace("-", "−")).join(", ");
  $("#equation").innerHTML = "<span>" + name + " · " + picked.claims[row] + "</span>" +
    "<strong>(" + v.join(", ") + ") → (" + signs + ") / 3</strong>" +
    "<small>Subtract the mean, " + total + "/3, from each truth value. The opposite claim " +
    operators[j] + " has the complementary pattern (" + truth[j].join(", ") + "), so its centered vector points in exactly the opposite direction.</small>";
}
tabs.forEach((tab,i) => tab.addEventListener("click", () => { domain = i; updateTable(); }));
updateTable();

// Redraw from full feature vectors, using the projection only for display.
const noise = $("#noise");
const svg = $("#projection");
function project(points, scale = 139) {
  return points.map(([x,y]) => [210 + x * scale, 182 + y * scale]);
}
const reference = project(ideal.points);
const shape = points => points.map(p => p.join(",")).join(" ");
function updateProjection() {
  const signal = +noise.value / 100;
  const result = compute(signal);
  const points = project(result.points);
  $("#amount").textContent = signal.toFixed(2);
  $("#score").textContent = result.cka.toFixed(3);
  $("#variance").textContent = (100 * result.explained).toFixed(1) + "%";
  noise.style.setProperty("--fill", noise.value + "%");
  noise.setAttribute("aria-valuetext", signal.toFixed(2));
  const labels = points.map(([x,y], i) => {
    const [dx,dy] = result.points[i];
    const distance = Math.hypot(dx,dy);
    return '<circle cx="' + x + '" cy="' + y + '" r="6" fill="' + teal + '" stroke="#edf1e9" stroke-width="2"/>' +
      '<text x="' + (x + 24 * dx / distance) + '" y="' + (y + 24 * dy / distance + 2) + '" ' +
      'text-anchor="middle" dominant-baseline="middle" fill="' + ink + '" font-family="Newsreader,Georgia,serif" font-style="italic" font-size="22">' + operators[i] + '</text>';
  });
  svg.innerHTML = '<circle cx="210" cy="182" r="139" stroke="#bacac0" fill="none" stroke-dasharray="2 5"/>' +
    '<path d="M210 30v304M56 182h308" stroke="#c6d3c9" fill="none"/>' +
    '<polygon points="' + shape(reference) + '" stroke="' + orange + '" stroke-width="1.9" stroke-dasharray="3 5" fill="none"/>' +
    '<polygon points="' + shape(points) + '" fill="#0a927c" fill-opacity=".1" stroke="' + teal + '" stroke-width="2.2"/>' + labels.join("");
  svg.setAttribute("aria-label", "Synthetic projection. CKA " + $("#score").textContent + ". The two components explain " + $("#variance").textContent + " of variance.");
}
noise.addEventListener("input", updateProjection);
$("#reset").addEventListener("click", () => { noise.value = 0; updateProjection(); });
updateProjection();

$("#changeEvidence").addEventListener("click", event => {
  const button = event.currentTarget;
  const known = button.getAttribute("aria-pressed") === "false";
  button.setAttribute("aria-pressed", String(known));
  $("#premise").textContent = known ? "The badge is metal and red." : "The badge is made of metal.";
  $("#replyA").textContent = known ? "True" : "Uncertain";
  $("#replyB").textContent = known ? "True" : "False";
  $("#replyB").style.color = known ? "#95ddc4" : "";
  $("#reason").textContent = known ? "The evidence now fixes the color. Every compatible world makes the claim true." : "Metal tells us nothing about color. Both red and non-red badges fit the evidence.";
  button.textContent = known ? "Remove color evidence −" : "Add color evidence +";
});
