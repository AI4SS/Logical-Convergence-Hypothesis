"use strict";

const $ = selector => document.querySelector(selector);
const all = selector => Array.from(document.querySelectorAll(selector));
const { operators, truth, compute } = Geometry;
const ideal = compute();
const names = ["All", "At least one", "Some but not all", "Not all", "None", "All or none"];
const ink = "#181a20", blue = "#3049ae", accent = "#283fa3", paper = "#fafaf7";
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
  "Four students take an exam. Each row tracks a claim as all, none, or just some of the students pass.",
  "Subtract each claim’s average hidden state across the three worlds. Opposite claims now mirror each other.",
  "Join each row’s three vectors into one profile. PCA projects the six profiles onto a plane.",
  "Select a vertex to see its opposite. Drag forward to compare models.",
  "Both models arrange the six claims similarly. Overlay their shapes to compare them.",
  ""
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
    if (playing) seek(300);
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
  const count = compact ? 26 : 42;
  ctx.save();
  ctx.globalAlpha = amount;
  for (let i = 0; i < 6; i++) {
    const [x, y] = vertices[i], [X, Y] = vertices[(i + 1) % 6];
    const grad = ctx.createLinearGradient(x, y, X, Y);
    grad.addColorStop(0, i % 2 ? "#183299" : "#7389d6");
    grad.addColorStop(.52, i % 2 ? "#465fbb" : "#354db0");
    grad.addColorStop(1, i % 2 ? "#8499dd" : "#223c9f");
    ctx.strokeStyle = grad;
    ctx.lineWidth = compact ? 1.5 : 1;
    for (let j = 0; j < count; j++) {
      const t = j / (count - 1);
      const bend = Math.cos(t * Math.PI);
      const twist = Math.sin(Math.PI * t);
      const a = .669 + bend * .25 + twist * .26;
      const b = .669 + bend * .25 - twist * .26;
      const z = .29 + .076 * bend;
      ctx.globalAlpha = amount * (.34 + .38 * t);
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
    line(dx * 208, dy * 208, dx * end, dy * end, "#969dba", .8);
  }
  for (const r of [64, 128, radius]) {
    ctx.strokeStyle = "#9ca8c8";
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
    line(x, y, nx, ny, "#243b97", 1.65);
    if (i < 3) {
      ctx.setLineDash([4, 5]);
      line(x, y, -x, -y, "#8593c4", 1.2);
      ctx.setLineDash([]);
    }
  });
  const [sx, sy] = vertices[selected < 0 ? 0 : selected];
  line(sx, sy, -sx, -sy, accent, 1.65);
  dot(0, 0, 5, paper);
  dot(0, 0, 2.5, ink);
  vertices.forEach(([x, y], i) => {
    const primary = (selected < 0 ? 0 : selected) % 3 === i % 3;
    const color = primary ? accent : ink;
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
    text(label, 22 + (w - 1) * mix(173, 128, joined), -172, font, blue);
  });
  const dimensions = v < 55 ? "3 worlds × 6 claims × 8 features" : v < 150 ? "h − mean(h) over the three worlds" : "6 profiles × 24 features → PCA";
  text(dimensions, 0, 222, mono, blue);
  ctx.restore();
  ideal.states.forEach((worlds, i) => {
    const [X, Y] = vertices[i];
    const rowY = i * 58 - 119;
    ctx.save();
    ctx.globalAlpha = 1 - smooth((v - 200) / 53);
    if (joined > 0) {
      ctx.save();
      ctx.globalAlpha *= joined;
      ctx.fillStyle = i % 3 === 0 ? "#dee4f7" : "#eef0f7";
      ctx.fillRect(-196, rowY - 25, 436, 50);
      ctx.restore();
    }
    text(operators[i], mix(-251, -224, joined), rowY + 3, 'italic 500 29px Newsreader, Georgia, serif');
    ctx.restore();
    worlds.forEach((vector, w) => {
      const baseX = 22 + (w - 1) * mix(173, 128, joined);
      ctx.save();
      ctx.globalAlpha = 1 - smooth((v - 200) / 44);
      line(baseX - 65, rowY, baseX + 65, rowY, "#a8adc4", 1);
      ctx.restore();
      vector.forEach((a, d) => {
        const b = ideal.centered[i][w][d];
        const amplitude = mix(a * 17, b * 68, centered);
        const originX = baseX + (d - 3.5) * 16;
        const t = smooth((v - 200 - 1.55 * d - w * 4) / 77);
        const x = mix(originX, X, t);
        const y = mix(rowY, Y, t) - 47 * Math.sin(t * Math.PI) * (w - 1);
        ctx.fillStyle = amplitude > 0 ? blue : "#8b91a8";
        ctx.globalAlpha = 1 - smooth((v - 282) / 15);
        const width = mix(11, 3, t);
        const height = mix(Math.abs(amplitude), 3, t);
        ctx.fillRect(x - width / 2, amplitude > 0 ? y - height : y, width, height);
      });
    });
  });
  ctx.globalAlpha = 1;
}

// The two projections have different small, synthetic claim-by-world residuals.
// Their illustrative answers follow the exam example in the paper, independently
// of the PCA coordinates. No point is inferred from a reported alignment score.
const projections = [compute(-.16).points, compute(.17).points];
const scene = $("#scene");
const overlay = $("#overlay");
const caseButtons = all("#cases button");
const namesOfStudents = ["Alice", "Ben", "Chen", "Devi"];
const examples = [
  { results: [1, null, null, null], answers: ["False", "Uncertain"],
    explanation: "Alice passed. The other three results are unknown, so “Uncertain” is correct. Try revealing their grades." },
  { results: [1, 1, 1, 1], answers: ["True", "True"],
    explanation: "All four passed. With complete evidence, both models now answer “True”." },
  { results: [1, 1, 1, 0], answers: ["False", "False"],
    explanation: "Devi failed. One counterexample makes “All four passed” false. Both models now agree." }
];
let overlayAmount = 0, overlayFrame = 0;

function showExample(index) {
  const example = examples[index];
  caseButtons.forEach((button,i) => button.setAttribute("aria-pressed", String(index === i)));
  $("#grades").replaceChildren(...example.results.map((result, i) => {
    const cell = document.createElement("span");
    const grade = document.createElement("b");
    const status = result === null ? "unknown" : result ? "passed" : "failed";
    grade.textContent = result === null ? "?" : result ? "✓" : "×";
    grade.className = result === null ? "" : result ? "known" : "known failed";
    grade.setAttribute("aria-hidden", "true");
    const description = document.createElement("span");
    description.className = "sr";
    description.textContent = " " + status;
    cell.append(namesOfStudents[i], grade, description);
    return cell;
  }));
  $("#replyA").textContent = example.answers[0];
  $("#replyB").textContent = example.answers[1];
  captions[5] = example.explanation;
  previousStage = -1;
}
caseButtons.forEach((button, i) => button.addEventListener("click", () => {
  seek(500);
  showExample(i);
  render();
}));
showExample(0);

function toggleOverlay(enabled, animate = true) {
  cancelAnimationFrame(overlayFrame);
  overlay.setAttribute("aria-pressed", String(enabled));
  overlay.querySelector("span").textContent = enabled ? "Separate shapes" : "Overlay shapes";
  const from = overlayAmount, to = enabled ? 1 : 0;
  if (!animate || reduced.matches) {
    overlayAmount = to;
    return;
  }
  const start = performance.now();
  function move(time) {
    const t = clamp((time - start) / 620);
    overlayAmount = mix(from, to, smooth(t));
    render();
    if (t < 1) overlayFrame = requestAnimationFrame(move);
  }
  overlayFrame = requestAnimationFrame(move);
}
overlay.addEventListener("click", () => {
  seek(400, true);
  toggleOverlay(overlay.getAttribute("aria-pressed") !== "true");
  render();
});

function drawComparison(split, answer) {
  const radius = mix(192, mix(117 + overlayAmount * 22, 77, answer), split);
  const cy = mix(12, -4, answer) * split;
  projections.forEach((points, model) => {
    const cx = (model ? 155 : -155) * split * (1 - overlayAmount);
    const color = model ? blue : ink;
    const coords = points.map(([x,y],i) => [
      mix(ideal.points[i][0], x, split) * radius, mix(ideal.points[i][1], y, split) * radius
    ]);
    ctx.save();
    ctx.translate(cx,cy);
    ctx.globalAlpha = smooth(split * 5);
    ctx.save();
    ctx.globalAlpha *= .6 * split * (model ? 1 - overlayAmount : 1);
    ctx.setLineDash([2,4]);
    ctx.strokeStyle = "#969eb8";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(0,0,radius,0,2*Math.PI);
    ctx.stroke();
    ctx.restore();
    ctx.save();
    ctx.globalAlpha *= .06;
    ctx.beginPath();
    coords.forEach(([x,y]) => ctx.lineTo(x,y));
    ctx.fillStyle = color;
    ctx.fill();
    ctx.restore();
    ctx.setLineDash([3,5]);
    for (let i=0; i<3; i++) {
      line(...coords[i], ...coords[i+3], color + "68", 1.4);
    }
    ctx.setLineDash(!model && overlayAmount > .5 ? [7,4] : []);
    coords.forEach(([x,y], i) => line(x,y,...coords[(i+1)%6], color, 2.7));
    ctx.setLineDash([]);
    coords.forEach(([x,y],i) => {
      const size = mix(7, 5.6, answer);
      dot(x,y,size+2,paper);
      dot(x,y,size,color);
      if (model) dot(x,y,size*.4,paper);
      ctx.save();
      ctx.globalAlpha *= (1-answer) * (1-overlayAmount) * smooth((split-.6)/.4);
      const offset = 1 + 23 / Math.hypot(x,y);
      text(operators[i],x*offset,y*offset+2,'italic 500 ' + (compact ? 27 : 21) + 'px Newsreader, Georgia, serif',color);
      ctx.restore();
    });
    ctx.restore();
    if (answer > .2) {
      ctx.save();
      ctx.globalAlpha = smooth((answer-.2)/.8);
      const end = mix(84,110,answer);
      line(cx,86,cx,end,color,1.65);
      line(cx-5,end-5,cx,end,color,1.65);
      line(cx+5,end-5,cx,end,color,1.65);
      ctx.restore();
    }
  });
}

function fade(element, opacity, interactive = false) {
  element.hidden = opacity <= 0;
  element.style.opacity = opacity;
  if (interactive) element.inert = opacity < .95;
}

function placeControls(split, answer) {
  scene.hidden = split === 0;
  if (scene.hidden) return;
  const pair = smooth((split - .46) / .54);
  fade($("#similar"), pair * (1 - smooth(answer * 3)));
  fade(overlay, smooth((split-.82)/.18) * (1-smooth(answer*4)), true);
  fade($("#modelNames"), pair);
  $("#modelNames").style.top = (mix(21, 30, answer) - 2 * overlayAmount) + "%";
  fade($("#question"), smooth((answer-.2)/.6));
  fade($("#replies"), smooth((answer-.48)/.48));
  fade($("#cases"), smooth((answer-.8)/.2), true);
}

function render() {
  const selected = hovered < 0 ? pinned : hovered;
  const stage = value < 285 ? Math.min(2, Math.round(value / 100)) : Math.round(value / 100);
  const shown = value >= 295 && value <= 305;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const split = smooth((value - 300) / 100);
  const answer = smooth((value - 400) / 100);
  const alpha = smooth((value - 245) / 55) * (1-smooth(split * 5));
  ctx.save();
  ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, canvas.width / 2, canvas.height / 2);
  ctx.clearRect(-width / 2, -height / 2, width, height);
  ctx.scale(scale, scale);
  if (alpha) drawHex(alpha, selected);
  if (value < 300) drawVectors(value);
  if (split) drawComparison(split, answer);
  ctx.restore();
  placeControls(split, answer);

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
  $(".rail").style.setProperty("--progress", value / 5 + "%");
  progress.value = Math.round(value);
  if (stage !== previousStage) {
    const shortcut = $("#compareAnswers");
    shortcut.firstChild.textContent = stage === 5 ? "Back to hexagon " : "Compare answers ";
    shortcut.querySelector("span").textContent = stage === 5 ? "←" : "→";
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
  scene.style.fontSize = scale * 20 + "px";
  scene.classList.toggle("compact", compact);
  render();
}

// The first four stages hold long enough to read the vectors. The shortcut
// begins at the hexagon and keeps both model profiles on screen until readout.
const fullStory = [[1650,1350],[1500,1250],[1500,1750],[1850,1350],[1850,1550]];
const comparison = [[0,0],[0,0],[0,0],[0,1150],[820,1230]];
let timing = fullStory, paused = false;
function setPlayState() {
  playButton.querySelector("use").setAttribute("href", playing ? "#pause" : "#play");
  playButton.querySelector("span").textContent = playing ? "Pause" : paused ? "Resume" : value === 500 ? "Replay story" : "Play full story";
}
function stop() {
  cancelAnimationFrame(frameId);
  playing = false;
  setPlayState();
}
function seek(v, keepOverlay = false) {
  if (!keepOverlay) toggleOverlay(false, false);
  if (v < 450 && value >= 450) showExample(0);
  value = v;
  pinned = hovered = -1;
  paused = false;
  stop();
  render();
}
function animate(now) {
  if (!playing) return;
  elapsed = Math.max(0, now - startTime);
  let time = elapsed, next = 500;
  for (const [i, [hold, duration]] of timing.entries()) {
    if (time < hold + duration) {
      const phase = reduced.matches ? 0 : clamp((time - hold) / duration);
      next = (i + phase) * 100;
      break;
    }
    time -= hold + duration;
  }
  if (next !== value) { value = next; render(); }
  if (value === 500) stop();
  else frameId = requestAnimationFrame(animate);
}

function startStory(shortcut) {
  if (playing && !shortcut) { paused = true; stop(); return; }
  if (shortcut || !paused) {
    showExample(0);
    elapsed = 0;
    timing = shortcut ? comparison : fullStory;
    seek(shortcut ? 300 : 0);
  }
  if (matchMedia("(max-width:760px)").matches) {
    $(".actions").scrollIntoView({block:"start", behavior:reduced.matches ? "instant" : "smooth"});
  }
  if (shortcut && reduced.matches) { seek(500); return; }
  paused = false;
  playing = true;
  startTime = performance.now() - elapsed;
  setPlayState();
  frameId = requestAnimationFrame(animate);
}
playButton.addEventListener("click", () => startStory(false));
$("#compareAnswers").addEventListener("click", () => {
  if (previousStage === 5) seek(300);
  else startStory(true);
});
// A focused vertex or comparison control must stay available during use.
$("#figure").addEventListener("focusin", event => {
  if (!playing) return;
  if (event.target.closest("#labels")) seek(300);
  else if (event.target === overlay) seek(400);
  else if (event.target.closest("#cases")) seek(500);
});
progress.addEventListener("input", () => seek(+progress.value));
steps.forEach((button, i) => button.addEventListener("click", () => seek(i * 100)));
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { pinned = hovered = -1; render(); }
});
canvas.addEventListener("click", event => {
  if (value < 295 || value > 305) return;
  const box = canvas.getBoundingClientRect();
  const position = [event.clientX - box.left - box.width / 2, event.clientY - box.top - box.height / 2];
  const hit = vertices.findIndex(([x,y]) => Math.hypot(position[0] - x * scale, position[1] - y * scale) < 22);
  if (playing && hit >= 0) seek(300);
  pinned = hit === pinned ? -1 : hit;
  render();
});
function openStage() {
  const index = ["#states","#center","#profiles","#hexagon","#models","#answers"].indexOf(location.hash);
  if (index < 0) return;
  seek(index * 100);
  if (matchMedia("(max-width:760px)").matches) $(".actions").scrollIntoView({block:"start",behavior:"instant"});
  else window.scrollTo({top:0,behavior:"instant"});
}
window.addEventListener("hashchange",openStage);
new ResizeObserver(resize).observe(canvas);
document.fonts.ready.then(resize);
resize();
openStage();


// The truth table and the worked example use the same cyclic order as the plot.
const domains = [
  {
    intro: "Four students take an exam. Either all pass, none pass, or some pass and some fail.",
    claims: ["All passed", "At least one passed", "Some but not all passed", "At least one failed", "None passed", "All passed or all failed"],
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
const tabs = all("#geometry .tabs button");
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
  all("#geometry thead span").forEach((label, i) => label.textContent = picked.worlds[i]);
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
    return '<circle cx="' + x + '" cy="' + y + '" r="6" fill="' + blue + '" stroke="#f0f2f8" stroke-width="2"/>' +
      '<text x="' + (x + 24 * dx / distance) + '" y="' + (y + 24 * dy / distance + 2) + '" ' +
      'text-anchor="middle" dominant-baseline="middle" fill="' + ink + '" font-family="Newsreader,Georgia,serif" font-style="italic" font-size="22">' + operators[i] + '</text>';
  });
  svg.innerHTML = '<circle cx="210" cy="182" r="139" stroke="#b0b8d3" fill="none" stroke-dasharray="2 5"/>' +
    '<path d="M210 30v304M56 182h308" stroke="#c9cfdf" fill="none"/>' +
    '<polygon points="' + shape(reference) + '" stroke="#737989" stroke-width="1.9" stroke-dasharray="3 5" fill="none"/>' +
    '<polygon points="' + shape(points) + '" fill="#3348b5" fill-opacity=".1" stroke="' + blue + '" stroke-width="2.2"/>' + labels.join("");
  svg.setAttribute("aria-label", "Synthetic projection. CKA " + $("#score").textContent + ". The two components explain " + $("#variance").textContent + " of variance.");
}
noise.addEventListener("input", updateProjection);
$("#reset").addEventListener("click", () => { noise.value = 0; updateProjection(); });
updateProjection();

// Reported bidirectional recovery, in percent of the full patch (Figure 5).
const contrasts = [[28,23,24], [39,33,19]];
const contrastButtons = all(".subspace .tabs button");
function setContrast(index) {
  contrastButtons.forEach((button,i) => button.setAttribute("aria-pressed", String(i === index)));
  all("#effects > div:not(.ruler)").forEach((bar,i) => {
    const percent = contrasts[index][i];
    bar.style.setProperty("--x", (percent / 40 * 100) + "%");
    bar.querySelector("b").textContent = percent + "%";
  });
}
contrastButtons.forEach((button,i) => button.addEventListener("click", () => setContrast(i)));
setContrast(0);
