(() => {
  "use strict";

  const byId = id => document.getElementById(id);
  const menu = byId("contentsButton");
  const nav = menu.closest("nav");
  function setMenu(open) {
    menu.setAttribute("aria-expanded", String(open));
  }
  menu.addEventListener("click", () => setMenu(menu.getAttribute("aria-expanded") !== "true"));
  document.addEventListener("click", event => {
    if (!menu.contains(event.target)) setMenu(false);
  });
  nav.addEventListener("focusout", event => {
    if (!nav.contains(event.relatedTarget)) setMenu(false);
  });
  nav.addEventListener("keydown", event => {
    if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
      setMenu(false);
      menu.focus();
    }
  });
  matchMedia("(max-width:760px)").addEventListener("change", () => setMenu(false));

  // Figure numbers follow the manuscript captions. The convergence plot is
  // Figure 3 and the construction of the representation matrix is Figure 4.
  const figures = [
    {
      caption: "A shared logical structure can coexist with different answers. The badge example illustrates why incomplete evidence matters.",
      alt: "Two schematic geometries approach the same hexagon. Knowing a badge is metal leaves its color uncertain, yet one model answers False."
    },
    {
      caption: "The framework connects logical geometry with the computations behind a model’s answer.",
      alt: "Matched exam scenarios yield a hidden-state matrix. Two similar geometries lead to different answers. Probes and activation swaps test how this happens."
    },
    {
      caption: "Layer-wise alignment, similarity across models, the shared truth direction, and projections of the six operator profiles.",
      alt: "Projected profiles range from a nearly flat arrangement at random initialization to hexagon-like structures in trained models."
    },
    {
      caption: "Center each operator across worlds, join its responses, then compute the inner products between the six profiles.",
      alt: "A three by six truth table and corresponding hidden states yield six profiles of length three D and a six by six Gram matrix."
    },
    {
      caption: "Model agreement, probe and model readouts, causal effects of a two-dimensional patch, and transfers between base and RL checkpoints.",
      alt: "Model pairs with similar hidden states can disagree on judgments. Four panels compare agreement, macro-F1 by layer, intervention effects and FOLIO recall."
    },
    {
      caption: "The truth and uncertainty directions account for part of the full intervention effect. Selected and random head swaps affect recall differently.",
      alt: "Tests of truth-axis removal and two-dimensional patches. On FOLIO, swapping selected heads raises base recall from 20.3% to 29.0% and lowers RL recall from 33.3% to 20.3%."
    },
    {
      caption: "How answer order, model architecture, and post-training change the relationship between logical structure and behavior.",
      alt: "Option order changes native recall more than probe recall. The remaining panels compare circuit ablations and calibration across models and tasks."
    }
  ];
  const choices = Array.from(document.querySelectorAll("[data-figure]"));
  const viewer = byId("figureViewer");
  const viewport = viewer.querySelector(".viewerImage");
  const inlineImage = byId("inlineFigure");
  const fullImage = byId("fullFigure");
  const zoom = byId("zoomFigure");
  const overview = byId("overview");
  const lens = overview.querySelector("i");
  const phone = matchMedia("(max-width:760px) and (min-height:560px)");
  let selected = 2;
  let enlarged = 2;

  function setImage(img, number) {
    img.alt = figures[number - 1].alt;
    img.src = "figures/figure-" + number + ".png";
  }
  function select(number) {
    selected = number;
    for (const button of choices) {
      button.setAttribute("aria-pressed", String(+button.dataset.figure === number));
    }
    setImage(inlineImage, number);
    byId("inlineNumber").textContent = "Figure " + number;
    byId("inlineCaption").textContent = figures[number - 1].caption;
    byId("enlarge").setAttribute("aria-label", "Enlarge Figure " + number);
  }
  // The small overview shows which part of a wide paper plot is visible.
  function updateLens() {
    if (!overview.offsetWidth || !fullImage.width || !fullImage.height) return;
    const bounds = viewport.getBoundingClientRect();
    const image = fullImage.getBoundingClientRect();
    const left = Math.max(0, bounds.left - image.left);
    const top = Math.max(0, bounds.top - image.top);
    lens.style.left = 100 * left / image.width + "%";
    lens.style.top = 100 * top / image.height + "%";
    lens.style.width = 100 * Math.min(viewport.clientWidth, image.width - left) / image.width + "%";
    lens.style.height = 100 * Math.min(viewport.clientHeight, image.height - top) / image.height + "%";
  }
  function panTo(x, y) {
    viewport.scrollLeft = x * fullImage.width - viewport.clientWidth / 2;
    viewport.scrollTop = y * fullImage.height - viewport.clientHeight / 2;
    updateLens();
  }
  function panFromOverview(event) {
    const box = overview.getBoundingClientRect();
    panTo((event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
  }
  overview.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    overview.setPointerCapture(event.pointerId);
    panFromOverview(event);
  });
  overview.addEventListener("pointermove", event => {
    if (overview.hasPointerCapture(event.pointerId)) panFromOverview(event);
  });
  viewport.addEventListener("scroll", updateLens, { passive: true });
  const resizeLens = new ResizeObserver(updateLens);
  resizeLens.observe(viewport);
  resizeLens.observe(fullImage);
  function setZoom(enabled) {
    viewport.classList.toggle("zoomed", enabled);
    zoom.textContent = enabled ? "Fit figure" : "Zoom in";
    viewport.scrollTo(0, 0);
    updateLens();
  }
  function show(number) {
    enlarged = number;
    setImage(fullImage, number);
    setImage(byId("overviewFigure"), number);
    const detailWidth = number === 1 ? 630 : number === 4 ? 860 : 1180;
    viewport.style.setProperty("--detail-width", detailWidth + "px");
    byId("viewerTitle").textContent = "Figure " + number + " · " + choices[number - 1].querySelector("span").textContent;
    byId("viewerCaption").textContent = figures[number - 1].caption;
    if (!viewer.open) viewer.showModal();
    setZoom(phone.matches);
  }
  function shift(direction) {
    show((enlarged - 1 + direction + figures.length) % figures.length + 1);
  }
  function toggleZoom(event) {
    if (viewport.classList.contains("zoomed")) {
      setZoom(false);
      return;
    }
    const box = fullImage.getBoundingClientRect();
    const onPlot = event.target === fullImage;
    const x = onPlot ? (event.clientX - box.left) / box.width : .5;
    const y = onPlot ? (event.clientY - box.top) / box.height : .5;
    setZoom(true);
    panTo(x, y);
  }
  choices.forEach(button => {
    const number = +button.dataset.figure;
    button.setAttribute("aria-label", "Figure " + number + ", " + button.querySelector("span").textContent);
    button.addEventListener("click", () => select(number));
  });
  byId("enlarge").addEventListener("click", () => show(selected));
  document.querySelectorAll("[data-open-figure]").forEach(button => {
    button.addEventListener("click", () => show(+button.dataset.openFigure));
  });
  byId("closeFigure").addEventListener("click", () => viewer.close());
  byId("previousFigure").addEventListener("click", () => shift(-1));
  byId("nextFigure").addEventListener("click", () => shift(1));
  fullImage.addEventListener("click", toggleZoom);
  zoom.addEventListener("click", toggleZoom);
  viewer.addEventListener("keydown", event => {
    if (viewport.classList.contains("zoomed") && event.target === viewport) return;
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      shift(event.key === "ArrowRight" ? 1 : -1);
    }
  });
  viewer.addEventListener("click", event => {
    if (event.target !== viewer) return;
    const box = viewer.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom) viewer.close();
  });

  function followLink() {
    if (location.hash === "#geometry") byId("geometry").open = true;
    const match = /^#figure-([1-7])$/.exec(location.hash);
    if (match) {
      select(+match[1]);
      byId("figures").scrollIntoView({behavior: "instant"});
    }
  }
  window.addEventListener("hashchange", followLink);
  followLink();
})();
