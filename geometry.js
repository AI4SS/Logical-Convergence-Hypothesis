(() => {
  "use strict";

  const operators = Object.freeze(["A", "I", "Y", "O", "E", "U"]);
  const truth = Object.freeze([
    [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 1], [0, 1, 0], [1, 1, 0],
  ].map(row => Object.freeze(row)));
  const halfWidth = Math.sqrt(3) / 2;
  const idealPoints = [
    [halfWidth, -0.5], [halfWidth, 0.5], [0, 1],
    [-halfWidth, 0.5], [-halfWidth, -0.5], [0, -1],
  ];

  const weights = [0.82, -1.10, 0.56, 0.68, -0.47, 1.03, -0.76, 0.28];
  const directionLength = Math.hypot(...weights);
  const direction = weights.map(weight => weight / directionLength);

  // A fixed seed supplies synthetic offsets and residuals for every slider value.
  let seed = 4104019359;
  function sampleVector(scale) {
    return direction.map(() => {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      return scale * (2 * seed / 2 ** 32 - 1);
    });
  }
  const offsets = truth.map(() => sampleVector(0.9));
  const residuals = truth.map(worlds => worlds.map(() => sampleVector(0.85)));

  function dot(left, right) {
    return left.reduce((sum, value, i) => sum + value * right[i], 0);
  }

  function centerVectors(vectors) {
    const mean = vectors[0].map((_, i) => (
      vectors.reduce((sum, vector) => sum + vector[i], 0) / vectors.length
    ));
    return vectors.map(vector => vector.map((value, i) => value - mean[i]));
  }

  function operatorGram(profiles) {
    const centered = centerVectors(profiles);
    return centered.map(left => centered.map(right => dot(left, right)));
  }

  const idealProfiles = truth.map(worlds => (
    centerVectors(worlds.map(value => direction.map(component => value * component))).flat()
  ));
  const idealGram = operatorGram(idealProfiles).flat();
  const idealGramNorm = Math.hypot(...idealGram);

  // Jacobi rotations diagonalize the symmetric operator Gram matrix.
  function eigendecompose(gram) {
    const matrix = gram.map(row => row.slice());
    const eigenvectors = gram.map((row, i) => row.map((_, j) => Number(i === j)));

    for (let iteration = 0; iteration < 100; iteration++) {
      let p = 0;
      let q = 1;
      for (let i = 0; i < matrix.length; i++) {
        for (let j = i + 1; j < matrix.length; j++) {
          if (Math.abs(matrix[i][j]) > Math.abs(matrix[p][q])) {
            p = i;
            q = j;
          }
        }
      }
      const cross = matrix[p][q];
      if (Math.abs(cross) < 1e-12) break;

      const left = matrix[p][p];
      const right = matrix[q][q];
      const angle = Math.atan2(2 * cross, right - left) / 2;
      const c = Math.cos(angle);
      const s = Math.sin(angle);
      matrix[p][p] = c * c * left - 2 * c * s * cross + s * s * right;
      matrix[q][q] = s * s * left + 2 * c * s * cross + c * c * right;
      matrix[p][q] = matrix[q][p] = 0;

      for (let i = 0; i < matrix.length; i++) {
        if (i !== p && i !== q) {
          const a = matrix[i][p];
          const b = matrix[i][q];
          matrix[p][i] = matrix[i][p] = c * a - s * b;
          matrix[q][i] = matrix[i][q] = s * a + c * b;
        }
        const a = eigenvectors[i][p];
        const b = eigenvectors[i][q];
        eigenvectors[i][p] = c * a - s * b;
        eigenvectors[i][q] = s * a + c * b;
      }
    }

    const values = matrix.map((row, i) => row[i]);
    const order = values.map((_, i) => i).sort((a, b) => values[b] - values[a]);
    const topTwo = order.slice(0, 2);
    const scores = eigenvectors.map(row => topTwo.map(i => row[i] * Math.sqrt(values[i])));
    const totalVariance = values.reduce((sum, value) => sum + value, 0);
    const explained = (values[topTwo[0]] + values[topTwo[1]]) / totalVariance;
    return { scores, explained: Math.min(1, explained) };
  }

  // Least-squares orthogonal alignment considers both rotations and reflections.
  function alignToIdeal(scores) {
    let rotationCos = 0;
    let rotationSin = 0;
    let reflectionCos = 0;
    let reflectionSin = 0;
    scores.forEach(([x, y], i) => {
      const [a, b] = idealPoints[i];
      rotationCos += a * x + b * y;
      rotationSin += b * x - a * y;
      reflectionCos += a * x - b * y;
      reflectionSin += b * x + a * y;
    });
    const rotationNorm = Math.hypot(rotationCos, rotationSin);
    const reflectionNorm = Math.hypot(reflectionCos, reflectionSin);
    const reflect = reflectionNorm > rotationNorm;
    const c = reflect ? reflectionCos / reflectionNorm : rotationCos / rotationNorm;
    const s = reflect ? reflectionSin / reflectionNorm : rotationSin / rotationNorm;
    const radius = Math.max(...scores.map(([x, y]) => Math.hypot(x, y)));
    return scores.map(([x, y]) => {
      const vertical = reflect ? -y : y;
      return [(c * x - s * vertical) / radius, (s * x + c * vertical) / radius];
    });
  }

  function compute(noise = 0) {
    const states = truth.map((worlds, operator) => worlds.map((value, world) => direction.map(
      (component, d) => offsets[operator][d] + value * component + noise * residuals[operator][world][d],
    )));
    const centered = states.map(centerVectors);
    const profiles = centered.map(worlds => worlds.flat());
    const gram = operatorGram(profiles);
    const flatGram = gram.flat();
    const cka = Math.min(1, dot(flatGram, idealGram) / (Math.hypot(...flatGram) * idealGramNorm));
    const { scores, explained } = eigendecompose(gram);
    return { states, centered, profiles, points: alignToIdeal(scores), cka, explained };
  }

  const Geometry = { operators, truth, compute };
  globalThis.Geometry = Geometry;
  if (typeof module !== "undefined" && module.exports) module.exports = Geometry;
})();
