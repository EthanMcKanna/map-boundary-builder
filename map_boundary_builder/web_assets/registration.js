// Registration is local to the map view. No pixels or tile features leave the browser.
function responses({size: n, photo, roads, water}) {
  const gray = new Float32Array(n * n);
  const shore = new Float32Array(n * n);
  const streets = new Float32Array(n * n);
  const lines = new Float32Array(n * n);
  const edges = new Float32Array(n * n);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = (photo[4*i] + 2 * photo[4*i+1] + photo[4*i+2]) / 4;
    streets[i] = roads[4*i+3] / 255;
  }
  for (let i = 4*n; i < gray.length - 4*n; i++) {
    if (i % n < 4 || i % n >= n - 4 || photo[4*i+3] < 250) continue;
    const neighbors = [3, 3*n, 2*n+2, 2*n-2];
    let ridge = 0, edge = 0;
    for (const k of neighbors) {
      const left = gray[i-k], right = gray[i+k];
      const a = gray[i] - left, b = gray[i] - right;
      if (a * b > 0) ridge = Math.max(ridge, Math.min(Math.abs(a), Math.abs(b)));
      edge = Math.max(edge, Math.abs(left - right));
    }
    // Clip labels, borders and large variations in basemap contrast.
    lines[i] = edge > 50 || ridge > 50 ? 0 : Math.min(ridge, 22);
    edges[i] = edge > 50 ? 0 : Math.min(edge, 15);
    const inside = j => water[4*j+3] >= 128;
    if (inside(i-1) !== inside(i+1) || inside(i-n) !== inside(i+n)) shore[i] = 1;
  }
  function blur(a) {
    const result = new Float32Array(n * n);
    for (let i = n + 1; i < a.length - n - 1; i++) {
      result[i] = (4*a[i] + 2*(a[i-1]+a[i+1]+a[i-n]+a[i+n]) +
        a[i-n-1]+a[i-n+1]+a[i+n-1]+a[i+n+1]) / 16;
    }
    return result;
  }
  return [[blur(streets), blur(lines)], [blur(shore), blur(edges)]];
}

function matchPatch(ref, src, n, x, y) {
  // Correlate a 46px patch over nearby translations. Reject long straight
  // shorelines and grids with a second, similarly strong displacement.
  const half = 23, span = 12;
  const indices = [], weights = [];
  let sum = 0, squared = 0;
  for (let j = y-half; j < y+half; j += 2) for (let i = x-half; i < x+half; i += 2) {
    const k = j*n+i;
    indices.push(k);
    weights.push(ref[k]);
    sum += ref[k];
    squared += ref[k] ** 2;
  }
  const count = indices.length, norm = squared - sum * sum / count;
  if (norm < 5) return null;
  const scores = [];
  let best = {score: -1};
  for (let v = -span; v <= span; v++) for (let u = -span; u <= span; u++) {
    const offset = v*n + u;
    let total = 0, energy = 0, dot = 0;
    for (let i = 0; i < count; i++) {
      const val = src[indices[i]+offset];
      total += val;
      energy += val * val;
      dot += val * weights[i];
    }
    const score = (dot - total * sum / count) / Math.sqrt(norm * Math.max(1, energy - total * total / count));
    scores.push({u, v, score});
    if (score > best.score) best = {u, v, score};
  }
  if (best.score < 0.36 || Math.max(Math.abs(best.u), Math.abs(best.v)) === span) return null;
  if (scores.some(p => Math.hypot(p.u-best.u, p.v-best.v) >= 4 && p.score > best.score - 0.075)) return null;
  return {x: x - n/2 + best.u, y: y - n/2 + best.v, dx: -best.u, dy: -best.v, score: best.score};
}

function solve(points) {
  const mean = key => points.reduce((sum, p) => sum + p[key], 0) / points.length;
  const x = mean("x"), y = mean("y"), dx = mean("dx"), dy = mean("dy");
  let norm = 0, dot = 0, cross = 0;
  for (const p of points) {
    const a = p.x - x, b = p.y - y;
    norm += a*a + b*b;
    dot += a*p.dx + b*p.dy;
    cross += a*p.dy - b*p.dx;
  }
  const k = dot / norm, r = cross / norm;
  const offset = [dx - k*x + r*y, dy - k*y - r*x];
  const error = p => Math.hypot(offset[0]+k*p.x-r*p.y-p.dx, offset[1]+r*p.x+k*p.y-p.dy);
  return {offset, scale: Math.hypot(1+k, r), angle: Math.atan2(r, 1+k) * 180 / Math.PI, error};
}

function match(data) {
  const channels = responses(data);
  const points = [];
  for (let y = 50; y <= 250; y += 50) for (let x = 50; x <= 250; x += 50) {
    let [road, coast] = channels.map(([ref, src]) => matchPatch(ref, src, data.size, x, y));
    if (road && coast && Math.hypot(road.dx-coast.dx, road.dy-coast.dy) > 3) {
      // A weak shoreline can sit next to a stronger bridge (or vice versa).
      if (Math.abs(road.score - coast.score) < 0.1) continue;
      if (road.score > coast.score) coast = null;
      else road = null;
    }
    const point = !coast || (road && road.score > coast.score) ? road : coast;
    if (point) points.push({...point, coast: Boolean(coast)});
  }
  // Use pairs as hypotheses. Require support in both axes and independently
  // predict each accepted displacement from the remaining patches.
  let inliers = [];
  for (const a of points) for (const b of points) {
    if (Math.hypot(a.x-b.x, a.y-b.y) < 90) continue;
    const fit = solve([a, b]);
    const votes = points.filter(p => fit.error(p) <= 2.1);
    if (votes.length > inliers.length) inliers = votes;
  }
  if (inliers.length < Math.max(5, points.length * 0.7)) return null;
  for (const key of ["x", "y"]) {
    const coords = inliers.map(p => p[key]);
    if (Math.max(...coords) - Math.min(...coords) < 85) return null;
  }
  const errors = inliers.map(p => solve(inliers.filter(q => p !== q)).error(p)).sort((a,b) => a-b);
  const error = errors[Math.floor(errors.length / 2)];
  const {offset, scale, angle} = solve(inliers);
  if (error > 1.5 || Math.abs(angle) > 3 || Math.abs(scale-1) > 0.06 || Math.hypot(...offset) > 14) return null;
  return {offset, scale, angle, error, count: inliers.length, coast: inliers.filter(p => p.coast).length};
}
self.onmessage = e => self.postMessage(match(e.data));
