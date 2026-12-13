const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

const source = fs.readFileSync(path.join(__dirname, "../map_boundary_builder/web_assets/registration.js"), "utf8");
const run = vm.runInNewContext(source + "\nmatch", {self: {}});

function scene(kind, dx, dy) {
  const size = 300;
  const raster = () => new Uint8ClampedArray(size * size * 4);
  const photo = raster(), roads = raster(), water = raster();
  // Distinct winding shores and streets in local pixel space.
  const shore = (x, y) => Math.sin(x/8 + Math.cos(y/14)) + Math.cos(y/11 + Math.sin(x/9)) > 0.42;
  const road = (x, y) => Math.abs(Math.sin(x/9 + Math.cos(y/12)) + Math.cos(y/7 + Math.sin(x/17))) < 0.13;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const i = (y * size + x) * 4;
    if (kind === "roads" && road(x, y)) roads[i + 3] = 255;
    if (kind === "water" && shore(x, y)) water[i + 3] = 255;
    const visible = kind === "water" ? shore(x-dx, y-dy) : road(x-dx, y-dy);
    photo.fill(visible ? 180 : 215, i, i + 3);
    photo[i + 3] = 255;
  }
  return {photo, roads, water, size};
}

for (const kind of ["roads", "water"]) {
  test(kind + " recovers a displacement with the correct sign", () => {
    const fit = run(scene(kind, 6, -4));
    assert.ok(fit && fit.count >= 5);
    assert.ok(Math.hypot(fit.offset[0] + 6, fit.offset[1] - 4) < 0.8);
    assert.ok(Math.abs(1 - fit.scale) < 0.01);
    assert.equal(fit.coast, kind === "roads" ? 0 : fit.count);
  });
}

test("reject missing, blank and conflicting evidence", () => {
  assert.equal(run(scene("empty", 0, 0)), null);
  const a = scene("water", 3, -5);
  a.photo.fill(225);
  assert.equal(run(a), null);
  const b = scene("roads", 6, 7);
  const c = scene("roads", -8, -6);
  b.photo.set(c.photo.subarray(300 * 150 * 4), 300 * 150 * 4);
  assert.equal(run(b), null);
});
