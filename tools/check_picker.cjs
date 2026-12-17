// Run through python -m tools.check_picker. Only the basemap is stubbed.
const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const path = require("node:path");
const { chromium } = require("playwright-core");

const [, , origin, root] = process.argv;
const maplibre = path.dirname(require.resolve("maplibre-gl"));
const fixture = name => path.join(root, name + ".png");

async function check(browser, width, height) {
  const mobile = width < 800;
  const context = await browser.newContext({
    viewport: { width, height }, isMobile: mobile, hasTouch: mobile,
  });
  const page = await context.newPage();
  page.setDefaultTimeout(10000);
  const errors = [], uploads = [], reads = [];
  const get = selector => page.locator(selector);
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", req => {
    if (req.url() === origin + "/api/runs") uploads.push(req.postDataBuffer());
    if (req.url().startsWith(origin + "/api/runs/")) reads.push(req.url());
  });
  await page.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.pathname.startsWith("/static/openfreemap-")) {
      return route.fulfill({ json: { version: 8, sources: {}, layers: [] } });
    }
    if (url.host === "unpkg.com" && /\/maplibre-gl\.(js|css)$/.test(url.pathname)) {
      return route.fulfill({ path: path.join(maplibre, path.basename(url.pathname)) });
    }
    return url.origin === origin ? route.continue() : route.abort();
  });

  async function build(name, target) {
    await get("#imageInput").setInputFiles(fixture(name));
    assert.equal(await get("#seedXInput").inputValue(), "");
    await get("#runButton").click();
    await get(target).waitFor();
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  }
  async function download() {
    const ready = page.waitForEvent("download");
    await get("#downloadLink").click();
    const file = await (await ready).path();
    return JSON.parse(await readFile(file, "utf8")).features[0];
  }

  try {
    await page.goto(origin);
    await build("two", "#proposalBar");
    assert.equal(await get("#proposalButtons [data-proposal]").count(), 2);
    assert.ok(await get("#downloadLink").isHidden());
    if (mobile) await get("#proposalLayer .proposal-pin").first().tap();
    else await page.keyboard.press("1");
    const first = await download();
    assert.equal(first.properties.selected_proposal, 1);
    await get("#switchProposal").click();
    assert.equal(await get("#proposalButtons [aria-pressed=true]").getAttribute("data-proposal"), "1");
    const choices = get("#proposalButtons [data-proposal]");
    if (mobile) {
      await choices.nth(1).tap();
    } else {
      await choices.first().focus();
      await page.keyboard.press("ArrowRight");
      assert.equal(await get("#proposalButtons :focus").getAttribute("data-proposal"), "2");
      assert.ok(await get("#downloadLink").isHidden());
      await page.keyboard.press("Enter");
    }
    const second = await download();
    assert.equal(second.properties.city, "Austin");
    assert.equal(second.properties.selected_proposal, 2);
    assert.notDeepEqual(first.geometry, second.geometry);
    assert.equal(uploads.length, 1);

    await get("#switchProposal").click();
    await get(".manual-pick").click();
    async function markLeftArea() {
      const image = get("#inputPreview");
      await image.scrollIntoViewIfNeeded();
      const { x, y } = await image.evaluate(element => {
        const box = element.getBoundingClientRect();
        const scale = Math.min(box.width / element.naturalWidth, box.height / element.naturalHeight);
        return { x: box.left + box.width / 2 - 235 * scale, y: box.top + box.height / 2 };
      });
      await page.mouse.click(x, y);
      assert.ok(await get("#seedXInput").inputValue());
    }
    await markLeftArea();
    if (mobile) await get("#switchProposal").tap();
    else await page.keyboard.press("Escape");
    await get("#proposalBar").waitFor();
    assert.equal(await get("#seedXInput").inputValue(), "");
    assert.equal(uploads.length, 1);
    await get(".manual-pick").click();
    await markLeftArea();
    await get("#runButton").click();
    assert.equal((await download()).properties.selected_proposal, undefined);
    await build("two", "#proposalBar"); // same file must reset the previous seed
    await build("one", "#downloadLink");
    assert.ok(await get("#proposalBar").isHidden());

    await get("#compareButton").click();
    await get("#compareFile").setInputFiles(fixture("two"));
    await get("#compareChoices").waitFor();
    assert.ok(await get("#changes").isHidden());
    const before = uploads.length;
    for (const area of [2, 1]) {
      if (area === 1) {
        await get("#compareSwitch").click();
        assert.equal(await get("#compareButtons [aria-pressed=true]").getAttribute("data-proposal"), "2");
      }
      await get("#compareButtons button").nth(area - 1).click();
      await get("#changes").waitFor();
      assert.match(await get("#afterName").textContent(), new RegExp("Area " + area));
    }
    assert.equal(uploads.length, before);
    await get("#studioClose").click();

    await build("blank", "#proposalBar");
    await get("#proposalButtons [data-proposal]").last().click();
    await get("#needsCityInput").fill("Ann Arbor, MI");
    const response = page.waitForResponse(r => r.url() === origin + "/api/runs");
    await get("#needsCityButton").click();
    assert.equal((await response).status(), 201);
    await get("#needsCityPanel").waitFor();
    assert.ok(await get("#downloadLink").isHidden());
    const body = uploads.at(-1).toString("latin1");
    assert.ok(body.includes("resume_id") && body.includes("image_sha256") && !body.includes("filename="));
    assert.ok(body.includes('name="proposal"\r\n\r\n2'));
    assert.equal(await get("#cityInput").inputValue(), "");
    assert.deepEqual(reads, [], "run updates, inline geometry and city prompts share the POST response");

    // Split every UTF-8 code point, SSE separator and JSON token into
    // individual bytes. Pings and an unfinished record are not events.
    const parser = await page.evaluate(async () => {
      const data = s => new ReadableStream({
        start(controller) {
          for (const value of new TextEncoder().encode(s)) controller.enqueue(Uint8Array.of(value));
          controller.close();
        },
      });
      const events = [];
      const stream = data(': ping\n\nevent: trace\r\ndata: {"city":"Łódź"}\r\n\r\nevent: update\ndata: {"status":"needs_city"}\n\n');
      const terminal = await readRunEvents(stream, null, (kind, event) => events.push([kind, event.city]));
      const cut = await readRunEvents(data('event: update\ndata: {"status":"complete"}'), null);
      const damaged = await readRunEvents(data('event: trace\ndata: {\n\n'), null);
      const aborted = new AbortController();
      aborted.abort();
      const cancelled = await readRunEvents(data(""), aborted.signal).catch(error => error.name);
      const callback = await readRunEvents(data("event: trace\ndata: {}\n\n"), null, () => {
        throw Error("Bad progress callback");
      }).catch(error => error.message);
      return [terminal.status, events, cut, damaged, cancelled, callback];
    });
    assert.deepEqual(parser, ["needs_city", [["trace", "Łódź"]], null, null, "AbortError", "Bad progress callback"]);

    const earlier = uploads.length;
    // Interrupt the response after the server has received the real file.
    // Browser request interception can omit file bytes on multipart uploads.
    await page.evaluate(() => {
      const send = window.fetch;
      window.fetch = async (url, options) => {
        const response = await send(url, options);
        if (url !== "/api/runs" || options.method !== "POST") return response;
        window.fetch = send;
        if (response.headers.get("Content-Type") !== "text/event-stream") throw Error("No upload stream");
        await response.body.cancel();
        return new Response('event: update\ndata: {"status":"running"}\n\n', {
          status: response.status, headers: response.headers,
        });
      };
    });
    await build("two", "#proposalBar");
    assert.ok(!uploads.at(-1).toString("latin1").includes("Ann Arbor"));
    await get("#proposalButtons [data-proposal]").last().click();
    assert.equal((await download()).properties.selected_proposal, 2);
    assert.equal(uploads.length, earlier + 1);
    assert.equal(reads.length, 1);
    assert.match(reads[0], /\/events$/);
    assert.deepEqual(errors, []);
    console.log("Picker, reselection, comparison and city retry passed at", width, height);
  } finally {
    await context.close();
  }
}

async function main() {
  const browser = await chromium.launch({ channel: "chrome", args: ["--enable-unsafe-swiftshader"] });
  try {
    await check(browser, 1360, 880);
    await check(browser, 320, 568);
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
