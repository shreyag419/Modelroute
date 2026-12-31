// Run only against a fresh local Compose project with tests/compose.stream.yaml.
import assert from "node:assert/strict";
import { chromium } from "playwright-core";

const base = "https://localhost:9447";
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({ ignoreHTTPSErrors: true });
  page.setDefaultTimeout(20000);
  const errors = [];
  page.on("pageerror", (err) => errors.push(err.message));
  page.on("request", (req) => {
    if (req.headers()["x-workspace"]) errors.push("Workspace created");
  });
  const api = page.request;
  const quota = async (ip) =>
    (
      await (
        await api.get(base + "/api/generation", {
          headers: { "X-Route-Client": ip, "X-Forwarded-For": ip },
        })
      ).json()
    ).quota;
  if (process.argv.includes("--after-restart")) {
    assert.equal((await quota("198.51.100.1")).visitor_remaining, 0);
    const res = await api.post(base + "/api/generate", {
      data: { prompt: "Test persistence", policy: "maximum", consent: true },
    });
    const events = (await res.text())
      .trim()
      .split("\n")
      .map((x) => JSON.parse(x));
    assert.deepEqual(
      events.map((e) => e.type),
      ["route", "quota", "error"],
    );
    assert.equal(events[1].quota.global_remaining, 35);
    console.log("Persistent limits and recommendation-only API passed");
  } else {
    await page.goto(base);
    await page.getByText(/Preview · not logged/).waitFor();
    const button = page.getByRole("button", { name: "Route & Generate" });
    await button.waitFor();
    await page.getByText(/5 of 5 on this network/).waitFor();
    assert.equal(await page.getByText(/Set up AI answers/).count(), 0);
    assert.equal(
      await page.evaluate(() => localStorage.getItem("workspace")),
      null,
    );
    await page.getByLabel("Routing policy").selectOption("maximum");
    await button.click();
    await page.locator(".answerBody code.hljs").waitFor();
    await page.getByText(/4 of 5 on this network/).waitFor();
    for (let i = 1; i < 4; i++) {
      const ip = "192.0.2." + i;
      const res = await api.post(base + "/api/generate", {
        headers: { "X-Route-Client": ip, "X-Forwarded-For": ip },
        data: { prompt: "Test " + i, policy: "maximum", consent: true },
      });
      assert.equal(res.status(), 200);
      assert.match(await res.text(), /fixture\/mock:free/);
      assert.equal((await quota(ip)).visitor_remaining, 4 - i);
    }
    await page.reload();
    await page.getByText(/1 of 5 on this network/).waitFor();
    await page.getByLabel("Routing policy").selectOption("maximum");
    await button.click();
    await page.getByText(/Daily limit reached/).waitFor();
    await page.locator(".answerBody code.hljs").waitFor();
    await page.getByText(/Output tokens 9/).waitFor();
    await page.reload();
    await page.getByText(/Daily limit reached/).waitFor();
    assert.equal(await button.count(), 0);
    await page.getByLabel("Routing policy").selectOption("maximum");
    await page.getByRole("button", { name: "Compare models" }).click();
    await page.getByText("Unconstrained", { exact: true }).waitFor();
    assert.equal((await api.get(base + "/api/history")).status(), 403);
    assert.deepEqual(errors, []);
    console.log(
      "Public answers, identity, counters, visitor limit and comparison fallback passed",
    );
  }
} finally {
  await browser.close();
}
