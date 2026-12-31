// Only targets isolated localhost stacks with locally issued test certificates.
import { chromium } from "playwright-core";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

const secret = process.env.SMOKE_PASSWORD_FILE;
const port = Number(process.env.SMOKE_PORT || (secret ? 9444 : 9443));
const origin = "https://localhost:" + port;
const browser = await chromium.launch({
  channel: process.env.BROWSER_CHANNEL || "chrome",
});
try {
  const page = await browser.newPage({
    ignoreHTTPSErrors: true,
    ...(secret && {
      httpCredentials: {
        username: "operator",
        password: readFileSync(secret, "utf8").trim(),
        origin,
      },
    }),
  });
  page.setDefaultTimeout(25000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (
      !secret &&
      (r.headers()["x-workspace"] ||
        /\/api\/(sessions|route|history|analytics|feedback)/.test(r.url()))
    )
      errors.push(r.url());
  });
  const api = page.request;
  const health = await api.get(origin + "/health", { maxRetries: 3 });
  assert.equal(health.headers()["x-content-type-options"], "nosniff");
  assert.equal((await health.json()).mode, secret ? "private" : "demo");
  const doc = await page.goto(origin + (secret ? "" : "#Settings"));
  assert.match(
    doc.headers()["content-security-policy"],
    /frame-ancestors 'none'/,
  );
  await page.getByText(/Preview · not logged/).waitFor();
  assert.equal(await page.locator("tbody tr").count(), 11);
  const policy = page.getByLabel("Routing policy");
  assert.equal(await policy.locator("option").count(), secret ? 3 : 2);
  await policy.selectOption("maximum");
  if (secret) {
    await page.getByText("Route prompt", { exact: true }).click();
    await page.getByText("Logged decision").waitFor();
    await page.locator("aside").getByText("Request History").click();
    await page.locator("tbody tr").first().waitFor();
    assert.equal((await api.get(origin + "/api/metrics")).status(), 200);
  } else {
    assert.equal(
      await page.evaluate(() => localStorage.getItem("workspace")),
      null,
    );
    await page.getByText("Compare models", { exact: true }).click();
    await page.getByText("Unconstrained", { exact: true }).waitFor();
    await page.locator("aside").getByText("Model Explorer").click();
    await page.locator("tbody tr").nth(10).waitFor();
    await page.locator("aside").getByText("Research Lab").click();
    await page.getByText(/Locked decisions/).waitFor();
    assert.equal((await api.get(origin + "/api/history")).status(), 403);
    assert.equal(
      (await api.post(origin + "/api/route", { data: {} })).status(),
      403,
    );
    let limited = false;
    for (let i = 1; i <= 15; i++) {
      const res = await api.post(origin + "/api/compare", {
        data: { prompt: "" },
        headers: { "X-Route-Client": "192.0.2." + i },
      });
      if (res.status() === 429) {
        assert.ok(res.headers()["retry-after"]);
        limited = true;
        break;
      }
      assert.equal(res.status(), 422);
    }
    assert.ok(limited, "Expected edge throttling");
  }
  assert.deepEqual(errors, []);
  console.log(
    secret
      ? "Private sign-in, route, history and metrics passed"
      : "Demo navigation, preview, isolation and throttling passed",
  );
} finally {
  await browser.close();
}
