// Requires tests/compose.stream.yaml and local disposable data.
import { readFileSync } from "node:fs";
import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const secret = process.env.STREAM_SMOKE_PASSWORD;
const origin = secret ? "https://localhost:9446" : "http://127.0.0.1:18082";
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({
    ...(secret && {
      ignoreHTTPSErrors: true,
      httpCredentials: {
        username: "operator",
        password: readFileSync(secret, "utf8").trim(),
        origin,
      },
    }),
    permissions: ["clipboard-read", "clipboard-write"],
  });
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(origin);
  await page.getByText(/Preview · not logged/).waitFor();
  const click = (name) =>
    page.getByRole("button", { name, exact: true }).click();
  await click("Route & Generate");
  await page.getByText(/fixture\/mock:free/).waitFor();
  await page
    .locator(".answerBody")
    .getByText(/Stream started/)
    .waitFor();
  await page.getByRole("button", { name: "Stop" }).waitFor();
  await page.locator(".answerBody code.hljs").waitFor();
  await page.getByText(/Output tokens 9/).waitFor();
  await click("Copy");
  assert.match(
    await page.evaluate(() => navigator.clipboard.readText()),
    /print\(42\)/,
  );
  await click("Regenerate");
  await page.getByText(/fixture\/mock:free/).waitFor();
  await click("Stop");
  await page.getByText("Generation stopped.").waitFor();
  await page.getByLabel("Cost cap").fill("0");
  await click("Route & Generate");
  await page.getByText(/Router abstained/).waitFor();
  assert.equal(await page.locator(".answerBody").count(), 0);
  assert.deepEqual(errors, []);
  console.log(
    "Fixture streaming, highlighting, copy, regenerate, stop and abstention passed",
  );
} finally {
  await browser.close();
}
