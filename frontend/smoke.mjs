import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";
const base = process.env.BASE_URL || "http://127.0.0.1:8080";
const browser = await chromium.launch({
  channel: process.env.BROWSER_CHANNEL || "chrome",
  headless: true,
});
try {
  const page = await browser.newPage({
    viewport: { width: 1500, height: 1060 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("response", (r) => {
    if (r.status() >= 400) errors.push(r.url() + " " + r.status());
  });
  page.setDefaultTimeout(15000);
  await mkdir("../docs", { recursive: true });
  const shot = async (name) => {
    await page.waitForTimeout(1000);
    if (!process.env.SKIP_SCREENSHOTS)
      await page.screenshot({
        path: "../docs/" + name + ".png",
        fullPage: true,
      });
  };
  const click = async (name) =>
    page.getByText(name, { exact: true }).first().click();
  await page.goto(base);
  await page.getByText(/Preview · not logged/).waitFor();
  assert.equal(await page.locator("tbody tr").count(), 11);
  await shot("playground");
  await page.getByRole("button", { name: "Dark mode" }).click();
  await page.reload();
  await page.getByRole("button", { name: "Light mode" }).waitFor();
  await page.getByText(/Preview · not logged/).waitFor();
  await shot("dark");
  await page.getByRole("button", { name: "Light mode" }).click();
  const sort = page.getByLabel("Sort candidates");
  for (const [column, order] of [
    [3, "expected"],
    [2, "quality"],
  ]) {
    await sort.selectOption(order);
    const values = (
      await page.locator("tbody td:nth-child(" + column + ")").allTextContents()
    ).map((v) => Number(v.replace(/[$%]/g, "")));
    assert.ok(values.every(Number.isFinite));
    assert.deepEqual(
      values,
      [...values].sort((a, b) => (order === "expected" ? a - b : b - a)),
    );
  }
  await sort.selectOption("score");
  await click("Route prompt");
  await page.getByText("Logged decision").waitFor();
  console.log(
    "Actual recommendation:",
    await page.locator(".hero").innerText(),
  );
  await page.getByLabel("Cost cap").fill("0");
  await click("Route prompt");
  await page.getByText("ABSTENTION").waitFor();
  await page.getByLabel("Routing policy").selectOption("maximum");
  await click("Route prompt");
  await page.getByText("Unconstrained", { exact: true }).waitFor();
  await page.getByLabel("Routing policy").selectOption("saver");
  await click("New budget session");
  await click("Create session");
  await page
    .getByText("Create session", { exact: true })
    .waitFor({ state: "hidden" });
  await click("Route prompt");
  await page.getByText(/Session ·/).waitFor();
  await click("Overview");
  await page.getByText("Recent decisions", { exact: false }).waitFor();
  assert.equal(await page.locator("tbody tr").count(), 4);
  await shot("overview");
  await click("Request History");
  await page.getByLabel("Filter history").selectOption("skip");
  assert.equal(await page.locator("tbody tr").count(), 1);
  await click("Model Explorer");
  await page.locator("tbody tr").nth(10).waitFor();
  await click("Research Lab");
  await page.getByText(/Locked decisions/).waitFor();
  await shot("research");
  await click("Settings");
  await page.getByText("estimators.joblib").waitFor();
  await click("Playground");
  await page.getByText(/Preview · not logged/).waitFor();
  await page.setViewportSize({ width: 390, height: 844 });
  await shot("mobile");
  assert.ok(
    await page
      .locator(".candidates")
      .evaluate(
        (table) => table.scrollWidth <= table.parentElement.clientWidth,
      ),
  );
  await page.getByRole("button", { name: "Menu", exact: true }).click();
  await page.getByRole("link", { name: "Overview" }).click();
  await page.getByText("Recent decisions", { exact: false }).waitFor();
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
    true,
  );
  assert.deepEqual(errors, []);
  console.log("All six pages and three policies passed");
} finally {
  await browser.close();
}
