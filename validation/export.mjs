// Exercise the actual reviewer controls. The reference count is entered by
// this test, never by a human tester, and never passed to the predictor.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { chromium } from "playwright-core";

const work = resolve(process.argv[2]);
const rows = JSON.parse(await readFile(resolve(work, "cases.json"), "utf8"));
const browser = await chromium.launch({ executablePath: process.env.CHROME });
try {
  const page = await browser.newPage();
  const errors = [];
  page.setDefaultTimeout(5000);
  page.on("pageerror", e => errors.push(e.message));
  for (const {key, expected} of rows) {
    await page.goto(pathToFileURL(resolve(work, key + ".html")).href);
    assert(await page.locator("#save").isHidden());
    await page.locator("#show").click();
    assert(await page.locator("#reference").isHidden());
    for (const invalid of ["", "0", "-1", "1.5", "201"]) {
      await page.locator("#count").fill(invalid);
      assert(await page.locator("#export").isDisabled());
    }
    await page.locator("#count").fill(String(expected));
    const pending = page.waitForEvent("download");
    await page.locator("#export").click();
    const result = await pending;
    await result.saveAs(resolve(work, key + ".json"));
  }
  assert.deepEqual(errors, []);
  console.log(rows.length, "browser exports");
} finally {
  await browser.close();
}
