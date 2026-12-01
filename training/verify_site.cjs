/**
 * Drive the real site in a headless browser and record what it predicts.
 *
 * This is the only way to check the deployed page end to end: it exercises the
 * actual canvas resize, the actual ONNX session and the actual UI, rather than
 * a Node-side reimplementation of them.
 *
 * usage: node verify_site.cjs <baseUrl> <imageListJson> <outJson>
 */

const fs = require("fs");
const { chromium } = require("playwright");

const [baseUrl, listPath, outPath] = process.argv.slice(2);

(async () => {
  const images = JSON.parse(fs.readFileSync(listPath, "utf8"));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 1200 } });

  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));

  await page.goto(`${baseUrl}/detector`, { waitUntil: "networkidle" });
  // First visit downloads and compiles the model; give it room.
  await page.waitForFunction(
    () => document.querySelector('[data-testid="model-status"]')?.textContent?.includes("browser"),
    null,
    { timeout: 180000 }
  );

  const results = {};
  for (const img of images) {
    await page.setInputFiles("input[type=file]", img.path);
    await page.click('button:has-text("Analyse")');
    await page
      .waitForSelector('[data-testid="verdict"]', { state: "detached", timeout: 2000 })
      .catch(() => {});
    await page.waitForSelector('[data-testid="verdict"]', { timeout: 60000 });

    results[img.name] = {
      truth: img.truth,
      label: (await page.textContent('[data-testid="verdict"]')).trim().toLowerCase(),
      confidence: (await page.textContent('[data-testid="confidence"]')).trim(),
    };
  }

  // The heatmap must actually be a rendered image, not a blank canvas.
  const heat = await page.getAttribute('img[alt="Grad-CAM heatmap"]', "src");
  const heatOk = Boolean(heat && heat.startsWith("data:image/png;base64,") && heat.length > 1000);

  fs.writeFileSync(outPath, JSON.stringify({ results, heatOk, errors }, null, 2));
  console.log(`checked ${Object.keys(results).length} images; heatmap=${heatOk}; errors=${errors.length}`);
  if (errors.length) console.log(errors.slice(0, 5).join("\n"));
  await browser.close();
})();
