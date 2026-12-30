#!/usr/bin/env node
/**
 * Builds the whole public site in _site/.
 *
 * site/ holds the front page. A section's pages go under the section's folder
 * name, so a new section adds one entry to PAGES and one to the front page.
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OUT = path.join(ROOT, "_site");
const TOKENSCOPE = path.join(ROOT, "compute-verification/tokenscope");

const PAGES = {
  "site/index.html": "index.html",
  "compute-verification/writeups/exact-rerun/index.html": "compute-verification/index.html",
  "compute-verification/writeups/december-review/index.html": "compute-verification/review/index.html",
  "compute-verification/chip-identity/index.html": "compute-verification/signing/index.html",
  "compute-verification/framework/evidence-map.html": "compute-verification/evidence-map/index.html",
  "probe-drift/writeup/index.html": "probe-drift/index.html",
  "monitorshift/writeup/index.html": "monitorshift/index.html",
};

fs.rmSync(OUT, { recursive: true, force: true });
for (const [input, output] of Object.entries(PAGES)) {
  fs.mkdirSync(path.dirname(path.join(OUT, output)), { recursive: true });
  fs.copyFileSync(path.join(ROOT, input), path.join(OUT, output));
}

execFileSync(process.execPath, [path.join(TOKENSCOPE, "scripts/build_pages.mjs")], { stdio: "inherit" });
fs.cpSync(path.join(TOKENSCOPE, "_site"), path.join(OUT, "compute-verification/tokenscope"), { recursive: true });

// GitHub Pages serves the files as they are when this file sits at the root.
fs.writeFileSync(path.join(OUT, ".nojekyll"), "");
