import { access, readFile } from "node:fs/promises";

const requiredFiles = [
  "public/index.html",
  "public/styles.css",
  "public/app.js"
];

await Promise.all(requiredFiles.map((file) => access(new URL(`../${file}`, import.meta.url))));

const app = await readFile(new URL("../public/app.js", import.meta.url), "utf8");
if (!app.includes("kn4666/bria-rmbg-2.0-web")) {
  throw new Error("Default RMBG-2.0 browser model preset is missing.");
}

console.log("Build check passed.");
