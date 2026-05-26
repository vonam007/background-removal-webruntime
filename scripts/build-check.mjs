import { access, readFile } from "node:fs/promises";

const requiredFiles = [
  "public/index.html",
  "public/styles.css",
  "public/app.js"
];

await Promise.all(requiredFiles.map((file) => access(new URL(`../${file}`, import.meta.url))));

const app = await readFile(new URL("../public/app.js", import.meta.url), "utf8");
const index = await readFile(new URL("../public/index.html", import.meta.url), "utf8");
const expectedModels = [
  "studioludens/birefnet-lite-512",
  "OS-Software/InSPyReNet-SwinB-Plus-Ultra-ONNX",
  "custom"
];

for (const model of expectedModels) {
  if (!app.includes(model) && !index.includes(model)) {
    throw new Error(`Expected model option is missing: ${model}`);
  }
}

console.log("Build check passed.");
