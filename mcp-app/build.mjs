#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const srcDir = path.join(__dirname, "src");
const distDir = path.join(__dirname, "dist");
fs.mkdirSync(distDir, { recursive: true });

// 1. Bundle Node ESM MCP Server into a single self-contained dist/server.mjs
await esbuild.build({
  entryPoints: [path.join(srcDir, "server.ts")],
  bundle: true,
  platform: "node",
  format: "esm",
  target: "node20",
  outfile: path.join(distDir, "server.mjs"),
  banner: {
    js: `import { createRequire as __csCreateRequire } from 'node:module'; const require = __csCreateRequire(import.meta.url);`,
  },
  sourcemap: false,
  minify: false,
});

// 2. Bundle browser MCP App UI (@modelcontextprotocol/ext-apps) and inline into single HTML file
const uiResult = await esbuild.build({
  entryPoints: [path.join(srcDir, "dashboard.ts")],
  bundle: true,
  platform: "browser",
  format: "iife",
  target: "es2022",
  write: false,
  minify: true,
});

const jsBundle = uiResult.outputFiles[0].text;
const template = fs.readFileSync(path.join(srcDir, "dashboard.template.html"), "utf8");
const finalHtml = template.replace("<!--__INLINE_SCRIPT__-->", () => `<script>\n${jsBundle}\n</script>`);
const outHtml = path.join(distDir, "dashboard.html");
fs.writeFileSync(outHtml, finalHtml, "utf8");

console.log(
  JSON.stringify(
    {
      status: "built",
      serverBytes: fs.statSync(path.join(distDir, "server.mjs")).size,
      dashboardBytes: fs.statSync(outHtml).size,
    },
    null,
    2,
  ),
);
