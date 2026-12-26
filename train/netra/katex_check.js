// SPDX-License-Identifier: Apache-2.0
// Reads formulas, one JSON object a line: {"latex": "...", "display": true}. Writes for each a line
// {"ok": true} if KaTeX draws it, or {"ok": false, "error": "..."}. train/netra/katex.py starts it.
const katex = require("katex");
const readline = require("readline");
const lines = readline.createInterface({ input: process.stdin, terminal: false });
lines.on("line", (line) => {
  let answer;
  try {
    const { latex, display } = JSON.parse(line);
    katex.renderToString(latex, { displayMode: !!display, throwOnError: true, strict: "ignore", trust: false, maxExpand: 1000 });
    answer = { ok: true };
  } catch (e) {
    answer = { ok: false, error: String(e.message || e).slice(0, 200) };
  }
  process.stdout.write(JSON.stringify(answer) + "\n");
});
