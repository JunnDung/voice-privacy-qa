// Optional Windows Chromium integration, using only temporary synthetic audio.
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { spawn, spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { once } from "node:events";

const root = fileURLToPath(new URL("..", import.meta.url));
const [python, chromium] = process.argv.slice(2);
if (!python || !chromium || typeof WebSocket !== "function") {
  throw new Error("Usage: node tests/browser_review_smoke.mjs <Python> <Chrome/Edge>; Node >=22.");
}
const tempRoot = await mkdtemp(join(tmpdir(), "vpqa-browser-smoke-"));
const profile = join(tempRoot, "profile");
const demo = join(tempRoot, "synthetic");
const decisionPath = join(demo, "decisions.json");
let chrome;
let client;
function cli(...args) {
  const run = spawnSync(python, ["-B", join(root, "redact.py"), ...args], {
    encoding: "utf8", windowsHide: true, env: {...process.env, PYTHONUTF8: "1", PYTHONDONTWRITEBYTECODE: "1"},
  });
  if (run.status !== 0) throw new Error(run.stderr || run.error?.message || "Python exited");
}
async function poll(fn, what, timeout = 15000) {
  const until = Date.now() + timeout;
  while (Date.now() < until) {
    try { const value = await fn(); if (value) return value; } catch {}
    await new Promise(resolve => setTimeout(resolve, 70));
  }
  throw new Error("Timed out waiting for " + what);
}

try {
  cli("demo", demo);
  const sourcePath = join(demo, "synthetic_input.wav");
  const previewPath = join(demo, "synthetic_preview.wav");
  const uiPath = join(demo, "synthetic_review.html");
  const otherPath = join(demo, "wrong-source.wav");
  const source = await readFile(sourcePath);
  const wrong = Buffer.concat([source, Buffer.from([74, 85, 78, 75, 4, 0, 0, 0, 116, 101, 115, 116])]);
  wrong.writeUInt32LE(wrong.length - 8, 4);
  await writeFile(otherPath, wrong);

  chrome = spawn(chromium, [
    "--headless=new", "--remote-debugging-port=0", "--remote-debugging-address=127.0.0.1",
    "--user-data-dir=" + profile, "--no-first-run", "--no-default-browser-check",
    "--disable-background-networking", "--disable-component-update", "--disable-sync",
    "--disable-extensions", "--disable-gpu", "--no-proxy-server", "about:blank",
  ], { windowsHide: true, stdio: ["ignore", "ignore", "pipe"] });
  let browserLog = "";
  chrome.stderr.on("data", chunk => { browserLog += chunk.toString(); });
  chrome.on("error", err => { browserLog += String(err); });
  let portInfo;
  try {
    portInfo = await poll(() => readFile(join(profile, "DevToolsActivePort"), "utf8"), "local CDP port");
  } catch (err) {
    throw new Error(err.message + " " + browserLog.slice(-1000));
  }
  const [port, browserPath] = portInfo.trim().split(/\r?\n/);
  client = new WebSocket("ws://127.0.0.1:" + port + browserPath);
  await once(client, "open");
  let serial = 0;
  const pending = new Map();
  const browserErrors = [];
  client.addEventListener("message", ({data}) => {
    const reply = JSON.parse(data);
    if (reply.method === "Runtime.exceptionThrown") {
      browserErrors.push(reply.params.exceptionDetails.exception?.description || reply.params.exceptionDetails.text);
    }
    if (!pending.has(reply.id)) return;
    const request = pending.get(reply.id);
    pending.delete(reply.id);
    clearTimeout(request.timer);
    if (reply.error) request.reject(new Error(reply.error.message));
    else request.resolve(reply.result);
  });
  function request(method, params = {}, sessionId) {
    const id = ++serial;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { pending.delete(id); reject(new Error("CDP timed out: " + method)); }, 8000);
      pending.set(id, {resolve, reject, timer});
      client.send(JSON.stringify({id, method, params, sessionId}));
    });
  }
  const { targetId } = await request("Target.createTarget", {url: pathToFileURL(uiPath).href});
  const { sessionId } = await request("Target.attachToTarget", {targetId, flatten: true});
  const send = (method, params) => request(method, params, sessionId);
  await send("Runtime.enable", {});
  await send("DOM.enable", {});
  await request("Browser.setDownloadBehavior", {behavior: "allow", downloadPath: demo});

  async function evaluate(expression) {
    const result = await send("Runtime.evaluate", {expression, returnByValue: true, userGesture: true});
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
    return result.result.value;
  }
  const disabled = id => evaluate("document.getElementById(" + JSON.stringify(id) + ").disabled");
  const click = q => evaluate("document.querySelector(" + JSON.stringify(q) + ").click()");
  const match = (id, expected) => poll(() =>
    evaluate("document.getElementById(" + JSON.stringify(id) + ").textContent").then(s => s.includes(expected)), id + ": " + expected);
  async function chooseFile(id, path) {
    const { root: document } = await send("DOM.getDocument", {});
    const { nodeId } = await send("DOM.querySelector", {nodeId: document.nodeId, selector: "#" + id});
    await send("DOM.setFileInputFiles", {nodeId, files: [path]});
  }

  await poll(() => evaluate("document.readyState === 'complete' && !!document.querySelector('.choose-mask')"), "waveform reviewer");
  assert.equal(await disabled("approveCheck"), true, "no source files are verified");

  await chooseFile("origFile", otherPath);
  await match("origInfo", "Wrong WAV");
  assert.equal(await disabled("approveCheck"), true, "RIFF metadata change must keep approval shut");
  await chooseFile("origFile", sourcePath);
  await match("origInfo", "Verified WAV");
  assert.equal(await evaluate("activeBuffer() === null"), true, "missing Preview never plays the unredacted Original");
  await chooseFile("previewFile", previewPath);
  await match("previewInfo", "Verified WAV");
  assert.equal(await disabled("approveCheck"), true, "the detected region is still pending");

  await click(".choose-mask");
  assert.equal(await disabled("approveCheck"), false);
  await click("#approveCheck");
  assert.equal(await disabled("exportDecisionsBtn"), false);
  await click(".s-dec");
  assert.equal(await evaluate("document.getElementById('approveCheck').checked"), false);
  assert.equal(await disabled("exportDecisionsBtn"), true);
  await click("#undoBtn");
  assert.equal(await disabled("exportDecisionsBtn"), true, "undo also requires fresh approval");

  await click("#approveCheck");
  await click("#exportDecisionsBtn");
  const decisions = JSON.parse(await poll(() => readFile(decisionPath, "utf8"), "browser decisions download"));
  assert.equal(decisions.approved_by_human, true);
  assert.equal(decisions.decisions[0].decision, "mask");
  assert.match(decisions.approval_sha256, /^[a-f0-9]{64}$/);
  await chooseFile("importDecisionsFile", decisionPath);
  await match("importInfo", "fresh approval is required");
  assert.equal(await evaluate("document.getElementById('approveCheck').checked"), false);
  assert.equal(await disabled("exportDecisionsBtn"), true);

  const output = join(demo, "final.wav");
  const audit = join(demo, "audit.json");
  const report = join(demo, "synthetic_review.json");
  cli("finalize", sourcePath, output, "--review-report", report, "--decisions", decisionPath, "--report", audit);
  assert.deepEqual(await readFile(output), await readFile(previewPath), "unchanged reviewed preview and final must match exactly");
  assert.equal(JSON.parse(await readFile(audit, "utf8")).state, "human_reviewed");
  assert.deepEqual(await readFile(sourcePath), source);
  assert.deepEqual(browserErrors, []);
  console.log("PASS: Chromium file binding, no unredacted preview fallback, pending finding, edit/undo/import reapproval, browser download, CLI finalization and byte-identical synthetic WAV.");
  await request("Browser.close");
} finally {
  if (client?.readyState === WebSocket.OPEN) client.close();
  if (chrome && chrome.exitCode === null && !chrome.killed) chrome.kill();
  // Only remove the uniquely created temp directory for this smoke test.
  if (join(tempRoot, "..") === tmpdir() && tempRoot.startsWith(join(tmpdir(), "vpqa-browser-smoke-"))) {
    await rm(tempRoot, {recursive: true, force: true, maxRetries: 3, retryDelay: 100});
  }
}
