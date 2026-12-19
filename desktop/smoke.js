// Start the frozen backend the way the application does, and run a link
// through it. A frozen build can import cleanly and still be missing the
// studio page or a component that is only ever reached by name; this catches
// both before the backend is wrapped into an installer nobody can debug.
//
//   node smoke.js build/backend/maiman-backend/maiman-backend[.exe]
//   node smoke.js build/backend/maiman-backend/maiman-backend[.exe] --window
//
// With --window (after `npm ci`, so Electron is installed) it also opens the
// application on a .maiman file given on the command line, as a double-click
// in the file manager does, and checks that the window title names the file:
// the page loaded, the bridge handed it the file, and the title followed.

const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");
const backend = require("./backend");

const PROJECT = path.join(__dirname, "..", "examples", "maiman", "ook_eye.maiman");

async function serverCheck() {
  const server = await backend.start({ packaged: false, resourcesPath: "", repoRoot: "" });
  try {
    const page = await fetch(server.url);
    const html = await page.text();
    if (page.status !== 200 || !html.includes("Maiman Studio")) {
      throw new Error(`the studio page came back ${page.status}`);
    }
    const project = fs.readFileSync(PROJECT);
    const run = await fetch(new URL("api/run", server.url), { method: "POST", body: project });
    const body = await run.text();
    if (run.status !== 200) throw new Error(`a run came back ${run.status}: ${body.slice(0, 500)}`);
    console.log(`ok: ${server.url} served the studio and ran ook_eye.maiman`);
  } finally {
    server.stop();
  }
}

function windowCheck() {
  // Under plain Node, require("electron") is the path of the Electron binary.
  const electron = require("electron");
  const want = `${path.basename(PROJECT)} \u2014 Maiman Studio`;
  return new Promise((resolve, reject) => {
    // Chromium refuses to run as root with its sandbox on; a container often
    // is root. The CI runners are not, so they keep the sandbox.
    const root = typeof process.getuid === "function" && process.getuid() === 0;
    const args = root ? ["--no-sandbox", __dirname, PROJECT] : [__dirname, PROJECT];
    const child = spawn(electron, args, {
      env: { ...process.env, MAIMAN_SMOKE: "1" },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let out = "";
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error(`no window title after 90 s\n${out.slice(-2000)}`));
    }, 90000);
    child.stdout.on("data", (chunk) => { out += chunk; });
    child.stderr.on("data", (chunk) => { out += chunk; });
    child.on("exit", () => {
      clearTimeout(timer);
      const line = out.split("\n").find((l) => l.startsWith("title: "));
      if (line && line.slice(7).trim() === want) {
        console.log(`ok: opened ${path.basename(PROJECT)} from the command line, window says "${want}"`);
        resolve();
      } else {
        reject(new Error(`expected the title "${want}", got ${line ? `"${line.slice(7)}"` : "none"}\n${out.slice(-2000)}`));
      }
    });
  });
}

async function main() {
  process.env.MAIMAN_BACKEND = path.resolve(process.argv[2]);
  await serverCheck();
  if (process.argv.includes("--window")) await windowCheck();
}

main().catch((error) => {
  console.error(error.message);
  if (error.log) console.error(error.log);
  process.exit(1);
});
