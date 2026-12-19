// Maiman Studio, desktop edition.
//
// One window, showing the same studio page `maiman serve` serves to a browser,
// from a session server this process starts and owns. Everything the page
// does -- running a link, sweeping, saving and opening project files -- goes
// through that server exactly as it does in a browser tab, so the two can
// never disagree about a number.

const fs = require("node:fs");
const path = require("node:path");
const { app, BrowserWindow, Menu, dialog, ipcMain, shell } = require("electron");
const backend = require("./backend");

let server = null;
let window = null;
// Set once the page has agreed to close (no unsaved changes, or the person
// said to discard them), so the second close is not asked about again.
let closing = false;
// A project to open as soon as the page is ready: from the command line, from
// "Open with", or from a double-click before the window existed.
let pending = projectArgument(process.argv);
// MAIMAN_SMOKE=1: open the project given on the command line, print the
// window title once it names that file, and quit. desktop/smoke.js uses it.
const smoke = process.env.MAIMAN_SMOKE === "1";

const PROJECT_FILTERS = [{ name: "Maiman project", extensions: ["maiman"] }];
const RECENT_LIMIT = 8;

// Two copies would each start a server and each own a window; the second
// launch focuses the first instead.
if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on("second-instance", (_event, argv) => {
    if (!window) return;
    if (window.isMinimized()) window.restore();
    window.focus();
    const file = projectArgument(argv);
    if (file) openInPage(file);
  });
  // macOS hands a double-clicked file over as an event, sometimes before the
  // application is ready; it is kept until the page can take it.
  app.on("open-file", (event, file) => {
    event.preventDefault();
    if (window && !window.webContents.isLoading()) openInPage(file);
    else pending = file;
  });
  app.whenReady().then(launch);
}

// The first argument that names an existing .maiman file.
function projectArgument(argv) {
  for (const arg of argv.slice(1)) {
    if (/\.maiman$/i.test(arg) && fs.existsSync(arg)) return path.resolve(arg);
  }
  return null;
}

// ---- Recent files -----------------------------------------------------------
// A short list in the user-data folder, shown as File > Open Recent on every
// platform and read by the page's Welcome panel through the bridge. The
// platform's own list (Dock, Jump List) is told too.

function recentPath() {
  return path.join(app.getPath("userData"), "recent.json");
}

function readRecent() {
  try {
    const list = JSON.parse(fs.readFileSync(recentPath(), "utf8"));
    return Array.isArray(list) ? list.filter((e) => e && typeof e.path === "string") : [];
  } catch {
    return [];
  }
}

function addRecent(file) {
  const entry = { name: path.basename(file).replace(/\.maiman$/i, ""), path: file, at: Date.now() };
  const list = [entry, ...readRecent().filter((e) => e.path !== file)].slice(0, RECENT_LIMIT);
  try {
    fs.mkdirSync(path.dirname(recentPath()), { recursive: true });
    fs.writeFileSync(recentPath(), JSON.stringify(list));
  } catch {
    // An unwritable profile loses the list, not the file.
  }
  app.addRecentDocument(file);
  Menu.setApplicationMenu(buildMenu());
}

function clearRecent() {
  try {
    fs.writeFileSync(recentPath(), "[]");
  } catch {
    // Nothing to clear, or nowhere to clear it.
  }
  app.clearRecentDocuments();
  Menu.setApplicationMenu(buildMenu());
}

function readProject(file) {
  const text = fs.readFileSync(file, "utf8");
  addRecent(file);
  return { name: path.basename(file), path: file, text };
}

function openInPage(file) {
  if (!window) {
    pending = file;
    return;
  }
  try {
    window.webContents.send("maiman:open-file", readProject(file));
  } catch (error) {
    dialog.showErrorBox("Could not open the project", `${file}\n\n${error.message}`);
  }
}

// ---- What the page asks for -------------------------------------------------

ipcMain.handle("maiman:save", async (_event, request) => {
  let file = request && request.path;
  if (!file) {
    const result = await dialog.showSaveDialog(window, {
      defaultPath: (request && request.name) || "untitled.maiman",
      filters: PROJECT_FILTERS,
    });
    if (result.canceled || !result.filePath) return null;
    file = result.filePath;
  }
  fs.writeFileSync(file, String(request.text), "utf8");
  addRecent(file);
  return { path: file, name: path.basename(file) };
});

ipcMain.handle("maiman:open", async () => {
  const result = await dialog.showOpenDialog(window, {
    properties: ["openFile"],
    filters: PROJECT_FILTERS,
  });
  if (result.canceled || !result.filePaths.length) return null;
  return readProject(result.filePaths[0]);
});

ipcMain.handle("maiman:open-path", async (_event, file) => {
  // Only project files, and only ones that exist: the page names a path from
  // the recent list, and this is not a general file reader.
  if (typeof file !== "string" || !/\.maiman$/i.test(file) || !fs.existsSync(file)) return null;
  return readProject(file);
});

ipcMain.handle("maiman:recent", () => readRecent());

async function launch() {
  Menu.setApplicationMenu(buildMenu());

  try {
    server = await backend.start({
      packaged: app.isPackaged,
      resourcesPath: process.resourcesPath,
      repoRoot: path.resolve(__dirname, ".."),
    });
  } catch (error) {
    const detail = [error.message, error.log].filter(Boolean).join("\n\n").slice(-4000);
    dialog.showErrorBox("Maiman Studio could not start its session server", detail);
    app.exit(1);
    return;
  }

  server.child.on("exit", (code, signal) => {
    if (app.isQuitting) return;
    dialog.showErrorBox(
      "The session server stopped",
      `It exited (${signal || `code ${code}`}). The studio cannot run anything without it, ` +
        `so the application will close.\n\n${server.log.join("").slice(-4000)}`,
    );
    app.exit(1);
  });

  createWindow(server.url);
}

function createWindow(url) {
  window = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 960,
    minHeight: 600,
    title: "Maiman Studio",
    show: false,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      preload: path.join(__dirname, "preload.js"),
    },
  });

  // The page's title carries the dirty marker (a dot before the name), and the
  // window's title is the page's. macOS also shows it in the close button.
  window.on("page-title-updated", (_event, title) => {
    if (process.platform === "darwin") window.setDocumentEdited(title.startsWith("\u25cf"));
    if (smoke && pendingTitle && title.includes(pendingTitle)) {
      console.log(`title: ${title}`);
      closing = true;
      app.quit();
    }
  });

  // Closing the window, Cmd/Ctrl+Q, or quitting from the Dock all come here.
  // The page asks about unsaved changes with the same confirm New and Open
  // use; only if it says yes does the window close.
  window.on("close", (event) => {
    if (closing) return;
    event.preventDefault();
    window.webContents
      .executeJavaScript("window.maimanStudio ? window.maimanStudio.confirmQuit() : true", true)
      .then((ok) => {
        if (!ok) return;
        closing = true;
        if (app.isQuittingRequested) app.quit();
        else window.close();
      })
      .catch(() => {
        closing = true;
        window.close();
      });
  });

  window.webContents.on("did-finish-load", () => {
    if (pending) {
      pendingTitle = path.basename(pending);
      const file = pending;
      pending = null;
      openInPage(file);
    }
  });

  // The page is the studio and nothing else. A link that leads anywhere other
  // than the session server opens in the person's own browser, where it
  // belongs, rather than replacing the application inside its own window.
  const origin = new URL(url).origin;
  window.webContents.setWindowOpenHandler(({ url: target }) => {
    if (target.startsWith("http:") || target.startsWith("https:")) {
      shell.openExternal(target);
    }
    return { action: "deny" };
  });
  window.webContents.on("will-navigate", (event, target) => {
    if (new URL(target).origin !== origin) {
      event.preventDefault();
      shell.openExternal(target);
    }
  });

  // Hidden, but Alt on its own shows it, so File > Open Recent is reachable on
  // every platform. Alt with another key (the inspector's fine step) does not.
  if (process.platform !== "darwin") {
    window.setAutoHideMenuBar(true);
    window.setMenuBarVisibility(false);
  }
  window.once("ready-to-show", () => window.show());
  window.on("closed", () => {
    window = null;
  });
  window.loadURL(url);
}

// The name the smoke run waits to see in the title.
let pendingTitle = null;

function buildMenu() {
  const mac = process.platform === "darwin";
  // The studio draws its own menu bar (File, Edit, Simulate, View, Help) and
  // owns its shortcuts, so this menu stays out of the way. Accelerators here
  // are taken before the page sees the key, which is why there are no Undo,
  // Redo or zoom items: Cmd/Ctrl+Z and Cmd/Ctrl+= -/0 are the studio's undo
  // and canvas zoom, and a menu that claimed them would break both.
  //
  // On macOS a menu bar is not optional, and without cut/copy/paste roles in
  // it Cmd+C and Cmd+V do nothing in any text field. Elsewhere the bar is
  // hidden until Alt is pressed (see createWindow).
  const help = {
    role: "help",
    submenu: [
      {
        label: "Maiman Studio on GitHub",
        click: () => shell.openExternal("https://github.com/ehsun-sh/maiman-studio"),
      },
      {
        label: "Report a problem",
        click: () =>
          shell.openExternal("https://github.com/ehsun-sh/maiman-studio/issues/new/choose"),
      },
    ],
  };
  const recent = readRecent();
  const file = {
    label: "File",
    submenu: [
      {
        label: "Open Recent",
        submenu: [
          ...recent.map((entry) => ({ label: entry.path, click: () => openInPage(entry.path) })),
          ...(recent.length ? [{ type: "separator" }] : []),
          { label: "Clear Menu", enabled: recent.length > 0, click: clearRecent },
        ],
      },
      // Cmd+Q is the app menu's on macOS; elsewhere it is here, and either way
      // it goes through the window's close, which asks about unsaved work.
      ...(mac ? [] : [{ type: "separator" }, { label: "Quit", accelerator: "CmdOrCtrl+Q", click: () => app.quit() }]),
    ],
  };
  return Menu.buildFromTemplate([
    ...(mac ? [{ role: "appMenu" }] : []),
    file,
    {
      label: "Edit",
      submenu: [{ role: "cut" }, { role: "copy" }, { role: "paste" }, { role: "selectAll" }],
    },
    {
      label: "View",
      submenu: [{ role: "reload" }, { role: "toggleDevTools" }, { role: "togglefullscreen" }],
    },
    ...(mac ? [{ role: "windowMenu" }] : []),
    help,
  ]);
}

// A quit first closes the window, which asks the page about unsaved work; the
// server is only stopped once the window has agreed and the quit goes ahead.
app.on("before-quit", (event) => {
  if (window && !closing) {
    event.preventDefault();
    app.isQuittingRequested = true;
    window.close();
    return;
  }
  app.isQuitting = true;
});

app.on("will-quit", () => {
  app.isQuitting = true;
  if (server) server.stop();
});

app.on("window-all-closed", () => {
  // The server belongs to the window. On macOS the convention is that an app
  // outlives its last window, but a studio with no window has nothing to
  // show and a server nobody can reach, so it quits everywhere.
  app.quit();
});

// Belt and braces: whatever ends this process, the server goes with it.
process.on("exit", () => {
  if (server) server.stop();
});
