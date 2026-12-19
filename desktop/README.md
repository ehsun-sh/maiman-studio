# Maiman Studio — desktop

The studio as a desktop application. It is the same page `maiman serve` gives a browser, in its
own window, talking to a session server the application starts for itself and stops when it
closes. Nothing in the engine or the page knows the difference: the desktop build is one more
client of the server, not a second interface to keep in step with the first.

## How it fits together

```
Electron (main.js)
  ├─ starts the session server  ── backend.js: `maiman serve --host 127.0.0.1 --port 0`
  │                                 and waits for the URL line it prints
  └─ opens a window on that URL ── the studio page, served by the server, unchanged
```

- **Port 0.** The operating system picks a free port, so the application never collides with a
  `maiman serve` already running in a terminal, or with a second copy of itself.
- **Loopback only.** The server binds `127.0.0.1`, exactly as `maiman serve` does by default.
- **One process, owned.** The server is the application's child: closing the window or quitting
  stops it. A second launch focuses the window that is already open.
- **The backend is frozen.** Installers carry the server built by PyInstaller
  ([maiman-backend.spec](maiman-backend.spec)), Python and NumPy included, so the person installing
  needs neither.
- **The page keeps its own menus and shortcuts.** On Windows and Linux the native menu bar is
  hidden until `Alt` is pressed, because the studio draws its own. The native menu carries only
  what the studio cannot do from inside a page — **File → Open Recent**, Quit, and on macOS cut,
  copy and paste — and claims none of the studio's shortcuts: Cmd+Z and Cmd+= − 0 are the
  canvas's undo and zoom.

## Files, recent files and quitting

```
page (index.html) ── window.maimanDesktop ── preload.js ── IPC ── main.js ── the filesystem
```

- **A narrow bridge.** [preload.js](preload.js) runs with `contextIsolation` and gives the page
  five calls: `save`, `open`, `openPath`, `recent` and `onOpenFile`. The page gets no filesystem of
  its own; `openPath` reads only `.maiman` files. In a browser the bridge is absent and the page
  uses the browser's file pickers, as it always has.
- **Save and Open are the operating system's dialogs.** Save writes back to the file the project
  came from; Save as asks.
- **Recent files** are kept in the app's user-data folder (`recent.json`, eight entries) and in the
  operating system's recent documents. **File → Open Recent** lists them, and so does the studio's
  Welcome panel, through the bridge.
- **`.maiman` files open in the app.** The installers register the extension (`fileAssociations`
  in [package.json](package.json)), so a double-click opens the file — in the running window if
  there is one. A path on the command line does the same.
- **The title follows the project**, `●` and all; on macOS the close button shows the dot too.
- **Quitting asks first.** Closing the window, `Cmd`/`Ctrl`+`Q` and the menu's Quit all ask the
  page's own `confirmQuit()`, the same question the browser asks before a tab with unsaved work
  closes. The server is stopped only once the window has agreed.

## Running it from a checkout

Needs Node 20+ and a Python that can import the engine.

The quickest way is the launcher in the repository root — double-click it:

| Platform | Launcher |
| :--- | :--- |
| Windows | `start-studio.bat` |
| macOS | `start-studio.command` |
| Linux | `start-studio.sh` |

The first run installs Electron into `desktop/node_modules`; after that it opens the window
directly. It checks for Node.js and NumPy first and says what to install if either is missing.
By hand, it is:

```bash
cd desktop
npm install
npm start
```

`npm start` runs the server from `../src` with `python3` (`python` on Windows); set
`MAIMAN_PYTHON` to use another interpreter, or `MAIMAN_BACKEND` to point at any executable that
behaves like `maiman serve`.

## Building an installer

PyInstaller cannot cross-compile, so each platform is built on that platform.

```bash
pip install .. pyinstaller        # the engine, and the tool that freezes it
npm run backend                   # → build/backend/maiman-backend/
node smoke.js build/backend/maiman-backend/maiman-backend   # serves the page, runs a link
npm ci && node smoke.js build/backend/maiman-backend/maiman-backend --window
                                  # opens ook_eye.maiman from the command line
npm run dist                      # → dist/
```

| Platform | Output |
| :--- | :--- |
| Windows | `maiman-studio-<version>-win-x64.exe` (installer) and a `.zip` |
| macOS | `maiman-studio-<version>-mac-<arch>.dmg` and a `.zip` |
| Linux | `maiman-studio-<version>-linux-x86_64.AppImage` and a `.deb` |

The [Desktop workflow](../.github/workflows/desktop.yml) does all of this on Windows, macOS and
Linux runners, on any pull request that touches the desktop build, on demand, and on every
published release — where it attaches the installers to the release.

`smoke.js --window` starts the app on `examples/maiman/ook_eye.maiman`, as a double-click would,
and checks that the window title names the file; on a Linux machine with no display run it under
`xvfb-run -a`. The workflow runs it on all three platforms before packaging.

`version` in `package.json` must match the engine's; `tests/test_packaging.py` checks it.

## Opening an unsigned build

The installers are not code-signed yet, so each operating system warns once:

- **Windows** — SmartScreen says it protected your PC. Click **More info**, then **Run anyway**.
- **macOS** — "cannot be opened because the developer cannot be verified". Right-click the app in
  Applications, choose **Open**, and confirm. On recent macOS versions, open **System Settings →
  Privacy & Security** and click **Open Anyway**.
- **Linux** — make the AppImage executable (`chmod +x maiman-studio-*.AppImage`) and run it.

Signing needs an Apple Developer ID and a Windows code-signing certificate; electron-builder picks
both up from `CSC_LINK` / `CSC_KEY_PASSWORD` (and `APPLE_ID` etc. for notarisation) once they
exist.
