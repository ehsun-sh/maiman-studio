// The bridge between the studio page and the desktop. Context isolation is on
// and the page has no Node: it reaches the file system only through these
// calls, each of which goes to a handler in main.js that shows the system's
// own dialog or reads a file the person chose.

const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("maimanDesktop", {
  // Save `{text, name, path}`: to `path` when the project already has one,
  // otherwise wherever the Save dialog says. Resolves to `{path, name}`, or
  // null when the dialog was cancelled.
  save: (request) => ipcRenderer.invoke("maiman:save", request),
  // The Open dialog. Resolves to `{name, path, text}`, or null.
  open: () => ipcRenderer.invoke("maiman:open"),
  // A file from the recent list, by path. Only `.maiman` files are read.
  openPath: (file) => ipcRenderer.invoke("maiman:open-path", file),
  // The recent-files list the native File menu shows, newest first.
  recent: () => ipcRenderer.invoke("maiman:recent"),
  // A file opened from outside the page: a double-click in the file manager,
  // "Open with", the command line, or the native Open Recent menu.
  onOpenFile: (callback) => {
    ipcRenderer.on("maiman:open-file", (_event, file) => callback(file));
  },
});
