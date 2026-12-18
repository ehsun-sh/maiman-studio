---
title: "The studio"
description: "The schematic editor: build a link by dragging blocks and wires, run it, sweep it, save it."
---

# The studio

A working schematic editor, served by the engine it drives: build a link by dragging blocks and
wires, press Run, sweep a parameter, save the project. Every number on the screen comes from the
engine.

```
maiman serve
```

then open `http://127.0.0.1:8765/`. The interface is a file inside the package, so installing the
engine installs it: there is nothing to build and no checkout to be standing in. From a checkout,
`python -m maiman.server` is the same command by another name.

![The Maiman Studio schematic editor on its graphite ground](images/studio-graphite.png)

## The canvas draws the document

The blocks, the wires and the parameter values are not written into the page. They are read from
the same `.maiman` document the server accepts, and Run posts that object straight back. So the
picture on the canvas, the values in the inspector and the graph the engine executes are one
description instead of three kept in agreement by hand.

## Editing

- **Add a block** by dragging it from the palette, or clicking it there.
- **Wire it** by dragging from an output port to an input port.
- **Move** by dragging; select several and align them from the toolbar or the menu.
- **Remove** a selected block or wire with `Delete`, and take it back with `Ctrl`+`Z`.
- **Edit parameters** in the inspector; see [The inspector](#the-inspector) below.
- **Select all** with `Ctrl`+`A`, then **copy, cut and paste** with `Ctrl`+`C`, `Ctrl`+`X` and
  `Ctrl`+`V`. A copy takes the selected blocks, only the wires between them, and any notes and
  frames selected with them; a paste gives every block a fresh label. It works between tabs and
  windows of the studio, through the system clipboard. `Ctrl`+`D` duplicates one block without its
  wires; `Ctrl`+`Shift`+`D` duplicates a selection *with* the wires inside it.
- **Right-click** a block, a wire, a note or the empty canvas for what applies to it: run, copy,
  disconnect every wire, sweep one of its parameters, show a photonic block's S-matrix spectrum,
  open its documentation, paste here, add a block here. `Shift`+`F10` or the menu key opens it for
  whatever is selected. A right-*drag* still pans.
- **From the keyboard**: click the canvas (or Tab to it), then the arrows nudge the selection one
  unit and `Shift`+arrows ten; Tab walks the blocks in reading order; Enter jumps to the first
  parameter. `Shift`+`1`, the toolbar's fit button or a double-click on the empty canvas frames
  everything.
- **Fold the side panels** with `Ctrl`+`B` (palette) and `Ctrl`+`Shift`+`B` (inspector), or the
  chevron in each panel's corner. Below 940 px they start folded and open over the canvas.

**Run** carries a small count of the inputs the engine will refuse — every hollow port — with each
one named in its tooltip. Run still runs: the engine's answer is the one that counts.

The strip of numbers beside the results tabs is built from what the link measures: EVM and SNR for
a coherent link with a constellation analyser, Q and BER for a direct-detection one with a BER
analyser, OSNR and received power where there are meters. Before a run it shows the same headings
with dashes, so you can see what the link will report.

A connection is refused *while it is being dragged*, not when Run is pressed, and the refusal says
why: `binary cannot drive optical`, `fib.in already has a source`, `a block cannot feed itself`.
An input with nothing feeding it is drawn hollow, because the engine will refuse to run the graph
and showing which port is the problem beats reporting it afterwards.

Every wire colour is a signal type, not a preference (optical C-band cyan, electrical amber,
binary slate, symbol violet, metric magenta), so a glance at a link says what travels down it. A
typed-port system that refuses invalid wiring is worth nothing if the types are invisible.

### The inspector

- **Groups.** A long parameter list is filed under headings — the fibre's are Dispersion,
  Nonlinear, Polarization, Four-wave mixing and Advanced — with the everyday parameters above them.
  Click a heading to fold it. *Advanced* starts folded; a folded heading counts the changed values
  inside it (*Advanced · 2 changed*), so an edit is never hidden. The panel remembers which headings
  you folded until the tab is closed.
- **Numbers from the keyboard.** In a box, `↑`/`↓` step the value, `Shift` by ten steps, `Alt` by
  a tenth. The step is one unit in the second significant digit: 80 km steps by 1, 0.2 dB/km by
  0.01. The mouse wheel steps a box that has the focus. Steps stop at the parameter's bounds and say
  so. `Enter` commits and moves to the next box; `Ctrl`+`Enter` commits and runs. Every edit can be
  taken back with `Ctrl`+`Z`, and a run of arrow presses is one undo step.
- **What changed.** A value off its default gets a dot before its name and a ↺ that puts the
  default back; the header counts the changed fields. A box that has no effect under the current
  settings is greyed out with the reason (*no effect while thermal_noise is off*).
- **Run after each edit** (Simulate menu, off by default) starts a run 300 ms after each parameter
  edit, folding quick edits into one run and never interrupting one in progress. Run shows *auto*
  while it is on. Adding or wiring blocks does not trigger it.
- **Sweep from the box.** The ⇅ beside a number opens the Sensitivity pane with a sweep of that
  parameter set up, from half to twice its value in nine steps; check the range and press Run sweep.
- **Several blocks at once.** Select blocks of one type and the inspector edits them together: a
  value they share is shown, one they disagree on reads *mixed*, and an edit sets all of them as one
  undo step. Blocks of different types get Duplicate, Delete and Align.
- **Docs ↗** in the header opens the component's reference page; hovering a port says what it
  carries.
- **The palette** explains a block before you add it: hover a row for its description and ports.
  The blocks you added last are listed under *Recent*, and search matches categories and port types
  too, so `soft` finds the soft-decision blocks.

## Lessons and notes

Every project the Examples menu opens comes with a lesson in a panel on the left of the canvas:
what the link is for, the formulas behind each stage, and what to try next. A block named in the
lesson is a link: click it and the block is selected on the canvas. The toolbar's note, frame and
arrow tools put your own explanations on the canvas, and **Notes → Edit** writes a lesson of your
own; both are saved in the `.maiman` file and never change what the engine runs. See
[Project files](projects.md#the-format).

## Runs

Press Run and the page posts its graph to the engine and draws what comes back: the constellation,
the measurements, the block captions, and a log in which every line is a fact from the response.
Change a parameter and run again, and the numbers move because the physics moved: set the fibre to
200 km and the received power drops by exactly the 24 dB the extra loss costs.

**A run says how far along it is.** Not a spinner: the response streams, and the bar is drawn from
the fraction the engine has reported, the components behind it plus the fraction within the one
running. In a link with a long span one block is the entire run, so the split step reports after
every step and a 16-second span moves the bar 268 times. It is deliberately not a time estimate; a
run has no honest one.

**Stop aborts the response, not the run.** Block-mode execution has no safe place to stop halfway,
so the engine finishes and its answer is discarded, and the log says so in those words.

**Numbers say where they came from.** A badge in the results dock reads *live* when they came from
this session's last run, *stale — graph edited* when the graph has changed since, *history — run 7*
when a run has been put back from History, and *reference* when they came from the run baked into
the file. The page also opens straight off disk with nothing running, which is how it should be
read if you only want to look.

**Every run is kept.** The History tab lists this session's runs, newest first, each with its
metric strip: up to twenty, or fewer when the runs are large (a grating's spectra are a megabyte a
run). Each row has four buttons:

- **Pin** makes that run the one the live run is compared with. Spectra and scope traces from the
  pinned run are drawn under the live ones, dashed and grey, and named *pinned · osa* in the bar
  above the plot; an eye or a constellation gets a second tile beside the live one, because two
  densities on one axis cannot be read. Each figure in the metric strip shows its change beneath
  it, green when it moved the right way for that figure (lower EVM and BER, higher Q, SNR and
  OSNR). **View → Compare with pinned run** turns the comparison off without unpinning.
- **Restore** puts that run's project back on the canvas and its plots in the dock, without moving
  the view. It is one edit: ctrl+Z puts back what was there.
- **Diff** lists what changed between that run's project and the one open now, as
  `fib.length: 80 → 120 km`, blocks added and removed, and wires.
- **×** forgets it.

History lives in the tab and is not saved: a run is cheap to repeat, and the project file is what
is kept. **File → New** asks before clearing it.

**Plots can be read.** Hover a spectrum, scope trace, S-matrix or sweep for a crosshair and the
reading at the nearest sample, in the axes' units. Click to drop a marker (two at most; the panel
shows both and the difference between them), and with the plot focused ←/→ move the latest one a
sample at a time. Shift+wheel zooms the x axis about the pointer; a double-click puts it back. A
reading is always a sample the engine sent, never a value between two, so it can be found in the
exported data. The eye has four cursors instead, two instants and two levels, dragged where they
are wanted, with ΔT and ΔI beside them and the eye's height and width as the BER analyser measured
them (`eye_height`, `eye_width_ui`).

**The dock can be as large as the plot needs.** Drag its top edge (or focus the edge and use the
arrow keys); the height is kept for the tab. ⤢ or ctrl+shift+M gives the results the whole window
and Escape puts the canvas back.

## Sweeps

Pick a block and a parameter in the row across the top of the Sensitivity pane, give it a range,
and the curve appears under the form that made it, with its points in a table beneath (*Copy as
CSV* puts them on the clipboard). The ⇅ beside a number in the inspector fills the form for you.
Repeats draw the spread at each point, because one BER estimate at a marginal operating point is a
sample and not an answer. The plot opens on the metric that moved most, which is usually the one
the sweep was run to watch, and which stops it opening on an analyser downstream of the decoder
whose EVM is zero at every point.

The endpoint sends back numbers, not pictures: seven points of a coherent link is 6 kB. The server
runs four points at a time; see [Sweeps](sweeps.md) for why the answer does not depend on that.

**+ axis** adds a second parameter, and the sweep becomes a surface: every pair of values, drawn
as a heatmap with the best cell ringed and tabulated as a grid. The colour runs from grey to the
optical hue with the metric (on a log scale when it spans decades), and is not the density ramp the
eye uses, because a heatmap cell is a measurement and not a count. 256 cells at most.

**A BER curve can be read against theory.** When the plotted metric is a bit error rate and the
analyser that reported it also reported the SNR or Q it was measured at, *Theory, from the engine*
draws the closed form for the run's format (OOK from Q; PAM4, PAM8 and BPSK to 256-QAM from the
symbol SNR) at each point's measured operating point. The curve is the engine's
`theoretical_ber`, asked for over `POST /api/theory`; the page computes none of it.

**Simulate → Goal seek…** searches one parameter, between two values, for the value that maximises
a metric, minimises it, or reaches a target: a golden-section search on the engine, at most 24 runs,
to within one step of the parameter. The path it took is drawn on the sweep plot, the value found is
applied to the block, and ctrl+Z takes it back. From Python it is `maiman.goal_seek`.

## Export

Every plot pane has **Export ▾** beside it:

- **SVG** and **PNG (2×)** draw the plot with the same code that draws it on screen, on paper unless
  *Use current ground* is ticked, because a plot usually leaves for a report. **Copy PNG** puts the
  picture on the clipboard. The SVG's `<desc>` names the project, the block, when it ran and the
  engine version.
- **CSV** writes the trace with a header naming its units (`wavelength_nm`,
  `power_dbm_per_12.5GHz`); an eye or a constellation writes the histogram with its axes in the
  first row and column, and a two-axis sweep writes its grid.
- **JSON** writes the block's reduced result exactly as the engine sent it.

Files are named `<project>-<pane>-<block>-<yyyymmdd-hhmm>`. The ⧉ beside the metric strip copies the
figures as one tab-separated line, ready for a spreadsheet row.

**File → Export run results (JSON)** writes the whole of the last run with the project it came from,
the context and the engine version. **File → Export as Python…** shows the project as a script that
builds the same graph with the same parameters, runs it and prints every measurement, ready to copy
or download; `maiman export-python project.maiman` writes the same script from the command line.
It needs the session server, because the engine writes it.

## The spectrum dock

An Optical Spectrum Analyzer anywhere on the graph puts its trace in the dock: wavelength across,
dBm per resolution bandwidth up, the peak marked where it was found. The axis is labelled in the
analyser's own resolution because the trace *is*: widen the setting and the ASE floor lifts decibel
for decibel while the channels stay where they were. That asymmetry is why an OSNR figure is
meaningless without its bandwidth, and it is one parameter and one Run away from being seen.

The OSNR beside the trace comes from an OSNR meter on the graph, and is left empty when there is
none: a figure read off the displayed curve would move with the resolution knob.
`examples/maiman/wdm_osa.maiman` opens four channels on the 100 GHz grid through two amplified
spans.

## A block's own spectrum

Select a grating, a ring, a coupler or any other photonic block and its properties carry *Show its
S-matrix spectrum*: the S-matrix tab draws every entry of its scattering matrix across a window, as
power, phase or group delay, without a link run through it. The window starts where the device is
worth looking at (a grating's line, four of a ring's free spectral ranges) and can be moved
anywhere. The engine does the work: `POST /api/spectrum` builds the block from the same node a run
would and calls `spectrum()` on it, which a script can call just the same.

Group delay is a local derivative, `S(f + δ)` against `S(f)`, not a differenced unwrap of the
sampled phase, which turned a straight waveguide's 14 ps into −1 ps as soon as the grid was coarser
than its delay. Where an entry is 40 dB below its own peak its phase means nothing, and the plot
leaves a gap rather than drawing the spike.

## Open, save and examples

**File → Save** writes a `.maiman` file: the same document the canvas draws and the server runs,
with the block positions folded in. **File → Open** reads one back. Both go through the browser:
the file is chosen in your operating system's own picker and read locally, and nothing is posted.
A file that is not a project says so and leaves the canvas alone.

In Chrome, Edge and the desktop app, **Save as** asks where to put the file and every **Save**
after it writes to that same file; a project you opened is saved back to the file it came from. In
other browsers Save downloads the file, as it always has. The log says which happened:
`saved coherent_16qam.maiman (written in place)` or `(downloaded)`.

**Your work is not lost to a closed tab.** A `●` before the project name, in the title bar and the
browser tab, means it has changes that are not saved; closing the tab then asks first, and so do
New, an example and Open. Half a second after every edit the project is also kept in the
browser's storage, so after a crash or an accidental reload the canvas offers it back — *Recover*
or *Discard* — and **File → Recover autosaved project** reopens it later. Saving clears it.

The Examples menu opens complete projects, one submenu per phase of
[the examples roadmap](EXAMPLES_ROADMAP.md): first light, direct-detection links, amplified and
WDM links, and coherent links with the full DSP chain and soft-decision FEC. Each is a `.maiman`
file in `examples/maiman/`, written by a script in `examples/python/`.

## Paper and graphite

The editor ships two grounds and defaults to paper, because a schematic is a document before it is
a screen and its plots leave the tool for reports and papers. Graphite is one click away.

![The same editor on its paper ground](images/studio-paper.png)

## How it is built

The studio is one HTML file with no build step: an SVG canvas, no React Flow and no bundler, so it
still opens straight off disk with nothing installed. It talks to the
[session server](server.md), which is an ordinary client of the [Python API](api.md): nothing in
the interface knows any physics, and nothing in the engine knows the interface exists. See
[DESIGN.md](../DESIGN.md) for why it looks the way it does.
