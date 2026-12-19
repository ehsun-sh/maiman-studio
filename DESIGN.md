# Design

The visual and interaction record for Maiman Studio's interface. It exists because
[`src/maiman/studio/index.html`](src/maiman/studio/index.html) is a *build*, and a build without a
written rationale is a set of numbers nobody can argue with later. Everything
here was decided against the audience and use scene in [PRODUCT.md](PRODUCT.md);
where a decision was made by measurement rather than judgement, the measurement
is given.

---

## 1. What the surface is

An **Operate** surface: a schematic editor, used to complete a task rather than
to be admired or read through. Scanability, consistency and the real usage scene
outrank expression. Brand lives in precise details, not in gestures.

The engineer is *iterating* — change a parameter, run, look at the constellation,
change it again — dozens of times an hour. Three consequences follow, and they
decide most of what is below:

1. **Density beats generosity.** Screen space spent on decoration is space not
   spent on the schematic or the plot.
2. **Recognition beats novelty.** The layout is the one this audience already
   knows from Blender, VS Code and EDA tools. Nothing is moved to be different.
3. **Nothing on screen may be invented.** Every number, every parameter, every
   port comes from a real engine run. See §7.

---

## 2. Two grounds

The interface ships **paper** and **graphite**, and defaults to paper.

A schematic is a document before it is a screen. Its plots leave the tool for
reports, theses and papers, where a screenshot off a black canvas is the wrong
artefact. Graphite is one click away for the night session beside a terminal.

Neither is a skin over the other:

| | paper | graphite |
| :--- | :--- | :--- |
| ground | `#e9edf3` bed under white panels | `#0b0e13` under `#11151c` panels |
| a block | white card on a grey bed | raised panel on a dark one |
| hover | adds **ink** (darker) | adds **light** |
| plot bed | `#ffffff` — a plot is on paper | `#080b10` |

The port hues are the identity and survive both, but their **values are
re-derived per ground rather than inverted** — on paper the spectrum darkens to
hold contrast against a light bed.

**Structure.** The bare `:root` block carries the complete paper palette. The
graphite tokens appear twice: once under
`@media (prefers-color-scheme: dark)` guarded as `:root:not([data-theme="light"])`,
and once under `:root[data-theme="dark"]` so an explicit choice wins in both
directions. No colour is ever defined *only* inside a media or `[data-theme]`
block — that is the classic unreadable-page bug, and it is checked rather than
assumed (§8).

---

## 3. The spectral port identity

**Every port colour is a wavelength, not a preference.** A wire's colour tells
you what travels down it.

| port type | paper | graphite |
| :--- | :--- | :--- |
| optical (C-band) | `#0a8279` | `#22d3c5` |
| electrical | `#a35f00` | `#f0a030` |
| binary | `#5a6474` | `#7c86a0` |
| symbol | `#6539cc` | `#9b7cf6` |
| metric | `#bc2668` | `#e85d9b` |

This is the one place the interface is allowed to be memorable, and it earns its
place by being *information*: a typed-port system that refuses invalid wiring at
edit time is meaningless if the types are invisible.

The shown project is chosen so that **all five types appear on the canvas at
once**. That is why it is a coherent link rather than an on-off-keyed one: only
a coherent chain carries binary into symbols, symbols into two electrical
drives, an optical field, two photocurrents back, and symbols out again. It runs
over 80 km of real fibre, because a simulator whose demonstration link has no
fibre in it is showing the wrong thing.

Accent is `--optical`, because the tool is an optical simulator. Semantic colour
(`--good` / `--warn` / `--bad`) is kept separate from it and does not count as
the accent.

---

## 4. The ink ladder

Four layers, spaced so hierarchy comes from the **distance between them** rather
than from pushing the weakest below readability.

| token | paper | vs white | graphite | role |
| :--- | :--- | ---: | :--- | :--- |
| `--ink` | `#0f141c` | 18.5 | `#e6ecf5` | values, headings |
| `--ink-2` | `#333d4b` | 11.0 | `#a8b4c6` | labels, body |
| `--ink-3` | `#4c5666` | 7.4 | `#8e9bb0` | section titles, axes |
| `--ink-4` | `#5f6a79` | 5.5 | `#7a869b` | units, ranges, disabled |

The bottom rung is set by the **tinted grounds it actually lands on** — a unit
inside an input well, a disabled toolbar label — not by white, where it would
look too pale. Against the darkest surface it still clears 4.5:1.

---

## 5. Layout

Four regions, top to bottom:

```
menu bar            34px   File / Edit / Simulate / View / Help, ground switch, engine state
action toolbar      40px   Run, Stop, Sweep · select/pan/align · zoom · run context
body                1fr    palette 216px | node canvas 1fr | inspector 260px
results dock        292px  tabs + metric strip, plot + side readouts
status bar          24px   block and link counts, selection, sample count, precision
```

**Run sits leftmost in the toolbar**, where the eye lands first, because it is
the action taken dozens of times an hour.

**The dock is 292px** because the constellation's plot is square and therefore
sized by the dock's *height*, not its width. A shorter dock wastes the width it
has.

**The canvas viewBox is 1000 x 530**, seven columns of 138px at a node width of
116, three rows at y = 30 / 220 / 410. The seventh column arrived with the span
and its compensator; the alternative was to keep six and squeeze the spacing to
120, which leaves four pixels between adjacent blocks and reads as cramped.

The *height* is set by the region the SVG actually lands in, and that number is
worth measuring rather than estimating. At 1440px the canvas region is
**964 x 510 — an aspect of 1.89**. With `preserveAspectRatio="xMidYMid meet"`
any box wider than that is letterboxed top and bottom: the original 880 x 420
(2.10) wasted 50px, and widening to 1000 x 420 (2.38) wasted **105px** — it made
the fit worse, not better, which is the opposite of what a first pass here
claimed. Matching the box to 1.89 wastes none, and the rows spread into the
height they gained.

Both side panels fold away at any width (View → Palette, View → Inspector,
`ctrl+B` and `ctrl+shift+B`, or the chevron in each panel's outer corner), and
the canvas takes the room. Below 940px they start folded and open as overlays
over the canvas, with a shadow, which is what an earlier version of this
paragraph promised while a note on the canvas apologised for dropping them. The
note is gone because the promise is kept; see §8i.

---

## 6. Plots

Four plots, in two families, and which family a result belongs to is decided by
what one mark on it means rather than by what block produced it.

**Histograms.** Two of them, sharing one visual language because they mean the
same thing: **distance from the page is how many landed there**.

- **Eye diagram** — density ramp bed → cyan → far stop.
- **Constellation** — the same ramp; axes through the origin, because a
  constellation is read relative to zero and not to the corner of a box; ideal
  points marked with **crosses rather than filled dots**, so a cluster's own
  centre stays visible underneath and a bias offset reads instead of being
  covered by the marker meant to locate it.

**Curves.** Two of them, and they deliberately do *not* borrow the ramp. A point
on a curve is one measurement, not a count, and shading under it would promise a
density that is not there.

- **Sensitivity** — one curve per format, each labelled where it crosses the FEC
  threshold rather than in a legend box. The threshold is 1e-3, not Q = 6:
  nobody operates an error-free channel any more, they operate one a
  soft-decision code can close.
- **Spectrum** — wavelength across, ascending left to right because that is how
  an OSA is read; the engine's grid ascends in *frequency*, so the axis maps the
  array backwards rather than the trace being reversed. Up is dBm **per
  resolution bandwidth**, labelled in the analyser's own setting because the
  trace is measured in it: widen the resolution and the ASE floor climbs decibel
  for decibel while the channels, already narrower than either setting, do not
  move. A bare-dBm label would hide the one asymmetry the instrument exists to
  show. The vertical range is 80 dB below a decade above the peak, **fixed
  rather than fitted** to the trace's own minimum — the floor of an unamplified
  link is the encoder's floor and not a measurement, and letting it set the
  scale would plot two runs of the same link at different heights.

The ramp's mid stop is placed by **luminance**, at roughly the same fraction of
each ground's span, which is what keeps sparse outliers subordinate to the dense
regions on both.

One thing the spectrum pane does *not* draw is an OSNR of its own. The figure
beside the trace comes from an OSNR meter on the graph and is blank when there
is none: read off the displayed curve it would move with the resolution knob,
and it would not be the number anyone means by OSNR.

A canvas has no cascade, so the plots read the same tokens as everything else at
draw time and are redrawn when the ground changes. Nothing below the token block
names a colour.

---

## 7. Real data, always

The palette is generated from `manifests()` — the same call the real GUI will
make. The inspector shows true parameters, units, ranges and docstrings. The
constellation, eye and sweep are a real run, exported by
[`examples/python/export_ui_data.py`](examples/python/export_ui_data.py).

This is not a purity exercise. Building the mockup against real data has twice
found engine defects that the test suite missed:

- `eye_histogram` accepted any `time_bins` and rendered a 32-sample trace across
  96 columns as **vertical banding**. Time resolution is now capped at one
  column per sample.
- Placing an analyser after the differential decoder reported **EVM of exactly
  zero** however bad the link was, because that block emits decisions. The
  mockup now carries two analysers — soft measurement before the decoder, error
  count after — which is also how a bench does it.
- The sensitivity sweep's 256-QAM curve **never crossed the FEC threshold** in
  the swept range, so it was the one curve with no label — quietly contradicting
  the rule in section 6 that each is labelled where it crosses. The range now
  extends far enough that all four cross.

---

## 8. What is verified, and how

Not by looking at downscaled screenshots. Each publish is checked by
measurement, in **both grounds**:

- **Contrast** — every text node's computed colour against its resolved
  background; ~110 elements per dock tab. Target 4.5:1 (3:1 for large text).
  Current status: **zero failures**, both grounds, all four tabs.
- **Token completeness** — every `var(--…)` the stylesheet references must
  resolve from bare `:root` alone. Current: 34/34.
- **Theme-block drift** — the two graphite blocks are compared key by key.
- **Canvas repaint** — plot beds are sampled after switching, in both
  directions.
- **Geometry** — no SVG element may stray outside the viewBox; the viewBox
  aspect must match the canvas region's, or the difference is letterboxed away;
  no horizontal page overflow. (The Ports legend used to be checked against the
  blocks too; it lives in the status bar now and covers nothing — §8i.)
- **Screenshots** — `python docs/capture_screenshots.py` regenerates
  [`docs/images/`](docs/images/) in both grounds at the same 1440px the audits
  use, so what the README shows is what the current build renders rather than an
  older one. It refuses to run if the mockup's theme bootstrap has changed,
  because the failure mode otherwise is two paper captures, one of them labelled
  graphite.

Two findings worth keeping:

- A contrast audit run while the browser pane was not compositing reported a
  clean result that **meant nothing** — the page had laid out at its narrow
  breakpoint, where the palette and inspector are `display: none` and were never
  checked. It happened a second time on a freshly opened tab, which does not
  inherit the previous tab's emulated size. The audit now asserts
  `innerWidth === 1440` and throws otherwise, and reports how many nodes it
  inspected so a zero is readable as a pass rather than as silence.
- The design detector once ran degraded and returned `[]`. An empty result from
  a degraded tool is an undercount, not a pass.

---

## 8a. The menubar

For most of this project's life the bar read **File · Edit · Simulate · View ·
Help** and only the first of them opened anything. The other four were labels
over nothing — which is precisely the failure [PRODUCT.md](PRODUCT.md) names as
the thing a polished result must never be, sitting in the most-read strip of the
window. A user who had installed it went looking for *Save as* and found the gap.

All five open now, and **every row runs something**. That is held by a test
rather than by care: each `role="menuitem"` must be named by an `onMenu(...)`
call, so a row added without a handler fails CI naming itself.

### What is in them, and why those

| | |
| :--- | :--- |
| **File** | New, Open, Save, Save as, Recover autosaved project |
| **Edit** | Undo, Redo, Cut, Copy, Paste, Duplicate block, Duplicate with wires, Delete, Select all, Align |
| **Simulate** | Run, Stop, Parameter sweep |
| **View** | four zooms, the panels and the port legend, the result panes, the two grounds |
| **Help** | Keyboard shortcuts, Documentation, Report an issue, About |

Two of those are new capability rather than a new way to reach an old one.
**Redo** did not exist — `undo()` popped a stack and the state came off it went
nowhere, so an undo was a one-way door. There is a `FUTURE` stack beside
`HISTORY` now, cleared by the next real edit, which is what every editor does
and the only consistent answer once the timeline branches. **Duplicate** is new
too, and deliberately does *not* copy the block's wires: which of them a copy
was meant to inherit is a guess, and a duplicate that silently joins the signal
path is worse than one that waits to be wired. That still holds for one block.
For a selected *group* the wires between its members are not a guess — both
ends are being copied — so **Duplicate with wires** (`ctrl+shift+D`) keeps
exactly those and no others, by the same rule as Copy (§8i).

### What was deliberately not in them, and is now

**Cut, copy and paste** were left out because they needed a clipboard model —
what a copied subgraph is, what happens to wires that leave the selection,
whether a paste into another project is allowed — and none existed. Three rows
that looked familiar and did nothing would have recreated exactly the problem
this section is about. The model exists now (§8i), so the rows do.

**Select all** waited for multiple selection (§8d) and **Zoom to fit** for a
measured content extent, which `fitContent()` became when lessons needed the
schematic framed beside them. Both are in now, for the same reason: there is
something real behind them.

### How it behaves

Like a desktop menubar, because §1 says recognition beats novelty and this
audience has one in their hands already: one menu open at a time, hovering the
bar while one is open moves to its neighbour without a second click, arrows walk
the rows, left and right move between menus, Escape closes and returns focus to
the button it came from.

**Rows that do not apply are disabled, not hidden.** A menu whose contents move
around is a menu you have to read every time, and an unavailable row still tells
you the action exists. Undo and Redo are greyed when their stacks are empty,
Stop when nothing is running, Zoom to 100% when the zoom is already there. The
state is computed *as the menu opens* — there is no second copy of "can this be
undone" kept in sync and able to fall out of step.

### The two things worth taking from the build

**One shortcut table.** `SHORTCUTS` is read by both the keydown handler and by
Help → Keyboard shortcuts, so the list a user reads is the list the page obeys.
A hand-written shortcut panel is a second copy, and a second copy eventually
promises a key that was renamed. `mod` renders as ctrl or cmd by platform and
matches either, because a Mac user pressing cmd+S and a Windows user pressing
ctrl+S are doing the same thing.

**About reports the engine, not the page.** The version comes from
`/api/health`, which grew a `version` field for it. The page is a file and the
engine is what is running; they are the same in a release and differ the moment
somebody runs a checkout of the studio against an installed engine, which is
exactly when knowing would matter. With no server behind the page it says so
rather than inventing a number.

One bug the build surfaced and fixed: the undo snapshot never carried the
**project name**. Nothing had changed it before — New does, so undoing a New
restored twenty-two blocks under the title `untitled.maiman`, which is a true
canvas under a false label. The name is part of the state now.

## 8b. Four things a real user found

The menubar shipped and somebody installed it and used it. All four of these came
back from that, and none of them would have come from reading the code.

**The status text slid under the control beside it.** Nothing in
`.menubar-right` was `flex: none`, so when the bar got tight every child shrank
equally, the text overflowed a box narrower than itself and the first letter of
"engine ready" went behind the theme button. Measured: the two halves of that bar
collide below **769px**. Exactly one thing is allowed to give now — the project
name, because a project can be called anything and an ellipsis says it was
shortened where an overlap says the page is broken.

**A run on a new link showed the old link's plots.** This is the serious one. The
constellation pane read `SESSION.plots.constellation || DATA.constellation` — the
reference histogram baked into the page. Before a run that is right and the dock
badge labels it "reference"; *after* one it is a result claimed for a link that
never produced it. A laser and a power meter ran and drew a 16-QAM cloud. The eye
had guarded against this since it was written and the spectrum too; the
constellation and the sensitivity plot had not. All four now share one
`drawNothing` empty state, and `File → New` repaints — clearing the data a canvas
reads does not clear the canvas.

**The canvas could not be moved.** A schematic larger than the window had parts
you could not reach. Dragging the bed now pans it and the grid carries
`cursor: grab` so that is visible before it is tried; middle-drag pans from
anywhere including over a block, which is the gesture this audience has from
Blender and every EDA tool. Pan and zoom are written into **one** transform, so
they cannot disagree, and `svgPoint` needed no change at all because
`getScreenCTM()` already accounted for whatever the element's transform was.
Panning leaves the selection alone; a press on the bed that never moved is still
a click and still clears it.

**About set its facts at body size**, so `maiman 0.2.0` read as a heading it is
not. They are a readout: 11px, monospaced on the value side, the size the status
bar uses for the same kind of thing.

What did *not* change: the Log keeps its lines across a `New`. It is a session
journal, every line is timestamped and the load writes one saying what happened,
so the history is legible rather than stale. That is a judgement rather than an
oversight, and it is written here so it can be argued with.

## 8c. The canvas got a viewport

Four more from the same user, and the first is the one that mattered.

**Blocks below the fold were not merely off-screen, they were gone.** An SVG
clips to its viewBox, and that box was fixed at `0 0 1000 530`. A block dragged
to y=900 was not drawn — and zooming *out*, which is the one gesture that means
"show me more", scaled the element down and revealed nothing, because the clip
is in canvas units and shrank with it.

So pan and zoom are the **viewBox** now, not a CSS transform on the element. The
box is the window rather than the page: there is nothing outside it to clip, the
canvas is as large as anyone needs, and zooming out genuinely shows more.
Measured: a block at y=900, invisible at 100 %, is on screen at 25 % where the
box is 4000 x 2120. `svgPoint` needed no change either time — `getScreenCTM()`
knew about the viewBox exactly as it knew about the transform.

**The wheel zooms**, because there is nothing to scroll to and every tool this
audience uses zooms. It keeps what is under the pointer under the pointer, and
does it by *measuring* — the same client point converted to canvas units before
and after, then the window shifted by the difference. Exact whatever
`preserveAspectRatio` is doing, where deriving it from the box dimensions is a
second place to get the letterboxing wrong. Steps are geometric (x1.12), so a
notch is the same proportion at 60 % as at 400 %.

**The view survives a refresh**, in `sessionStorage` beside the ground: per tab,
for as long as the tab lives. Restored values are range-checked rather than
trusted, because a NaN in a viewBox makes the whole canvas vanish and it is our
own value only until the page reloads with different code. `New` and opening a
file both reset it — a fresh document deserves a fresh window onto it, and an
empty canvas scrolled to where the last schematic was looks like one that failed
to clear.

**And the menubar collided again, on Edge only.** The earlier fix stopped the
status text being *squeezed*; it could not stop the two halves of the bar running
into each other in a window narrow enough, and Edge's sidebar makes a maximised
window narrower than Chrome's on the same screen. So the bar sheds, in order of
how little each part is missed: the component count, then the file name. What
never goes is whether the engine is up.

Both breakpoints are measured rather than picked — with everything shown the bar
needs **773px** and the halves touch below that; without the count it needs
**676**. They sit at 800 and 700, just above each, so nothing is dropped while
there is still room for it. The first pair of numbers written here were guesses
of 1180 and 1000, which hid the count on a 1100px window with 300px to spare;
that is what §8b's rule is for and it caught it within the hour.

## 8d. Selecting, aligning, and more than one of a thing

Three more from use, and the first two turned out to be one thing.

**The hand cursor was telling the truth, and that was the problem.** It sat on
the grid always, which said the bed could only be pushed around — and it could,
because a drag there had no other meaning. What was actually missing was
*selecting more than one block*, and the cursor was the symptom.

So the selection is a set. `selected` stays the one block the inspector shows —
a parameter form for four blocks at once is a different feature — and `selection`
is everything picked out, which Delete, a group drag and Align act on. They are
kept in step by three helpers rather than by hand, because two variables that can
disagree eventually do. Shift or ctrl adds and removes; a drag on the bed draws a
band; pressing a member of a group keeps the group so it can be dragged, and
collapses to that one block if the press turns out to be a click. A group delete
takes **one** snapshot, so undo reverses "I deleted those four" in one step.

With a drag on the bed now meaning *select*, the toolbar's two dead tool buttons
became real: Select and Pan, with the cursor naming the tool rather than the
surface. Space held is a momentary pan whatever the tool is, which is the gesture
every canvas shares — and it is released on window blur, or alt-tabbing away with
it down leaves the canvas stuck in pan mode with no key to let go of.

**Align was the third dead button.** Eight operations — six edges and two
distributes — each one snapshot. Two blocks or more, three for distributing,
because with two there is nothing between the ends to space out; the menu
disables what does not apply rather than letting it run and do nothing visible.

**And a pane showed one analyser when the graph had three.** `firstOfKind`
returned the first match and dropped the rest — and *which* one that was depended
on the order the engine happened to return its results in, so adding an unrelated
block could silently change which trace you were looking at. That is the same
family as §8b's bug: a plot that is not what it appears to be.

Every analyser of a kind is kept now, tiled two to a row, each captioned with the
block it came from, each with a checkbox above the plot. Tiles rather than one
overlaid plot: a spectrum would overlay well, but a constellation and an eye are
2-D histograms and two of them on one axis is mud. The caption is why tiling beats
a picker — with two spectra side by side, which is which has to be *on screen*,
not remembered. The bar is rendered from the run's own results every time the pane
draws, so a block added, renamed or deleted needs no bookkeeping; and a hidden
trace whose block has gone is forgotten, so it cannot silently hide a later block
that happens to share its name.

The side panel beside the spectrum follows the first ticked trace, and says which
by the caption on the tile. It used to be filled from inside the drawing code,
which with two traces meant the last one drawn won.

## 8e. What tiling got wrong, and two things that were hard to find

**Tiling was right for two of the three panes and wrong for the spectrum.**
Each tile fitted its wavelength range to its own data, so two analysers looking
at different channels came out as two plots whose axes did not match — which is
the opposite of what putting them side by side was for. Worse, a channel outside
a tile's fitted window was simply not on that plot.

Spectra share one pair of axes now and are told apart by colour, the way two
traces on an optical spectrum analyser are. The eye and the constellation stay
tiled, and that is not inconsistency: they are 2-D histograms, and two of those
on one set of axes is mud rather than a comparison. The rule is whether the
marks can overlap without destroying each other — lines can, density cannot.

The series colours are **the port hues, reused**. They are already derived from
wavelengths, already distinguishable, and already re-derived per ground rather
than inverted; a second five-colour set would be a second thing to check against
both backgrounds for no gain. On a spectrum plot there are no ports on screen
for them to be confused with.

**And the window can be typed in.** Fitting is right until two channels sit a
nanometre apart and the fit makes both of them a spike. While fitting, the boxes
show what the fit chose, so turning the tick off hands you the window you were
looking at rather than a stale one. A peak outside the window is *not* marked:
a marker pinned to the axis edge claims a reading that is not there.

**Two things were built and could not be found.** Align was an unlabelled
toolbar icon — findable once you know it is there, and not before — so Edit
carries `Align selected…` and the toolbar button has a caret, because a button
that opens a menu should not look like one that acts. And panning wanted the
right button as well as the middle one, which at the time cost only a context
menu this canvas had nothing to put in; the browser's menu is suppressed on the
canvas alone, since the palette, the inspector and the log are text and copying
from them is reasonable. The canvas has a menu of its own now, and the two share
the button by deciding on release — see §8i.

## 8f. Align on the toolbar, and a pane that outgrew its box

**Align is eight buttons now**, after the zoom group, as well as the named list
in `Edit`. The buttons are disabled until there is a selection to act on, which
is also how somebody finds out they need one — a control that greys out has
stated its precondition without anybody writing it down. Six want two blocks and
the two distributes want three; one predicate decides for both the buttons and
the menu, so they cannot come to disagree about it.

They follow the selection from inside `drawGraph`, which is the one function
every change to the selection already goes through. Wiring them at each place
the selection is touched would be eight call sites and one of them eventually
missed.

**And the plot panes had outgrown the dock.** `.plot-wrap` was a flex item in a
*row*, where it stretched to the container's height. Putting the trace bar above
it made it an item in a **column** — and a column flex item defaults to
`min-height: auto`, which refuses to shrink below its content. The content is a
canvas at `height: 100%`, which then resolves against the canvas's own attribute
height, so the wrap grew past the box holding it. Measured: **205px of plot
inside a 189px column**, on every pane at once.

`min-height: 0` is the fix, and the interesting part is that the same file had
it on `.plot-col` and on `.dock-body` already. It was missing exactly where the
element had only ever been a row item and had just become a column one — which
is the shape of this whole bug and the reason it arrived with a feature that
looked unrelated to layout.

## 8g. A box the engine will not read

`auto_span` arrived and left `center_wavelength` and `span` on screen doing
nothing. That is the same failure as a menu label with no menu behind it, in the
panel where it matters most — the inspector is where someone goes to change a
number, and offering one that is quietly ignored is worse than not offering it.

**The condition is declared in the model, not in the editor.** A `Param` takes
`applies_when="saturate"`, or `"!auto_span"` for one that applies when the flag
is *off*, and the manifest carries it. The interface asks; it never decides. The
alternative is a table beside the editor listing which parameter depends on
which flag — three files from the code that reads it, and stale the first time
anyone renames a flag. A test refuses a page that names both halves of a known
pair in its own code, so that table cannot quietly come back.

A condition that names nothing is refused **when the class is defined**, not
when somebody opens the panel. The obvious fallback for an unresolvable
condition is to assume the parameter applies, which is exactly the stale control
this removes.

Fifteen parameters across eight components turned out to be gated, and only two
of them were the ones that prompted this: the receivers' `load_resistance` and
`temperature` do nothing without `thermal_noise`, the driver's and sampler's
`roll_off` and `filter_span` do nothing without their shaping flags, and the
EDFA's `saturation_power` does nothing without `saturate` — which had been true
since saturation shipped.

**Greyed, not hidden, and with the reason.** A box that disappears takes the
knowledge that it exists with it; a box that is merely grey leaves you guessing
which switch owns it. The row says *no effect while auto_span is on* — the
switch and the state it is in, so the sentence names the thing to go and change.
Toggling a flag rebuilds the panel rather than patching it, because working out
which rows it owns at that point would be a second copy of a rule the manifest
already carries.

## 8h. Teaching on the canvas

A link that runs is half of what an example is for; the other half is someone
understanding *why* it does what it does. So a project can now carry two things
the engine never reads, both in the same `.maiman` document as the graph:

- **A lesson** (`notes`), opened in a panel on the left of the canvas whenever a
  project that has one is opened. Markdown, with formulas in TeX between dollar
  signs. `[[label]]` names a block, and clicking it selects that block and
  brings it into view, so the prose and the schematic point at each other.
- **Marks** (`annotations`): sticky notes, frames, ellipses and arrows, placed
  with four tools beside select and pan. Frames sit *under* the wires and are
  grabbed by their edge or label, never their middle, because they usually
  enclose blocks and the bed inside them still has to take a click and a
  rubber band. Notes and arrows sit over the blocks they point at.

Formulas are turned into MathML in the page and drawn by the browser. KaTeX or
MathJax would have been the first thing this file fetched from elsewhere, and
the page has to open off disk with no network; a test holds that line. The
converter is a subset of TeX, and a command it does not know is printed as
written, in the bad colour, rather than silently dropped.

Every paragraph in a lesson is `dir="auto"`, so a lesson written in Persian or
Arabic reads right to left without any setting.

The panel covers the left of the canvas, so opening a project with a lesson
frames the schematic in the part the panel leaves visible, never zooming past
100 %. It does not do this on a reload when the tab already has a view.

## 8i. Phase 1: the editor you can trust

Phase 1 of [the UX plan](docs/ux-plan.md). Nothing in it touches the engine; it
is the editor catching up with what a user of Blender, VS Code or an EDA tool
reaches for by reflex, and closing the ways work could be lost without a word.

### Unsaved work is marked, asked about, and kept

**One flag.** `dirty` is set by `markDirty()`, and `markDirty()` is called from
`snapshot()` — which every undoable edit takes before it changes anything — and
from `afterEdit()`. The plan asked for `afterEdit()` alone, on the belief that
every edit flows through it; reading the code said otherwise. A drag, an align,
every annotation change and the lesson editor take a snapshot and never reach
`afterEdit()`. So the hook went where the edits actually pass, which is the same
argument as §8f's align buttons: one place every change already goes through
beats thirty call sites and the one that forgets. Three edits take one snapshot
for many changes — typing in a note or the lesson, a parameter (which takes no
snapshot at all), and a drag whose last position is what matters — and they call
`markDirty()` themselves.

The title bar and the tab both wear a `●` while it is set. **Undoing back to
the saved state leaves it set.** Knowing that two states are the same file means
comparing whole documents on every undo to save one dot; undo and redo simply
mark the document changed.

Closing the tab while dirty asks, through `beforeunload` with no text of our own
(browsers ignore it). New, an example, a file and a recovery ask with a native
`confirm()` — not a modal of our own, which would be a second dialog system for
one question. New used to argue it never needed to ask because it can be
undone; that is still true inside the tab, but undo does not survive closing it,
and the file on disk is what people reason about. With nothing unsaved, nothing
asks. A file is confirmed *after* it is chosen, not before the picker: a picker
opened from inside a dialog can lose the click that was allowed to open it.

**Autosave** writes the document to `localStorage["maiman-autosave"]` half a
second after the last edit, and at once on `pagehide`, so the last half-second
of typing is not what a closing tab loses. One slot, not one per project: it is a
net under the work in hand, not a second file system, and two tabs write the
same slot with the last one winning. An empty canvas is never written, because
it would overwrite a slot that may still hold something. A successful save
empties the slot.

On load, if the slot holds something other than what the page is about to show,
a bar across the top of the canvas says whose work it is and how old, with
Recover and Discard; either answers it for good, and **File → Recover autosaved
project** is the way back later. The comparison *includes* block positions,
which the plan had excluded: an afternoon spent arranging a schematic is work
(`currentDocument()` keeps positions for exactly that reason), and since the slot
is only written after an edit, a difference in layout alone is a difference
somebody made. A recovered project opens marked changed — it was never saved,
which is why it was in the slot.

### Save writes the file it came from

Where `window.showSaveFilePicker` exists — Chromium, Edge, and the desktop
build — Save as asks where, and the handle is kept; every Save after it writes
that file in place, and Open uses `showOpenFilePicker` so that opening, editing
and saving touches one file. **Feature-detected, never sniffed**: whether the
function is there is the whole question, and a user-agent string answers a
different one. Elsewhere, and whenever a write is refused, the file is
downloaded as it always was, and the log says which: `(written in place)` or
`(downloaded)`. New, an example and a recovery forget the handle; nothing is ever
posted to the server (rule 11 of the plan, §8a's reasons).

### The clipboard model

A copied piece of schematic is `{ "maiman-clipboard": 1, nodes, edges,
annotations, layout }`: the blocks picked out, **only the wires whose both ends
are among them**, and the marks picked out with them. A wire with one end
outside has nowhere to land in a paste, and keeping it would mean guessing
which block it was meant to reach. Duplicate with wires is the same rule, not a
second one.

A paste gives every block a free label (`labelFor`, the rule `freeLabel` always
used, with the taken set passed in so a dozen labels can be claimed before any
is in the project), re-points every wire at the new labels, and rewrites a
mark's `[[label]]` to name the copy. It is one undo step and selects what it
added. Successive pastes of one copy step 24 units down and right each time, so
the second is not hidden under the first; a paste from the canvas menu lands
where the menu was opened.

The copy is kept in the page and also written to the system clipboard as JSON,
so a paste into another tab or window of the studio works. Text without the
marker is not a schematic and does nothing to the canvas. **The keys arrive as
the browser's own `copy`, `cut` and `paste` events**, which carry the
clipboard's data with no permission prompt; a keydown handler would have had to
ask for clipboard access on the first paste in every browser. They are still
rows in `SHORTCUTS` — Help prints the one table — marked `native`, which the
dispatcher leaves to the browser. In a text field, or with text selected in the
log or the lesson, they are the browser's entirely. The menu rows have no such
event and use the async clipboard API, falling back to the page's own copy when
it is refused; the Paste row is therefore enabled by the page's own copy, and a
copy from another window is pasted with the keys.

**Select all** means everything on the canvas, marks included, so Copy, Delete
and a group drag take the frames and notes with the link they describe. Marks
picked out that way are a set beside the block selection; `selectedAnn` is
still the one mark the inspector edits.

### The canvas menu, and the button it shares with panning

Right-click, `shift+F10` or the menu key. One menu, four groups — block, wire,
mark, bed — and what is under the pointer decides which shows. Right-clicking
something not selected selects it first, since the menu acts on the selection.
Every row goes through `onMenu()`, so the menubar's test covers these too.
*Show its S-matrix spectrum* is **absent** rather than disabled on a block that
is not a photonic device: it could never be enabled there, so it is not an
action that is unavailable, it is not an action. Everything else that does not
apply is disabled, as in the menubar.

Right-*drag* still pans (§8e), and the two are told apart **on release**: the
press is identical either way. A right press that moved no more than **3 px**
opens the menu; one that moved further was a pan, and opens nothing. Measured in
a real browser by `tools/check_studio_editing.py`, in both grounds: a 3 px
wobble still opens the menu, a 40 px drag pans and does not. The middle button
keeps its 2 px threshold — it has no menu to protect.

### The keyboard reaches the canvas

`#graph` takes focus (a press on the canvas gives it; Tab reaches it), and the
blocks stopped being tab stops of their own, because Tab on the canvas now walks
the selection through the blocks in reading order — rows, then left to right —
and lets go past either end, so the keyboard can leave the canvas as well as
enter it. Arrows nudge the selection one unit, `shift` ten, with **one undo
step per burst**: the snapshot is taken on the first keydown and not again until
the key comes up. Enter puts the caret in the inspector's first field. All of it
is in `SHORTCUTS`, which grew a `when` that takes the event — a row whose `when`
says no is not matched at all — and `code`, so `shift+1` is the key cap and not
whatever character a layout puts on it. A run's end, and its failure, go through
`#canvas-hint`, which was already a polite live region. `<html lang="en">` is
declared.

### Panels, the legend, Run, and the metric strip

The side panels fold at any width (§5). Folding one never re-fits the canvas:
the view jumping under the hand is worse than a little more room. The wide
state is kept in `sessionStorage` beside the ground and the view; the narrow one
starts closed every time, because a narrow window is usually a passing
arrangement. A thin tab on the canvas edge brings a folded panel back, so the
way out is not only a menu row and a key.

The **port legend** moved from the canvas, where it sat over frames and toasts
(`ring.maiman` showed it worst), to the status bar, drawn from `PORT_TYPES`. That
list was missing `soft`, so a soft-decision wire was drawn in the binary slate
while the legend beside it promised amber; the graphite block that wins under an
explicit `data-theme="dark"` was missing `--soft` too. Both fixed, and a test
now holds every port type the engine has to a token on every ground.

**Run counts the inputs the engine will refuse** — the hollow ports, and an
empty graph — in a small badge, with each named in its tooltip; with nothing
selected the status bar says how many. Run is never disabled by it. The engine's
refusal is the authority, and a page that second-guessed it would one day refuse
a graph the engine would have run.

**The metric strip is built from the link.** Up to four cells, in priority: a
constellation analyser's EVM, SNR, BER and symbol errors; a BER analyser's Q, Q
dB, BER and bit errors; an OSNR meter's OSNR; the last power meter's power.
Before a run the same cells are drawn from the blocks present, each a dash, so a
link shows what it will measure; a link with no analyser has no EVM cell at all,
rather than a dash under a heading no block can fill. Which analyser a run is
read from is still `applyRun()`'s choice (§8b) — `metricStrip()` only lays the
cells out.

### A reference readout that outlived its curve

With no sweep in the session, the Sensitivity pane said *No sweep in this
session* beside `QPSK at 1e-3  −40 dBm` — a threshold from the bundled reference
curves, written once at load and never taken down. It follows the plot's rule
now: shown only while the reference project is open and has not been run, and
cleared by `clearReadouts()`, which a run, New and every load already call.

### Not done in this phase

- **3.7 and 3.8 still ship no project.** The plan asks for one each; the
  examples roadmap decided, with a reason, that they stay scripts — they are
  time-domain studies of the amplifier's inversion over milliseconds, and a
  link graph runs a window of nanoseconds. A project can show 3.8's steady-state
  endpoints (eight channels against one into a saturated EDFA) honestly; 3.7's
  inversion-dependent tilt it cannot. Decided after review: they stay scripts,
  as the roadmap says. 4.6 is now 4.6a and 4.6b.
- **Rubber-band selection still picks blocks only**, not marks; Select all is
  the way to take marks with a group.

## 8j. Phase 2: the inspector

Phase 2 of [the UX plan](docs/ux-plan.md): the panel where the fifty-edits-an-hour
loop happens. Numbered 8j for the same reason as 8i; §10 is taken.

### Groups are the engine's

`Param` and `BoolParam` take `group="Dispersion"`. The manifest carries it only
when it is set, so every ungrouped parameter keeps the exact shape it had and the
baked data for untouched components did not move. It is the `applies_when`
argument of §8g again: a fact about the model, declared where the model is, and a
test refuses a page script that names any group but one. That one is `Advanced`,
because it means something to the page: it is sorted last and starts folded. The
plan asked for groups in order of first appearance, which on the fibre put the
solver tolerances (declared early, beside the Kerr coefficient) between
Nonlinear and Polarization — folded, in the middle of the list. Advanced last is
what the name promises.

The fourteen components with more than eight parameters declare groups; a test
requires at least half of each list grouped and refuses a group of one, which is
a heading over a single box. The fibre's are Dispersion, Nonlinear,
Polarization, Four-wave mixing, and Advanced (split-step tolerances, the band
carry flags and the indices they need). Run results for `ook_link`, `qpsk_b2b`,
`dml_reach` and `otdr` were compared before and after, byte for byte, and are
identical.

A folded group with a changed value in it says so on its header —
*Advanced · 2 changed* — so an edit is never invisible. Open or closed is kept
per component type for the session, and a rebuild of the same block (toggling a
flag that gates other rows) keeps the panel's scroll position.

### A number is edited with the keyboard

The box stays `type="text"`, because `type="number"` refuses `1e-3` in some
locales and drops trailing zeros. Arrows step it, shift by ten, alt by a tenth;
the wheel steps only a box that has the focus, since over any box it would
hijack the panel's scrolling, which is the far commoner intent. The keys are rows
in `SHORTCUTS`, marked `inField`, and the keydown handler lets exactly those rows
through while a parameter box is focused — the rule that keeps ctrl+S from
saving mid-edit still holds for everything else. Enter commits (the browser
raises `change`) and moves to the next box; ctrl+Enter commits and runs.

**The step is derived, never declared**: `10^floor(log10|v|) / 10`, one unit in
the second significant digit. The plan's example of 1550 nm stepping by 10 does
not follow from its own formula — it gives 100 — and the formula was kept, with
alt for the fine step. It is applied below 1 too, rather than the plan's flat
0.01, which would have taken a 0.005 rad split-step tolerance to 0.015 in one
press. Values are clamped to the declared bounds and the clamp is said — the
field border flashes amber and the hint reads *length cannot go below 0 km* —
because a box that silently stops moving reads as a broken key. A typed value
outside the bounds is still marked rather than corrected, as before.

**A parameter edit is now undoable.** §8i recorded that a parameter edit took no
snapshot. It takes one now, before the value changes, and only when it does
change, so the change-then-blur pair is one step. A burst of arrow presses is
one snapshot, not twenty, which is what made this bearable.

### What changed, and the way back

A field off its default gets a 4 px dot in `--optical` before its name and a ↺
reset, titled with the default it restores, which goes through the same edit
path as typing and so is undoable. The reset keeps its slot when idle, so the box
beside it does not jump as a value crosses its default. The header counts the
changed fields.

**Run after each edit** is a tick row under Simulate, off by default and kept for
the session. A committed parameter edit schedules a run 300 ms later; edits in
that window are one run. A run in flight is never interrupted: the next waits for
it, and at most one waits, since two queued runs compute the same graph twice.
Structural edits never trigger it — a half-built graph is not worth running and
is usually one the engine would refuse. Run shows *auto* beside its label while
the mode is on, and off disk the row is disabled, since there is no engine to run.

### Less text, more said

A doc line that only repeats the box's name is dropped, and *range 0 … ∞* under
most quantities became *≥ 0* beside the unit. The doc strings themselves had a
content pass, in the engine: every float parameter on a fibre, amplifier,
source, receiver or modulator — 97 of them were missing one — now ends with a
typical value, citing G.652 where the value comes from it. A test holds the line.

The header has a *Docs ↗* link to the component's reference page (the URL
pattern `docs/nav.yml` declares, and a test checks that a page exists for every
component), and the label chip carries the class path as a tooltip. Ports, in
the inspector and on the canvas, carry a sentence from `PORT_DESCRIPTION`, one
per port type, kept beside `PORT_TYPES`.

### A sweep starts from the parameter

Every number has a ⇅ that opens the Sensitivity pane with the sweep of that
parameter of that block filled in: half to twice the current value over nine
steps, zero to ten steps for a value of zero, inside the declared bounds, with
the focus on *From* so the range is checked before it is run. The form moved out
of the 208 px side panel into a row across the top of the pane — the old ids are
kept, so the sweep request is unchanged — and the points are tabulated under the
plot, mean with min and max when there were repeats, with *Copy as CSV*.

### Several blocks, one form

§8d said a parameter form for four blocks at once was a different feature; this
is it. When the selection is two or more blocks of one type, the inspector shows
that type's form; a value they share is shown, one they disagree on reads
*mixed*, and an edit writes to all of them inside one snapshot. Different types
have no form in common, so the panel names what is selected and offers what any
selection can do: duplicate, delete, align. The link-wide rule for
`bits_per_symbol` still applies to each block edited.

### The palette

A row shows a tooltip after 400 ms: name, category, the class docstring's first
sentence (the manifest's new `summary`, the same words `help()` opens with) and
what its ports carry. A *Recent* section lists the last six types added in the
session and is absent until there is one. Search also matches category and
port-type words, so *soft* finds the soft-decision blocks.

### Checked

`tools/check_studio_inspector.py` starts a session server on a free port and
drives all of the above in both grounds, including that five quick steps with
Run after edit on start one run, and that a sweep started from ⇅ fills its table.

## 8k. Phase 3: results

Phase 3 of [the UX plan](docs/ux-plan.md): the dock turns from a viewer into an
instrument. Numbered 8k for the same reason as 8i and 8j.

### What the engine answers, and what the page draws

Four new questions go to the engine, never to the page: the closed-form BER a
format reaches (`maiman.analysis.theoretical_ber`, `POST /api/theory`), the
eye's opening (`eye_height` and `eye_width_ui` on `EyeMeasurement`, measured by
`eye_opening` at the best instant as `(μ1 − 3σ1) − (μ0 + 3σ0)` and the share of
the symbol where that gap is positive), a golden-section goal seek
(`maiman.goal_seek`, `POST /api/goal-seek`), and the project as a script
(`maiman.to_python`, `POST /api/export/python`, `maiman export-python`). The
sweep route takes `axes` for a surface and still takes `axis`.

The plan asked for the eye's width in picoseconds. It is in unit intervals, the
quantity the engine can state without the bit rate; the panel multiplies by the
symbol period, which is a change of unit and not a measurement.

The theory curve is evaluated at each sweep point's *measured* SNR or Q, from
the same analyser that reported the BER, rather than at the swept parameter.
That makes it available whatever was swept (launch power, a noise figure, a
fibre length) and puts it on the same x axis as the measurement without a
model of the link in between. For OOK it coincides with `ber_gaussian`, which
is computed from the same Q; against `ber_counted` it is the check that the
Gaussian assumption holds.

### History

Each run is kept as reduced data, as it arrived. Measured as JSON: the
flagship coherent link is 57 kB a run (1.1 MB for twenty), and the heaviest
example, the FBG strain gauge with its swept spectra, is 1.4 MB a run. So
History keeps twenty runs *or* 16 million characters, whichever is reached
first, dropping the oldest run that is neither pinned nor the one just made.

Restore is one undo snapshot and leaves the view alone: putting a run back is
not opening a file. Its badge, *history — run 7*, is styled with the live and
stale ones, because it is the same question: where did these numbers come from.

A pinned run is compared with whatever is on screen unless that is the pinned
run itself; ±0 everywhere is noise. A difference smaller than the figure is
printed to is ±0 for the same reason (29.99 dB against 29.99 dB is not a
change because the doubles differ). Sweeps and S-matrix spectra are not runs
and are not kept: they are recomputed from the form in front of them.

### Lines overlay, densities tile

§8e again. A pinned spectrum or scope trace goes *under* the live ones, dashed in
`--ink-4`, and is named *pinned · osa* in the trace bar without a checkbox. A
pinned eye or constellation is a second tile beside the live one, through the
same `drawTiles` path, so the two are never drawn into one histogram.

### One drawing code, three surfaces

SVG and PNG export call the pane's own draw function with another context:
`sizeCanvas` hands out an export target while one is set. The SVG writer
implements exactly the subset of `CanvasRenderingContext2D` the plots use,
carrying coordinates through the current transform and keeping a rotated label's
transform as an attribute; a test lists every `ctx.` member the draw functions
touch and fails on one the writer lacks. Exports are on paper unless asked: the
ground is switched and restored inside one task, so nothing is painted between.

### Readouts are samples

A hover reading, a marker and the ←/→ step are all indices into the samples the
engine sent; nothing is interpolated, so a marker's reading can be found in the
exported CSV. They are drawn on a canvas laid over the plot, so moving the
pointer never redraws a 4096-point trace. A heatmap reads the cell under the
pointer.

### A heatmap is not a density

The two-axis sweep's colour runs from `--ink-4` to `--optical`, on a log scale
when the values span more than two decades. The eye's ramp means "how many
landed here"; a heatmap cell is a measured figure, and reusing the ramp would
say the wrong thing about it. The best cell is ringed, best meaning lowest for
error rates, error counts and EVM and highest for everything else.

### The dock

`--dock-h` is set by the grip (160 px to 70 % of the window, kept per tab) and
nothing else. Maximised, the dock takes the editing row too; one pane either
way. A `ResizeObserver` on the dock body redraws the open plot once a frame,
whatever changed its size.

### Checked

`tools/check_studio_results.py` starts a session server and drives History,
Pin, Diff, Restore and its undo, every export, the dock, a marker, the eye
panel, the theory request, a surface and a goal seek with its undo.

## 8l. Phase 4: first run and polish

Phase 4 of [the UX plan](docs/ux-plan.md): a first visit that knows what to do,
blocks recognisable at a glance, lessons that act, subcircuits, and a desktop
build that behaves like a desktop application. Numbered 8l for the same reason
as 8i to 8k (the plan asked for "§12").

### The first visit, and the ones after it

A first visit in a browser session opens the Welcome panel over an empty canvas
(Start, Recent, Examples by phase); a reload in the same session is a return
visit and puts the autosaved project back without asking, marked changed. A new
session still *offers* the autosave (§8i): a new session is where a stale slot
is most likely, and opening it unasked would bury the panel. *Show at start*
off restores the old behaviour, the flagship on load. The browser checks and
`docs/capture_screenshots.py` turn the panel off, because both are about the
flagship.

The example thumbnails are drawn by the exporter (`thumbnail()` in
`examples/python/export_ui_data.py`) as one path of boxes and one path of wires
per port kind, in token colours and whole numbers in a 128 × 72 box. The largest,
the 400ZR DWDM link, is 1263 bytes; the test's ceiling is 2 kB. The flagship is
not a template file, so the page draws its card with a JavaScript copy of the
same function; a test holds the two to byte-identical output on three templates.

The tour's closing card reads the power meter's `power_dbm` from the run, so the
"−16.00 dBm" in it is the engine's; the arithmetic beside it (80 km × 0.2 dB/km)
is the fibre's own parameters, read back. A test runs the three-block graph
through `run_project` and the page's `tourClosing()` on the result.

### Cards: glyphs, two-line names, level of detail

One 16-unit stroke glyph per category, 14 and one for Subcircuit, in the
category's port hue, shared by the card and the palette row. A name longer than
14 characters wraps to two lines at a space and the card grows from 52 to 64;
`portPos` spreads the ports over the card's own height. Beyond two lines the
second is cut with an ellipsis and the tooltip has the name, as before.

The plan asked for 70 % and 45 %. Measured at 1440 × 900, an example opens beside
its lesson at 58 to 65 %, where the 10 px captions are 6 px on screen and still
read; at 70 % every example would have opened without them. At 50 % they are
5 px and only texture. So the caption goes below 55 % and the glyph below 35 %,
where the 11.5 px titles stop holding and are drawn larger.

### Wires

Hovering or selecting a block or a wire draws its wires at 2.5 and the rest at
40 %. Orthogonal routing (`View → Wires`, kept per browser) bends at the midpoint
with 6-unit rounded corners; a wire whose end is less than 12 units to the right
of its start loops under both cards instead, which is §9's backward wire. The
threshold is 12, not a card width: the flagship's tightest forward wires are
24 units long and jogged at a larger one. A later wire bridges an earlier
perpendicular segment with a 6-unit half circle. Curved wires get no bridges:
two curves cross obliquely and are told apart without one.

### Arrange

`Edit → Arrange by signal flow` ranks blocks Kahn's way (a feedback wire breaks
its cycle where it is found), orders each rank by the mean row of its feeders,
and squeezes empty rows out. One undo snapshot; frames move with the blocks they
enclose. The pitch is 160 × 80, not the grid's 138 × 190: 138 leaves 22 units
between cards, too little for a bend and a bridge, and 190 was for three
hand-laid rows of one link, where a layered layout makes many short ones.

### Lessons that act

`[[label.param=value]]`, `[[run]]` and `[[sweep:label.param=from..to]]` are
parsed by one function, `parseLessonAction`, which the renderer and the test
both use. A set goes through `applyParamEdit`, so it is one undo and marks the
field edited like any edit. The "Try this" sections of every phase 1 and 2
lesson are actions now; a test checks that every action in every lesson names a
block of its project, a parameter of that block, and a value of the
parameter's kind inside its range.

### Subcircuits

The engine flattens a `Subcircuit` when a project is loaded
(`maiman.flatten_subcircuits`), so nothing new runs and a grouped project
exports the flat script. The plan said to prefix inner labels with the
subcircuit's id. They are kept instead: labels seed the noise
(`ctx.rng(type, label)`), so a prefix would make grouping change the numbers,
and "grouping is a drawing change" is the property a test checks (grouped and
ungrouped `ook_eye` give equal results). The price is that labels must be unique
across the whole document, which the loader enforces and paste keeps
(`renameInside`).

Inner positions are kept in each inner node's `ui`, as the top level's are,
rather than a separate `layout`. Entering a subcircuit swaps the canvas's nodes,
wires, marks and undo history for the inside and keeps the outside in a stack
frame; leaving folds an edit inside into one undo step outside. Runs, sweeps and
saves always use the whole document, whatever level is showing.

### What's new, and the string table

`DATA.whatsNew` is the section of `docs/releases.md` for the version the page was
exported with, without the install line. It is shown once when the version the
server reports (or, off disk, the page's own) differs from the last one seen.

Every sentence the interface shows is in one `STRINGS` table (642 of them),
read through `t(key, vars)`; keys are English (`area.words`, the area being
where the string was first used), values English too, and nothing is
translated yet. A translation is a second table. The table sits first in the
script because tables built at load (the shortcuts, the port phrases) read it.

The markup keeps its English, so the page reads the same with the script off,
and names its string: `data-t` for an element's one text node (a shortcut hint
or an icon beside it is left alone), `data-t-html` for a sentence with inline
markup, `data-t-title`, `data-t-aria-label` and `data-t-placeholder` for those
attributes. `applyStrings()` puts the table over them on load. Counts go
through `counted(n, noun)`, which picks `count.block.one` or `count.block`, so a
language that inflects differently gets the whole phrase.

Not in the table, on purpose: log lines and the reference run's log, which are
facts a run states, like the engine's own messages (the plan allows both);
component, parameter and category names and their documentation, which are the
engine's data; and the lessons and example titles, which are content.

Three tests hold it. One lexes every string and template literal of the
script and fails on two words a person would read outside the table and those
exceptions. One checks every key the code asks for is defined. One checks
every markup text has a `data-t` and says what the table says. Checked by eye
too: with every value upper-cased, a walk through the welcome, an example, the
inspector, the canvas menu, every dock tab, the sweep form, the dialogs and the
tour leaves only lesson text, example titles and the engine's names in
lower case.

### Desktop

A `preload.js` with `contextIsolation` exposes five calls (`save`, `open`,
`openPath`, `recent`, `onOpenFile`) and no filesystem. `openPath` opens only
`.maiman` files. The recent list lives in the app's user data and in the OS
recent documents; the Welcome panel reads it through the bridge. Closing the
window or Quit asks the page's own `confirmQuit()`, so the question is the one
the browser asks. `smoke.js --window` opens `ook_eye.maiman` from the command
line and checks the window title; it runs in the desktop workflow, under Xvfb
on Linux.

### Checked

The three `tools/check_studio_*.py` scripts pass with the Welcome default; the
Welcome, tour, grouping, entering and leaving, ungroup, undo, duplicate, lesson
actions and reload were walked in Chromium against a session server, on both
grounds, with no script errors.

## 9. Decisions worth not re-litigating

- **Paper is the default**, and it is stamped before first paint so a dark host
  never flashes through. The stylesheet still answers `prefers-color-scheme` on
  its own for the no-script case.
- **A backward wire is the schematic wrapping**, not a mistake. It needs a
  *tighter* bezier control offset than a forward one; scaling the offset with
  the span throws the curve outside the canvas on exactly the wire that already
  travels furthest.
- **Node labels wrap to two lines, then truncate with the full name in a
  tooltip.** A fixed-width box that lets long names spill across neighbours is
  worse than one that clips (§8l).
- **Hover on paper adds ink, not light.** Lightening a hover on a white ground
  moves it towards invisible.

---

## 10. Not done

- **The block-count ceiling was wrong, and this is what replaced it.** This
  section used to say that "at ~20 blocks the node text stops being readable at
  this canvas size". That claim conflated two things and neither of them is a
  block count.

  Node text does not depend on how many blocks there are. It depends on the
  zoom, and the zoom is a control. What *can* force zooming out is the layout's
  **extent** against the viewport — and extent is set by the grid, not by
  occupancy. The canvas is a 138 x 190 pitch, seven columns by four rows, which
  is **28 slots**. The link went from eighteen blocks to twenty and the extent
  did not move at all: x from 30 to 858, y from 30 to 600, both times, because
  the new blocks went into slots that were already empty.

  So the honest constraint is: *keep the layout inside one screen at 100 %, and
  keep the wires followable.* Twenty blocks in twenty-eight slots does both.
  Thirty would not, and the number that matters then is rows, not blocks.

  What the old rule got right is that a schematic nobody can read is not a
  better demonstration. What it got wrong is where the limit comes from — and it
  cost a real capability, because soft-decision FEC was kept off this canvas
  partly on the strength of a number that was never measured.

- **Three links still get canvases of their own**, all openable from the File
  menu, and now for one reason rather than two: they cannot be *this* link. The
  eye comes from [`examples/maiman/ook_eye.maiman`](examples/maiman/ook_eye.maiman) — a
  coherent receiver has no eye. The spectrum comes from
  [`examples/maiman/wdm_osa.maiman`](examples/maiman/wdm_osa.maiman) — a single-carrier link
  has nothing for an OSA to show. Tests keep both off this canvas rather than
  trusting that nobody wires one on.

  [`examples/maiman/coherent_sdfec.maiman`](examples/maiman/coherent_sdfec.maiman) is the
  third, and it stays because it isolates the code from the carrier: it declares
  an ideal laser and no fiber, so what it measures is the decoder. The flagship
  now carries soft-decision FEC too, and measures something different — see
  below.

- **What carrying a block code costs this canvas, which is not nothing.** A
  staircase block is 16384 coded bits, so at four bits per symbol the window is
  quantised to 4096 symbols. The shipped project can no longer be run at 256 for
  a quick look; it refuses, and names a length that works. That is a real
  reduction in what the sequence-length control can be set to on the link people
  open first, and it is the honest price of the capability rather than an
  oversight. It is also not an implementation wart: a block code quantises a
  frame in hardware too, and nobody runs an OTN link at 256 symbols either.

- **The post-FEC number on this canvas is dominated by the window's edges, and
  says so.** The link filters circularly — the pulse shaping and the dispersion
  compensator both wrap — so the first and last few symbols carry a fold from
  the far end of the sequence. The analyser is allowed to discard them and does,
  through `ignore_edges`. **A decoder is not**: it has to decode every bit it is
  given. Measured on the shipped graph, all seven pre-FEC bit errors sat in the
  first 0.05 % and the last 0.07 % of the window, and the interior was clean.

  That is an artefact of simulating a finite window, not a property of the link —
  a real stream has no edges. It is left visible rather than hidden behind a
  larger window, because a post-FEC rate that quietly measures the simulation
  boundary is exactly the kind of number this project exists not to print.

- No motion beyond the run pulse and the control transitions.
- Progress on a long run is **done**, and done the way this section said it
  would have to be: a real fraction from the engine rather than an animation
  that only signals nothing has crashed. The run streams, the bar in the menubar
  is drawn from components-behind-this-point plus the fraction *within* the one
  running, and the block whose name is on screen is the block currently working.
  A 16-second span reports 268 times on the way and lands on exactly 1.0. What
  it is not is a *time* estimate: a run has no estimate before it starts, and
  the honest quantity is how much of the work is behind it.
- Stop aborts the response, not the run. Block-mode execution has no safe place
  to stop halfway — killing a component mid-array leaves the server holding a
  torn result — so the engine finishes and its answer is discarded. The log says
  that in those words rather than implying a cancellation that did not happen,
  and the engine dot stays green, because stopping is not failing.
- The running, failed and stale states are now real, because the page calls the
  engine. A run in flight dims the canvas and swaps Run for Stop; a failure
  turns the engine dot red, names the kind of failure from the status the
  server chose (400 unreadable, 422 readable but unrunnable, 413 too large) and
  opens the log with the engine's own message in it; a graph edited since the
  last run marks the results dock stale rather than leaving numbers on screen
  that answer a question no longer being asked.
- The empty state exists now that the canvas can be emptied. It names the next
  action rather than describing the situation: someone looking at a blank canvas
  has already worked out that it is blank, and what they need is where to start
  and that ctrl+Z brings back what they just deleted.
- A refused connection is answered on the canvas, in one line at the bottom,
  rather than in the log. The log is for what a run did; this answers something
  the hand is still doing, and by the time you have looked at a panel to find it
  the gesture is over.
