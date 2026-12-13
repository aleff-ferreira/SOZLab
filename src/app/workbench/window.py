"""The SOZLab Workbench main window: one screen, five steps (Import → Define → Run → Inspect → Export).

Layout (all of it visible at 1366×768): inputs and run settings on the left rail, always in view; the 3D system and
the results in the middle; trust, run history and export on the right rail."""
from __future__ import annotations

import math
import os
from typing import Callable, List, Optional

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from app.workbench import icons
from app.workbench.panels_left import ImportCard, RunCard, ZoneCard
from app.workbench.panels_results import ResultsPanel
from app.workbench.panels_right import ExportPanel, HistoryPanel, TrustPanel
from app.workbench.session import STEPS, Session
from app.workbench.theme import Theme, set_prop
from app.workbench.widgets import Card, Chip, FlowLayout, Segmented, Stepper, ToastHost, make_label

Qt = QtCore.Qt

FILE_FILTER = ("Structure and trajectory files (*.gro *.pdb *.psf *.prmtop *.parm7 *.tpr *.top *.mol2 *.xyz *.xtc *.trr *.dcd *.nc *.ncdf "
               "*.crd *.mdcrd *.trj *.lammpstrj *.h5md);;SOZLab projects (*.json);;All files (*)")


def _t() -> Theme:
    return Theme.instance()


def _make_scene_widget(parent=None):
    """The 3D view; falls back to a plain message if the renderer cannot be created (never blocks the rest)."""
    try:
        from app.workbench.viewport3d import SceneView

        return SceneView(parent)
    except Exception as exc:  # pragma: no cover - defensive
        lab = make_label(f"The 3D view is unavailable ({exc}). Charts and results still work.", "muted", word_wrap=True)
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lab.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        lab.set_scene = lambda *_a, **_k: None  # type: ignore[attr-defined]
        lab.clear_scene = lambda: None  # type: ignore[attr-defined]
        lab.refresh_theme = lambda: None  # type: ignore[attr-defined]
        return lab


# ------------------------------------------------------------------------------------------------ run bar
class RunBar(QtWidgets.QFrame):
    """Sticky footer of the left rail: the Run button is always reachable, with the reason when it is not."""

    runClicked = QtCore.pyqtSignal()
    cancelClicked = QtCore.pyqtSignal()

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.setObjectName("RunBar")
        self.session = session
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(6)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        self.run_btn = QtWidgets.QPushButton("Run analysis")
        set_prop(self.run_btn, "variant", "go")
        self.run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_btn.setToolTip("Ctrl+R")
        self.run_btn.clicked.connect(self.runClicked)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        set_prop(self.cancel_btn, "variant", "danger")
        self.cancel_btn.setToolTip("Esc — keeps nothing from this run")
        self.cancel_btn.clicked.connect(self.cancelClicked)
        self.cancel_btn.hide()
        row.addWidget(self.run_btn, 1)
        row.addWidget(self.cancel_btn)
        v.addLayout(row)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        v.addWidget(self.progress)
        self.status = make_label("", "caption", word_wrap=True)
        v.addWidget(self.status)
        self.stale = Chip("Settings changed since the last run", "warn")
        self.stale.hide()
        v.addWidget(self.stale, 0, Qt.AlignmentFlag.AlignLeft)
        self.recovery_row = QtWidgets.QFrame()
        self.recovery_row.setObjectName("Plate")
        rl = QtWidgets.QVBoxLayout(self.recovery_row)
        rl.setContentsMargins(8, 6, 8, 6)
        rl.setSpacing(4)
        top_rec = QtWidgets.QHBoxLayout()
        top_rec.setSpacing(6)
        self.recovery_label = make_label("", "caption", word_wrap=True)
        top_rec.addWidget(self.recovery_label, 1)
        self.dismiss_recovery_btn = QtWidgets.QToolButton()
        set_prop(self.dismiss_recovery_btn, "variant", "ghost")
        self.dismiss_recovery_btn.setIcon(icons.icon("x", _t().t["ink3"], 14, 2.0))
        self.dismiss_recovery_btn.setToolTip("Dismiss recovery prompt")
        self.dismiss_recovery_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dismiss_recovery_btn.clicked.connect(self._dismiss_recovery)
        top_rec.addWidget(self.dismiss_recovery_btn, 0, Qt.AlignmentFlag.AlignTop)
        rl.addLayout(top_rec)
        rec_btns = QtWidgets.QWidget()
        rec_flow = FlowLayout(rec_btns, 0, 6, 4)
        self.restore_btn = QtWidgets.QPushButton("Restore previous complete run")
        set_prop(self.restore_btn, "variant", "ghost")
        self.restore_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.restore_btn.setToolTip("Discard the cancelled partial run and restore the last complete result")
        self.restore_btn.clicked.connect(self.session.restore_last_complete)
        self.keep_partial_btn = QtWidgets.QPushButton("Inspect partial")
        set_prop(self.keep_partial_btn, "variant", "ghost")
        self.keep_partial_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.keep_partial_btn.setToolTip("View the partial result from the cancelled run instead")
        self.keep_partial_btn.clicked.connect(self.session.keep_partial_result)
        rec_flow.addWidget(self.restore_btn)
        rec_flow.addWidget(self.keep_partial_btn)
        rl.addWidget(rec_btns)
        self.recovery_row.hide()
        v.addWidget(self.recovery_row)
        self._sticky = ""  # the outcome of the last run stays on screen until the user changes something
        self._recovery_dismissed = False
        for sig in (session.issuesChanged, session.stepsChanged, session.stateChanged):
            sig.connect(lambda *_: self.refresh())
        for sig in (session.zoneChanged, session.settingsChanged, session.summaryReady, session.inputsChanged):
            sig.connect(lambda *_: self._clear_sticky())
        session.runStarted.connect(self._on_started)
        session.runCancelling.connect(self._on_cancelling)
        session.runProgress.connect(self._on_progress)
        session.runLiveMetrics.connect(self._on_live_metrics)
        session.resultReady.connect(self._on_finished)
        session.runFailed.connect(self._on_failed)
        session.runCancelled.connect(self._on_cancelled)
        self.refresh()

    def _dismiss_recovery(self) -> None:
        self._recovery_dismissed = True
        self.refresh()

    def refresh(self) -> None:
        s = self.session
        running = s.running
        self.run_btn.setVisible(not running)
        self.cancel_btn.setVisible(running)
        self.progress.setVisible(running)
        if running and s.cancelling:
            self.cancel_btn.setEnabled(False)
            self.cancel_btn.setText("Cancelling…")
        else:
            self.cancel_btn.setEnabled(True)
            self.cancel_btn.setText("Cancel")
        can = s.can_run()
        self.run_btn.setEnabled(can)
        self.run_btn.setText("Run again" if s.result is not None else "Run analysis")
        self.run_btn.setIcon(icons.icon("play", "#06201C" if _t().is_dark else "#FFFFFF", 18, 2.2))
        errs = [i for i in s.issues() if i.level == "error"]
        if running:
            if s.cancelling:
                self.status.setText("Cancelling… waiting for current chunk to finish.")
        elif self._sticky:
            self.status.setText(self._sticky)
        elif s.summary is None:
            self.status.setText("Open a topology and trajectory to begin.")
        elif errs:
            self.status.setText("To run: " + errs[0].message)
        else:
            self.status.setText("Ready. Nothing is written to disk until you export.")
        self.run_btn.setToolTip("Ctrl+R" if can else (errs[0].message if errs else "Open a topology and trajectory first"))
        self.stale.setVisible(s.is_stale() and not running)
        self.dismiss_recovery_btn.setIcon(icons.icon("x", _t().t["ink3"], 14, 2.0))
        show_rec = bool(
            not running
            and not s.loading
            and not self._recovery_dismissed
            and s.partial_result is not None
            and s.last_complete_result is not None
        )
        if show_rec:
            if s.result is s.last_complete_result:
                self.recovery_label.setText("Mid-run cancel: previous complete run preserved.")
                self.restore_btn.hide()
                self.keep_partial_btn.show()
            else:
                self.recovery_label.setText("Viewing partial result from cancelled run.")
                self.restore_btn.show()
                self.keep_partial_btn.hide()
            self.recovery_row.show()
        else:
            self.recovery_row.hide()

    def _clear_sticky(self) -> None:
        self._sticky = ""
        self.refresh()

    def _on_started(self) -> None:
        self._sticky = ""
        self._recovery_dismissed = False
        self.cancel_btn.setEnabled(True)
        self.cancel_btn.setText("Cancel")
        self.progress.setRange(0, 0)
        self.status.setText("Starting…")
        self.refresh()

    def _on_cancelling(self) -> None:
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setText("Cancelling…")
        self.progress.setRange(0, 0)
        self.status.setText("Cancelling… waiting for current chunk to finish.")

    def _on_progress(self, cur: int, tot: int, msg: str) -> None:
        if self.session.cancelling:
            return
        if tot > 0:
            self.progress.setRange(0, tot)
            self.progress.setValue(cur)
        self.status.setText(msg)

    def _on_live_metrics(self, payload: object) -> None:
        if not self.session.running or self.session.cancelling or not isinstance(payload, dict):
            return
        done = int(payload.get("done", 0))
        total = int(payload.get("total", 0))
        rate = float(payload.get("rate_fps", 0.0))
        eta = payload.get("eta_s")
        mean_occ = float(payload.get("mean_occ", float("nan")))
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        parts = [f"{done:,} / {total:,} frames"]
        if rate > 0:
            parts.append(f"{rate:.0f} fps")
        if eta is not None and math.isfinite(float(eta)):
            parts.append(f"~{float(eta):.1f} s left")
        if math.isfinite(mean_occ):
            parts.append(f"mean n̄={mean_occ:.2f}")
        self.status.setText(" · ".join(parts))

    def _on_finished(self, result) -> None:
        self._recovery_dismissed = False
        self._sticky = "Done. Results are on the right; nothing is written until you export." if getattr(result, "complete", True) else "Cancelled: the results shown are partial and are marked as such."
        self.refresh()

    def _on_failed(self, msg: str) -> None:
        self._sticky = f"The run failed: {msg}"
        self.refresh()

    def _on_cancelled(self) -> None:
        self._recovery_dismissed = False
        self._sticky = (
            "Cancelled. Previous complete results preserved."
            if self.session.last_complete_result is not None
            else "Cancelled. Nothing was kept; change the settings or run again."
        )
        self.refresh()


# ------------------------------------------------------------------------------------------------ stage
class StageView(QtWidgets.QFrame):
    """The 3D view plus frame transport. The slider walks the analysed frames; the timeline cursor follows."""

    frameChanged = QtCore.pyqtSignal(int)  # index into the analysis window
    foldToggled = QtCore.pyqtSignal(bool)  # True = the 3D canvas is folded away (only the transport bar remains)

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.setObjectName("Stage")
        self.session = session
        self._frames: List[int] = []
        self._waiting = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.stack = QtWidgets.QStackedWidget()
        self.empty = QtWidgets.QWidget()
        el = QtWidgets.QVBoxLayout(self.empty)
        el.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.logo = QtWidgets.QLabel()
        self.logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.addWidget(self.logo)
        self.empty_title = make_label("Your system will appear here", "h1")
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_text = make_label("Add a topology and trajectory on the left. The solute, the solvent around it and the zone you define are drawn "
                                     "live, and every change you make is reflected here immediately.", "muted", word_wrap=True)
        self.empty_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_text.setMaximumWidth(_t().px(440))
        el.addWidget(self.empty_title)
        el.addWidget(self.empty_text, 0, Qt.AlignmentFlag.AlignCenter)
        self.scene = _make_scene_widget()
        self.setFocusProxy(self.scene)
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.scene)
        # the renderer asks for 900x600; the splitter, not the widget, decides how tall the stage is
        self.stack.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)
        self.stack.setMinimumHeight(_t().px(150))
        v.addWidget(self.stack, 1)
        # transport
        bar = QtWidgets.QFrame()
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(12, 6, 12, 8)
        bl.setSpacing(10)
        self.play = QtWidgets.QToolButton()
        set_prop(self.play, "variant", "bar")
        self.play.setCheckable(True)
        self.play.setToolTip("Play through the analysed frames (Space)")
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.slider.setToolTip("Frame (← → to step)")
        self.readout = make_label("", "mono")
        self.readout.setMinimumWidth(_t().px(260))
        self.shot = QtWidgets.QToolButton()
        set_prop(self.shot, "variant", "bar")
        self.shot.setToolTip("Save a picture of this view")
        self.fold = QtWidgets.QToolButton()
        set_prop(self.fold, "variant", "bar")
        self.fold.setCheckable(True)
        self.fold.setToolTip("Fold the 3D view away to give the charts the full height (and back)")
        self.fold.toggled.connect(self._on_fold)
        bl.addWidget(self.play)
        bl.addWidget(self.slider, 1)
        bl.addWidget(self.readout)
        bl.addWidget(self.shot)
        bl.addWidget(self.fold)
        v.addWidget(bar)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(110)
        self.timer.timeout.connect(self._tick)
        self.play.toggled.connect(self._toggle_play)
        self.slider.valueChanged.connect(self._slider_changed)
        self.shot.clicked.connect(self._save_picture)
        session.sceneReady.connect(self._on_scene)
        session.summaryReady.connect(self._on_summary)
        session.inputsChanged.connect(self._on_reset)
        session.settingsChanged.connect(self._on_window_changed)
        self.refresh_theme()
        self._enable(False)

    # ------------------------------------------------------------------------------------ state
    def refresh_theme(self) -> None:
        t = _t()
        self.logo.setPixmap(icons.logo_pixmap(t.t["solvent"], t.t["solute"], 76))
        self.play.setIcon(icons.icon("pause" if self.play.isChecked() else "play", t.t["ink"], 18))
        self.shot.setIcon(icons.icon("camera", t.t["ink2"], 18))
        self.fold.setIcon(icons.icon("chevron_down" if self.fold.isChecked() else "chevron_up", t.t["ink2"], 18))
        if hasattr(self.scene, "refresh_theme"):
            self.scene.refresh_theme()

    def _on_fold(self, folded: bool) -> None:
        self.stack.setVisible(not folded)
        self.fold.setIcon(icons.icon("chevron_down" if folded else "chevron_up", _t().t["ink2"], 18))
        self.foldToggled.emit(folded)

    def _enable(self, on: bool) -> None:
        for w in (self.play, self.slider, self.shot):
            w.setEnabled(on)

    def _on_reset(self) -> None:
        self.timer.stop()
        self.play.setChecked(False)
        self.stack.setCurrentIndex(0)
        self._enable(False)
        self.readout.setText("")
        self.readout.setToolTip("")
        if hasattr(self.scene, "set_hud"):
            self.scene.set_hud([])
        if hasattr(self.scene, "clear_scene"):
            self.scene.clear_scene()

    def _on_summary(self, summary: dict) -> None:
        self._on_window_changed()
        self.stack.setCurrentIndex(1)
        self._enable(True)
        self.slider.setValue(0)
        self.request(0)

    def _on_window_changed(self) -> None:
        frames = self.session.window_frames()
        if frames == self._frames:
            return
        self._frames = frames
        pos = min(self.slider.value(), max(len(frames) - 1, 0))
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(len(frames) - 1, 0))
        self.slider.setValue(pos)
        self.slider.blockSignals(False)
        self.request(pos)

    # ------------------------------------------------------------------------------------ frames
    def request(self, index: Optional[int] = None) -> None:
        if not self._frames:
            return
        i = self.slider.value() if index is None else int(index)
        i = max(0, min(i, len(self._frames) - 1))
        frame = self._frames[i]
        prev = self._frames[i - 1] if i > 0 else None
        self._waiting = True
        self.session.set_preview_frame(frame, prev)

    def set_index(self, i: int) -> None:
        if self._frames:
            self.slider.setValue(max(0, min(int(i), len(self._frames) - 1)))

    def _slider_changed(self, i: int) -> None:
        self.request(i)
        self.frameChanged.emit(i)

    def _toggle_play(self, on: bool) -> None:
        self.play.setIcon(icons.icon("pause" if on else "play", _t().t["ink"], 18))
        if on and len(self._frames) > 1:
            self.timer.start()
        else:
            self.timer.stop()

    def _tick(self) -> None:
        if self._waiting:  # never queue frames faster than they can be drawn
            return
        i = self.slider.value() + 1
        self.slider.setValue(0 if i >= self.slider.maximum() + 1 else i)

    def _on_scene(self, out: dict) -> None:
        self._waiting = False
        if not out.get("ok"):
            self.readout.setText("")
            self.readout.setToolTip("")
            if hasattr(self.scene, "set_hud"):
                self.scene.set_hud([])
            return
        if hasattr(self.scene, "set_scene"):
            self.scene.set_scene(out)
        t = out.get("time_ps")
        extra = ""
        if out.get("n_entered") or out.get("n_left"):
            extra = f"  (+{out['n_entered']} / −{out['n_left']})"
        i = self.slider.value()
        sub_note = ""
        if out.get("is_subsampled"):
            sa = int(out.get("shown_solute_atoms", 0))
            ta = int(out.get("total_solute_atoms", 0))
            sw = int(out.get("shown_solvent_molecules", 0))
            tw = int(out.get("total_solvent_molecules", 0))
            parts = []
            if sa < ta:
                parts.append(f"{sa:,} of {ta:,} atoms")
            if sw < tw:
                parts.append(f"{sw:,} of {tw:,} waters")
            if not parts:
                parts.append(f"{sa:,} of {ta:,} atoms / {sw:,} of {tw:,} waters")
            sub_note = f"Showing {' / '.join(parts)} (display)"
        if hasattr(self.scene, "set_hud"):  # the same facts on the canvas itself (they survive a screenshot of the 3D view)
            zone = self.session.zone
            lines = [zone.describe() if zone.is_defined else "no zone yet"]
            lines.append(f"frame {out['frame']}   t = {t:.4g} ps" if t is not None else f"frame {out['frame']}")
            lines.append(f"in zone {out['n_in_zone']}" + (f"   +{out['n_entered']} / -{out['n_left']}" if out.get("n_entered") or out.get("n_left") else ""))
            if sub_note:
                lines.append(sub_note)
            self.scene.set_hud(lines)
        self.readout.setText(f"frame {out['frame']}  ·  {t:.4g} ps  ·  {out['n_in_zone']} in zone{extra}" if t is not None else f"frame {out['frame']}")
        base_tip = f"Frame {i + 1} of {len(self._frames)} analysed; green = entered since the previous analysed frame, coral = left"
        self.readout.setToolTip(f"{base_tip}\n{sub_note}" if sub_note else base_tip)

    def _save_picture(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save a picture of the view", "sozlab_view.png", "PNG image (*.png)")
        if path:
            self.stack.currentWidget().grab().save(path, "PNG")


# ------------------------------------------------------------------------------------------------ rails
class Rail(QtWidgets.QWidget):
    """Segmented switch + stacked scroll pages (right rail)."""

    def __init__(self, pages: List[tuple], parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        self.seg = Segmented([(title, key) for key, title, _w in pages], pages[0][0])
        v.addWidget(self.seg)
        self.stack = QtWidgets.QStackedWidget()
        self.keys = [k for k, _t_, _w in pages]
        for _k, _title, widget in pages:
            sa = QtWidgets.QScrollArea()
            sa.setWidgetResizable(True)
            sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            host = QtWidgets.QWidget()
            host.setObjectName("Transparent")
            hl = QtWidgets.QVBoxLayout(host)
            hl.setContentsMargins(0, 0, 6, 0)
            hl.addWidget(widget)
            sa.setWidget(host)
            self.stack.addWidget(sa)
        v.addWidget(self.stack, 1)
        self.seg.changed.connect(lambda key: self.stack.setCurrentIndex(self.keys.index(key)))

    def show_page(self, key: str) -> None:
        self.seg.set_value(key)
        self.stack.setCurrentIndex(self.keys.index(key))


# ------------------------------------------------------------------------------------------------ command palette
class CommandPaletteDialog(QtWidgets.QDialog):
    """Non-blocking quick jumper / action palette (Ctrl+K)."""

    def __init__(self, entries: List[tuple], parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setWindowTitle("Quick actions & parameters")
        self.setModal(False)
        self.setMinimumWidth(_t().px(440))
        self.setMaximumHeight(_t().px(420))
        self._all = list(entries)
        self._shown: List[tuple] = []
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Jump to step, action, or parameter… (Esc to close)")
        self.search.setClearButtonEnabled(True)
        lay.addWidget(self.search)
        self.list = QtWidgets.QListWidget()
        self.list.setAlternatingRowColors(True)
        lay.addWidget(self.list, 1)
        self.search.textChanged.connect(self._filter)
        self.search.installEventFilter(self)
        self.list.itemActivated.connect(lambda *_: self._execute_current())
        self.list.itemClicked.connect(lambda *_: self._execute_current())
        self._filter("")

    def set_entries(self, entries: List[tuple]) -> None:
        self._all = list(entries)
        self.search.clear()
        self._filter("")

    def _filter(self, text: str) -> None:
        q = text.strip().lower()
        self.list.clear()
        self._shown = []
        for group, label, hint, fn in self._all:
            hay = f"{group} {label} {hint}".lower()
            if q and q not in hay:
                continue
            self._shown.append((group, label, hint, fn))
            txt = f"[{group}]  {label}" + (f"  —  {hint}" if hint else "")
            item = QtWidgets.QListWidgetItem(txt)
            self.list.addItem(item)
        if self.list.count() > 0:
            self.list.setCurrentRow(0)

    def _execute_current(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self._shown):
            fn = self._shown[row][3]
            self.close()
            if callable(fn):
                fn()

    def eventFilter(self, obj, ev):  # noqa: N802
        if obj is self.search and ev.type() == QtCore.QEvent.Type.KeyPress:
            k = ev.key()
            if k == Qt.Key.Key_Down:
                row = self.list.currentRow()
                if row + 1 < self.list.count():
                    self.list.setCurrentRow(row + 1)
                return True
            if k == Qt.Key.Key_Up:
                row = self.list.currentRow()
                if row > 0:
                    self.list.setCurrentRow(row - 1)
                return True
            if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._execute_current()
                return True
            if k == Qt.Key.Key_Escape:
                self.close()
                return True
        return super().eventFilter(obj, ev)


# ------------------------------------------------------------------------------------------------ window
class WorkbenchWindow(QtWidgets.QMainWindow):
    def __init__(self, session: Optional[Session] = None, demo_dir: Optional[str] = None):
        super().__init__()
        self.theme = _t()
        self.session = session or Session(self)
        s = self.session
        self.demo_dir = demo_dir or os.path.join(QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.StandardLocation.AppDataLocation) or
                                                 os.path.expanduser("~/.sozlab"), "demo")
        self.setWindowTitle("SOZLab Workbench")
        self.setAcceptDrops(True)
        self.setMinimumSize(1080, 660)
        root = QtWidgets.QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QtWidgets.QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_topbar())
        # ---- left rail
        self.import_card = ImportCard(s)
        self.zone_card = ZoneCard(s)
        self.run_card = RunCard(s)
        left_scroll = QtWidgets.QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QtWidgets.QWidget()
        host.setObjectName("Transparent")
        hl = QtWidgets.QVBoxLayout(host)
        hl.setContentsMargins(14, 12, 8, 12)
        hl.setSpacing(12)
        for c in (self.import_card, self.zone_card, self.run_card):
            hl.addWidget(c)
        hl.addStretch(1)
        left_scroll.setWidget(host)
        self.left_scroll = left_scroll
        self.runbar = RunBar(s)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        ll.addWidget(left_scroll, 1)
        ll.addWidget(self.runbar)
        # ---- centre
        self.stage = StageView(s)
        self.results = ResultsPanel(s)
        centre = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        centre.setChildrenCollapsible(False)
        stage_host = QtWidgets.QWidget()
        sh = QtWidgets.QVBoxLayout(stage_host)
        sh.setContentsMargins(0, 12, 0, 0)
        sh.addWidget(self.stage)
        # the results scroll vertically when the window is too short for them (they are never squeezed into overlapping)
        res_host = QtWidgets.QScrollArea()
        res_host.setWidgetResizable(True)
        res_host.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        res_host.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        res_inner = QtWidgets.QWidget()
        res_inner.setObjectName("Transparent")
        rh = QtWidgets.QVBoxLayout(res_inner)
        rh.setContentsMargins(0, 0, 4, 12)
        rh.addWidget(self.results)
        res_host.setWidget(res_inner)
        self.results_scroll = res_host
        centre.addWidget(stage_host)
        centre.addWidget(res_host)
        centre.setStretchFactor(0, 5)
        centre.setStretchFactor(1, 6)
        centre.setSizes([290, 380])
        self.centre = centre
        # ---- right rail
        self.trust = TrustPanel(s)
        self.history = HistoryPanel(s)
        self.export = ExportPanel(s)
        self.right = Rail([("trust", "Trust", self.trust), ("runs", "Runs", self.history), ("export", "Export", self.export)])
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(8, 12, 14, 12)
        rl.addWidget(self.right)
        self.body = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        self.body.setChildrenCollapsible(False)
        self.body.addWidget(left)
        self.body.addWidget(centre)
        self.body.addWidget(right)
        self.body.setStretchFactor(1, 1)
        self.body.setSizes([418, 632, 316])
        left.setMinimumWidth(_t().px(404))
        left.setMaximumWidth(_t().px(540))
        right.setMinimumWidth(_t().px(304))
        right.setMaximumWidth(_t().px(460))
        outer.addWidget(self.body, 1)
        outer.addWidget(self._build_statusbar())
        self.toast = ToastHost(root)
        self._wire()
        self._on_theme()
        self._sync_steps()
        self.resize(1366, 800)

    # ------------------------------------------------------------------------------------ chrome
    def _build_topbar(self) -> QtWidgets.QFrame:
        bar = QtWidgets.QFrame()
        bar.setObjectName("TopBar")
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(16, 8, 12, 8)
        row.setSpacing(12)
        self.logo = QtWidgets.QLabel()
        row.addWidget(self.logo)
        brand = QtWidgets.QVBoxLayout()
        brand.setSpacing(0)
        brand.addWidget(make_label("SOZLab", "brand"))
        self.brand_sub = make_label("solvent occupancy workbench", "caption")
        brand.addWidget(self.brand_sub)
        row.addLayout(brand)
        row.addSpacing(18)
        self.stepper = Stepper(STEPS)
        self.stepper.setMinimumWidth(_t().px(520))
        row.addWidget(self.stepper, 1)
        self.project_chip = Chip("no files", "neutral")
        row.addWidget(self.project_chip)
        self.btn_file = QtWidgets.QToolButton()
        self.btn_file.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_file.setToolTip("Open files or a project (Ctrl+O)")
        menu = QtWidgets.QMenu(self.btn_file)
        self.act_open = menu.addAction("Open topology / trajectory…")
        self.act_open.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        self.act_open_project = menu.addAction("Open a project file…")
        menu.addSeparator()
        self.act_save_project = menu.addAction("Save project…")
        self.act_save_project.setShortcut(QtGui.QKeySequence.StandardKey.Save)
        self.act_demo = menu.addAction("Load the demo system")
        self.btn_file.setMenu(menu)
        self.btn_theme = QtWidgets.QToolButton()
        self.btn_theme.setToolTip("Light / dark")
        self.btn_motion = QtWidgets.QToolButton()
        self.btn_motion.setCheckable(True)
        self.btn_motion.setToolTip("Reduce motion")
        self.btn_help = QtWidgets.QToolButton()
        self.btn_help.setToolTip("Short guide (F1)")
        for b in (self.btn_file, self.btn_motion, self.btn_theme, self.btn_help):
            set_prop(b, "variant", "bar")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            row.addWidget(b)
        return bar

    def _build_statusbar(self) -> QtWidgets.QFrame:
        bar = QtWidgets.QFrame()
        bar.setObjectName("StatusBar")
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(16, 5, 16, 5)
        self.status_label = make_label("Ready.", "caption")
        row.addWidget(self.status_label, 1)
        self.task_bar = QtWidgets.QProgressBar()
        self.task_bar.setFixedWidth(_t().px(160))
        self.task_bar.setTextVisible(False)
        self.task_bar.hide()
        row.addWidget(self.task_bar)
        self.prov_chip = Chip("", "neutral")
        self.prov_chip.hide()
        row.addWidget(self.prov_chip)
        from engine._version import __version__

        row.addWidget(make_label(f"v{__version__}", "caption"))
        return bar

    # ------------------------------------------------------------------------------------ wiring
    def _wire(self) -> None:
        s = self.session
        ic, zc = self.import_card, self.zone_card
        ic.browse.connect(self.browse_files)
        ic.filesChosen.connect(s.open_paths)
        ic.demo.connect(self.load_demo)
        self.act_open.triggered.connect(self.browse_files)
        self.act_open_project.triggered.connect(self.open_project)
        self.act_save_project.triggered.connect(self.save_project)
        self.act_demo.triggered.connect(self.load_demo)
        self.btn_theme.clicked.connect(self.toggle_theme)
        self.btn_motion.toggled.connect(self._set_motion)
        self.btn_help.clicked.connect(self.show_guide)
        self.runbar.runClicked.connect(s.start_run)
        self.runbar.cancelClicked.connect(s.cancel_run)
        self.stepper.stepClicked.connect(self._goto_step)
        s.stepsChanged.connect(self._sync_steps)
        s.stateChanged.connect(self._sync_steps)
        s.resultInvalidated.connect(lambda *_: self._sync_steps())
        s.message.connect(self.notify)
        s.inputsChanged.connect(self._on_inputs_changed)
        s.summaryReady.connect(self._on_summary)
        s.summaryFailed.connect(self._on_summary_failed)
        s.loadCancelled.connect(self._on_load_cancelled)
        s.resultReady.connect(self._on_result)
        s.runFailed.connect(lambda m: self.notify(f"The run failed: {m}", "err"))
        s.runProgress.connect(lambda c, t, m: self.status_label.setText(m))
        s.taskProgress.connect(self._on_task_progress)
        s.taskDone.connect(self._on_task_done)
        s.taskFailed.connect(self._on_task_failed)
        s.taskSuperseded.connect(self._on_task_superseded)
        s.seriesReady.connect(self.results.set_preview)
        s.snapshotsChanged.connect(self._sync_overlay)
        self.history.compareChanged.connect(lambda snap: self.results.timeline.set_compare(
            None if snap is None else snap.times_ps, None if snap is None else snap.n_solvent))
        self.results.cursorMoved.connect(self.stage.set_index)
        self.stage.frameChanged.connect(self.results.set_cursor)
        self.stage.foldToggled.connect(self._fold_stage)
        self.theme.changed.connect(self._on_theme)
        # live preview: any change to the zone or settings refreshes the scene and the occupancy preview
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(260)
        self._preview_timer.timeout.connect(s.ask_series)
        for sig in (s.zoneChanged, s.settingsChanged, s.selectionInfo):
            sig.connect(lambda *_: self._preview_timer.start())
        s.zoneChanged.connect(lambda: self.stage.request())
        for key, seq in (("run", "Ctrl+R"), ("cancel", "Esc"), ("export", "Ctrl+E"), ("guide", "F1"), ("theme", "Ctrl+Shift+L"), ("palette", "Ctrl+K")):
            sc = QtGui.QShortcut(QtGui.QKeySequence(seq), self)
            sc.activated.connect({"run": s.start_run, "cancel": self._escape, "export": lambda: self._goto_step("export"),
                                  "guide": self.show_guide, "theme": self.toggle_theme, "palette": self.open_command_palette}[key])
        for idx, (step_key, _title) in enumerate(STEPS, start=1):
            sc = QtGui.QShortcut(QtGui.QKeySequence(f"Ctrl+{idx}"), self)
            sc.activated.connect(lambda k=step_key: self._goto_step(k))

    @staticmethod
    def _is_typing(widget: Optional[QtWidgets.QWidget]) -> bool:
        w = widget
        while w is not None:
            if isinstance(
                w,
                (
                    QtWidgets.QLineEdit,
                    QtWidgets.QPlainTextEdit,
                    QtWidgets.QTextEdit,
                    QtWidgets.QAbstractSpinBox,
                    QtWidgets.QComboBox,
                    QtWidgets.QAbstractButton,
                ),
            ):
                return True
            if isinstance(w, QtWidgets.QAbstractItemView) and w.state() == QtWidgets.QAbstractItemView.State.EditingState:
                return True
            w = w.parentWidget()
        return False

    def keyPressEvent(self, e: QtGui.QKeyEvent) -> None:  # noqa: N802
        if e.key() == Qt.Key.Key_Space and e.modifiers() == Qt.KeyboardModifier.NoModifier:
            if not self._is_typing(QtWidgets.QApplication.focusWidget()) and self.stage.play.isEnabled():
                self.stage.play.toggle()
                e.accept()
                return
        super().keyPressEvent(e)

    def _escape(self) -> None:
        if self.session.running:
            self.session.cancel_run()
        elif self.session.loading:
            self.session.cancel_load()

    # ------------------------------------------------------------------------------------ actions
    def browse_files(self) -> None:
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Choose a topology and (optionally) a trajectory", "", FILE_FILTER)
        if paths:
            if len(paths) == 1 and paths[0].lower().endswith(".json"):
                self._open_project_path(paths[0])
            else:
                self.session.open_paths(paths)

    def load_demo(self) -> None:
        self.import_card.stack.setCurrentIndex(2)
        self.import_card.loading_label.setText("Generating a synthetic hydrated solute (about 10 s, once)…")
        self.session.use_demo(self.demo_dir)

    def open_project(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a SOZLab project", "", "SOZLab projects (*.json);;All files (*)")
        if path:
            self._open_project_path(path)

    def _open_project_path(self, path: str) -> None:
        try:
            self.session.load_project(path)
        except Exception as exc:
            self.notify(f"Could not read the project: {exc}", "err")

    def save_project(self) -> None:
        if self.session.summary is None:
            self.notify("Open some files first; there is nothing to save yet.", "warn")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the project", "sozlab_project.json", "SOZLab projects (*.json)")
        if path:
            self.session.save_project(path)
            self.notify(f"Project saved: {path}", "ok")

    def toggle_theme(self) -> None:
        self.theme.set_mode("light" if self.theme.is_dark else "dark")

    def _set_motion(self, on: bool) -> None:
        self.theme.reduce_motion = on
        self.stepper.update()

    def show_guide(self) -> None:
        text = ("<b>Five steps, left to right.</b><br><br>"
                "<b>1 Import</b> — drop a topology and trajectory (or load the demo).<br>"
                "<b>2 Define</b> — pick what the zone surrounds and drag the line to set the distance; the 3D view and the occupancy preview update live.<br>"
                "<b>3 Run</b> — the settings stay visible next to the results; 'Advanced' holds everything else, with defaults and Reset.<br>"
                "<b>4 Inspect</b> — every number has an uncertainty, a unit and a trust badge; click the ? for its definition.<br>"
                "<b>5 Export</b> — data, a report and frames, with a manifest so the folder can be verified later.<br><br>"
                "Shortcuts: Ctrl+O open · Ctrl+1..5 jump step · Ctrl+K quick palette · Ctrl+R run · Esc cancel · Ctrl+E export · Space play · Ctrl+Shift+L light/dark.")
        QtWidgets.QMessageBox.information(self, "SOZLab in one minute", text)

    def open_command_palette(self) -> None:
        s = self.session
        st = s.step_state()
        entries: List[tuple] = []
        for idx, (k, title) in enumerate(STEPS, start=1):
            reason = s.step_blocked_reason(k)
            hint = f"Ctrl+{idx} ({reason or st.get(k, '')})"
            entries.append(("Step", f"{idx}. {title}", hint, lambda key=k: self._goto_step(key)))

        def _jump_param(card, widget, adv: bool = False) -> None:
            if adv:
                card.open_advanced(True)
            app = QtWidgets.QApplication.instance()
            if app is not None:
                app.setActiveWindow(self)
            self.activateWindow()
            self.left_scroll.ensureWidgetVisible(card, 0, 20)
            widget.setFocus()

        entries.extend([
            ("Action", "Run analysis", "Ctrl+R", s.start_run),
            ("Action", "Cancel run", "Esc", self._escape),
        ])
        if s.partial_result is not None and s.last_complete_result is not None:
            entries.append(("Action", "Restore previous complete run", "", s.restore_last_complete))
            entries.append(("Action", "Inspect partial result", "", s.keep_partial_result))
        entries.extend([
            ("Action", "Open topology / trajectory…", "Ctrl+O", self.browse_files),
            ("Action", "Open project file…", "", self.open_project),
            ("Action", "Save project…", "Ctrl+S", self.save_project),
            ("Action", "Load demo system", "", self.load_demo),
            ("Action", "Export data + report", "Ctrl+E", lambda: self._goto_step("export")),
            ("Action", "Verify exported files", "", lambda: (self._goto_step("export"), self.export._verify())),
            ("Action", "Toggle light / dark theme", "Ctrl+Shift+L", self.toggle_theme),
            ("Action", "Fold / unfold 3D view", "", lambda: self.stage.fold.toggle()),
            ("Action", "Short guide", "F1", self.show_guide),
            ("Parameter", "Zone selection", "Define", lambda: _jump_param(self.zone_card, self.zone_card.selection)),
            ("Parameter", "Cutoff distance (Å)", "Define", lambda: _jump_param(self.zone_card, self.zone_card.cutoff)),
            ("Parameter", "Advanced zone & solvent settings", "Define", lambda: _jump_param(self.zone_card, self.zone_card.f_names, adv=True)),
            ("Parameter", "Frame stride", "Run", lambda: _jump_param(self.run_card, self.run_card.f_stride)),
            ("Parameter", "First / last frame window", "Run", lambda: _jump_param(self.run_card, self.run_card.f_start, adv=True)),
            ("Parameter", "Brief-exit tolerance (ps)", "Run", lambda: _jump_param(self.run_card, self.run_card.f_gap, adv=True)),
            ("Parameter", "Uncertainty blocks", "Run", lambda: _jump_param(self.run_card, self.run_card.f_blocks, adv=True)),
            ("Parameter", "Density map", "Run", lambda: _jump_param(self.run_card, self.run_card.f_density, adv=True)),
            ("Parameter", "Output folder", "Run", lambda: _jump_param(self.run_card, self.run_card.f_outdir, adv=True)),
        ])
        pal = getattr(self, "_palette", None)
        if pal is None:
            pal = CommandPaletteDialog(entries, self)
            self._palette = pal
        else:
            pal.set_entries(entries)
        pal.show()
        pal.raise_()
        pal.activateWindow()
        pal.search.setFocus()

    # ------------------------------------------------------------------------------------ session → chrome
    def notify(self, text: str, kind: str = "info") -> None:
        self.status_label.setText(text)
        self.toast.show_message(text, kind)

    def _sync_steps(self) -> None:
        st = self.session.step_state()
        for key, _title in STEPS:
            self.stepper.set_state(key, st[key])
            self.stepper.set_reason(key, self.session.step_blocked_reason(key))
        self.import_card.set_active(st["import"] == "active")
        self.zone_card.set_active(st["define"] == "active")
        self.run_card.set_active(st["run"] in ("active", "running", "stale"))

    def _focus_prerequisite_for(self, key: str) -> None:
        s = self.session
        if s.summary is None or key == "define":
            self.left_scroll.ensureWidgetVisible(self.import_card, 0, 20)
            if self.import_card.stack.currentIndex() == 0:
                self.import_card.drop.browse.setFocus()
            else:
                self.import_card.setFocus()
        elif key == "run":
            self.left_scroll.ensureWidgetVisible(self.zone_card, 0, 20)
            self.zone_card.selection.setFocus()
        elif s.running:
            self.runbar.cancel_btn.setFocus()
        elif not s.zone.is_defined or s.selection_ok is False or any(i.level == "error" for i in s.issues()):
            self.left_scroll.ensureWidgetVisible(self.zone_card, 0, 20)
            self.zone_card.selection.setFocus()
        else:
            self.left_scroll.ensureWidgetVisible(self.run_card, 0, 20)
            self.runbar.run_btn.setFocus()

    def _goto_step(self, key: str) -> None:
        reason = self.session.step_blocked_reason(key)
        if reason:
            self.notify(reason, "warn")
            self._focus_prerequisite_for(key)
            return
        if key == "import":
            self.left_scroll.ensureWidgetVisible(self.import_card, 0, 20)
            if self.import_card.stack.currentIndex() == 0:
                self.import_card.drop.browse.setFocus()
            else:
                self.import_card.setFocus()
        elif key == "define":
            self.left_scroll.ensureWidgetVisible(self.zone_card, 0, 20)
            self.zone_card.selection.setFocus()
        elif key == "run":
            self.left_scroll.ensureWidgetVisible(self.run_card, 0, 20)
            self.run_card.f_stride.setFocus()
        elif key == "inspect":
            self.right.show_page("trust")
        elif key == "export":
            self.right.show_page("export")

    def _on_inputs_changed(self) -> None:
        self.task_bar.hide()
        self.results.clear()
        self.prov_chip.hide()
        self.prov_chip.set("", "neutral")
        self.prov_chip.setToolTip("")
        self.project_chip.set("loading…", "neutral")
        self.project_chip.setToolTip("")

    def _on_summary_failed(self, msg: str) -> None:
        if self.session.summary is None:
            self.project_chip.set("no files", "neutral")
            self.project_chip.setToolTip("")
        self.notify(f"Could not open the files: {msg}", "err")

    def _on_load_cancelled(self) -> None:
        if self.session.summary is None:
            self.project_chip.set("no files", "neutral")
            self.project_chip.setToolTip("")

    def _on_summary(self, summary: dict) -> None:
        names = [os.path.basename(p) for p in (summary["topology"], summary["trajectory"]) if p]
        self.project_chip.set(" + ".join(names), "accent")
        self.project_chip.setToolTip("\n".join(p for p in (summary["topology"], summary["trajectory"]) if p))
        self.status_label.setText(f"{summary['n_atoms']:,} atoms · {summary['n_frames']:,} frames")
        QtCore.QTimer.singleShot(60, self._scroll_to_zone)

    def _fold_stage(self, folded: bool) -> None:
        sizes = self.centre.sizes()
        total = sum(sizes)
        if folded:
            self._stage_sizes = sizes
            bar = self.stage.minimumSizeHint().height() + 12
            self.centre.setSizes([bar, max(total - bar, 1)])
        else:
            prev = getattr(self, "_stage_sizes", None)
            self.centre.setSizes(prev if prev and sum(prev) > 0 else [290, max(total - 290, 1)])

    def _scroll_to_zone(self) -> None:
        try:  # the window may be gone by the time the timer fires
            self.left_scroll.verticalScrollBar().setValue(max(0, self.zone_card.y() - 14))
        except RuntimeError:
            pass

    def _on_result(self, result) -> None:
        if self.session.is_stale():
            self.notify("Restored previous complete run (settings have changed since it ran).", "warn")
        elif not getattr(result, "complete", True):
            self.notify("The run was cancelled; results are partial and are not exported unless you ask.", "warn")
        else:
            n_bad = sum(1 for i in result.qc_summary.get("trust", []) if i["level"] in ("caution", "warning"))
            self.notify("Run complete." + (f" {n_bad} caveat(s) to read in the Trust panel." if n_bad else " No caveats raised."), "ok" if not n_bad else "warn")
        self.results.set_result(result)
        prov = result.provenance or {}
        self.prov_chip.set(f"run {str(prov.get('run_id', ''))[:8]} · config {str(prov.get('config_sha256', ''))[:8]}", "accent")
        self.prov_chip.setToolTip("Identifies the exact software version, settings and input files behind the numbers on screen")
        self.prov_chip.show()
        self.right.show_page("trust")
        self._sync_steps()
        self.stage.request()

    def _sync_overlay(self) -> None:
        pass

    def _on_task_progress(self, name: str, cur: int, tot: int, msg: str) -> None:
        self.task_bar.show()
        if tot > 0:
            self.task_bar.setRange(0, tot)
            self.task_bar.setValue(cur)
        else:
            self.task_bar.setRange(0, 0)
        self.status_label.setText(msg)
        if name == "demo":
            self.import_card.loading_label.setText(msg or "Generating the demo system…")

    def _on_task_done(self, name: str, result) -> None:
        self.task_bar.hide()
        if name in ("export_data", "export_report"):
            if self.session.exported:
                self.notify("Results saved. The folder includes a manifest you can verify later.", "ok")
        elif name == "extract":
            self.notify("Frames extracted (inputs verified by content before writing).", "ok")

    def _on_task_failed(self, name: str, msg: str) -> None:
        self.task_bar.hide()
        if name == "demo":
            self.import_card.stack.setCurrentIndex(1 if self.session.summary is not None else 0)
        self.notify(f"{name.replace('_', ' ')} failed: {msg}", "err")

    def _on_task_superseded(self) -> None:
        self.task_bar.hide()

    # ------------------------------------------------------------------------------------ theme
    def _on_theme(self) -> None:
        t = self.theme.t
        self.logo.setPixmap(icons.logo_pixmap(t["solvent"], t["solute"], 34))
        self.btn_file.setIcon(icons.icon("folder_open", t["ink2"], 20))
        self.btn_theme.setIcon(icons.icon("sun" if self.theme.is_dark else "moon", t["ink2"], 20))
        self.btn_motion.setIcon(icons.icon("wave", t["ink2"], 20))
        self.btn_help.setIcon(icons.icon("help", t["ink2"], 20))
        for card in self.findChildren(Card):
            card.refresh_theme()
        self.zone_card.guide.refresh_theme()
        self.import_card.drop.refresh_theme()
        self.results.refresh_theme()
        self.stage.refresh_theme()
        self.runbar.refresh()
        self.trust.refresh()
        self.stepper.update()

    # ------------------------------------------------------------------------------------ drag & drop, lifecycle
    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):  # noqa: N802
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            if len(paths) == 1 and paths[0].lower().endswith(".json"):
                self._open_project_path(paths[0])
            else:
                self.session.open_paths(paths)

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        if hasattr(self, "toast"):
            self.toast.reposition()

    def closeEvent(self, e):  # noqa: N802
        if self.session.running:
            ans = QtWidgets.QMessageBox.question(self, "Analysis running", "An analysis is still running. Cancel it and quit?")
            if ans != QtWidgets.QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.session.cancel_run()
        if hasattr(self, "toast"):
            self.toast.clear()
        self.session.shutdown()
        e.accept()
