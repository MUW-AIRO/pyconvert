"""Main application window (MPR tri-planar + DVH + BEV) for the visualiser.

Excluded from mypy checking (see ``pyproject.toml``).
"""

from __future__ import annotations

import re

from PySide6 import QtCore, QtWidgets

from pyconvert.visualizer.bev.bev_view import BEVView
from pyconvert.visualizer.bev.playback_controller import PlaybackController
from pyconvert.visualizer.config import ViewerConfig
from pyconvert.visualizer.data_adapters import VisualizerDataAdapter
from pyconvert.visualizer.dvh.dvh_widget import DVHWidget
from pyconvert.visualizer.models import DosePlanSelection, ViewerDataBundle, ViewerState
from pyconvert.visualizer.mpr.tri_view import TriPlanarWidget
from pyconvert.visualizer.widgets.control_panel import ControlPanel


class VisualizerMainWindow(QtWidgets.QMainWindow):
    """Main application window combining MPR tri-planar view, DVH, BEV, and control panels."""

    def __init__(self, bundle: ViewerDataBundle, parent=None):
        super().__init__(parent)
        self.setWindowTitle("RT Visualizer")
        self.resize(1600, 980)

        self._bundle = bundle
        self._config = ViewerConfig()
        self._mask_colors = VisualizerDataAdapter.structure_colors(list(bundle.masks.keys()))
        self._state = ViewerState.from_volume(bundle.ct, visible_masks=set(bundle.masks.keys()))
        self._plan_groups = self._build_plan_groups()
        self._active_plan_idx = 0
        self._compare_plan_idx: int | None = None

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        outer = QtWidgets.QHBoxLayout(central)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        outer.addWidget(split)

        left = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(left)

        self.tri_view = TriPlanarWidget()
        self.tri_view.set_data(
            ct=bundle.ct,
            state=self._state,
            masks=bundle.masks,
            dose=bundle.dose,
            mask_colors=self._mask_colors,
        )
        left.addWidget(self.tri_view)

        # Lower left: DVH on left, BEV on right
        bottom_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        left.addWidget(bottom_splitter)

        self.dvh_widget = DVHWidget()
        self.dvh_widget.set_data(
            dose=bundle.dose.volume if bundle.dose else None,
            masks=bundle.masks,
            mask_colors=self._mask_colors,
        )
        bottom_splitter.addWidget(self.dvh_widget)

        self.bev_view = BEVView(
            config=self._config,
            ct=bundle.ct,
            masks=bundle.masks,
            mask_colors=self._mask_colors,
        )
        bottom_splitter.addWidget(self.bev_view)
        bottom_splitter.setStretchFactor(0, 1)
        bottom_splitter.setStretchFactor(1, 1)

        right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_panel)

        self._selection_group = self._build_selection_controls()
        right_layout.addWidget(self._selection_group)

        max_dose = self._current_max_dose()
        self.control_panel = ControlPanel(mask_names=list(bundle.masks.keys()), max_dose=max_dose)
        right_layout.addWidget(self.control_panel)

        self._bev_controls = self._build_bev_controls()
        right_layout.addWidget(self._bev_controls)
        right_layout.addStretch(1)

        split.addWidget(right_panel)
        split.setStretchFactor(0, 6)
        split.setStretchFactor(1, 2)

        self._playback = PlaybackController(interval_ms=self._config.playback_interval_ms)
        self._playback.tick.connect(self._advance_cp)

        self._wire_events()
        self._apply_plan_selection(0)
        self._update_bev_visibility()

    @staticmethod
    def _angles_match(a: float | None, b: float | None, tol_deg: float = 0.5) -> bool:
        if a is None and b is None:
            return True
        if a is None or b is None:
            return False
        # Compare circular angles (0 == 360).
        delta = ((float(a) - float(b) + 180.0) % 360.0) - 180.0
        return abs(delta) <= tol_deg

    @staticmethod
    def _dose_key_from_selection(selection: DosePlanSelection) -> str | None:
        key = selection.key or ""
        m = re.search(r"Dose_(\d+)", key)
        if m:
            return m.group(1)
        m = re.search(r"Dose\s+(\d+)", selection.label or "")
        if m:
            return m.group(1)
        return None

    def _build_plan_groups(self) -> list[dict]:
        selections = self._bundle.selections or [
            DosePlanSelection(
                key="default", label="Default", dose=self._bundle.dose, plan=self._bundle.plan
            )
        ]

        groups: list[dict] = []
        by_plan_id: dict[int, dict] = {}
        no_plan_idx = 1

        for selection in selections:
            plan_id = id(selection.plan) if selection.plan is not None else -(no_plan_idx)
            if selection.plan is None:
                no_plan_idx += 1

            group = by_plan_id.get(plan_id)
            if group is None:
                display_name = selection.plan_name or (
                    f"Plan {len(groups) + 1}"
                    if selection.plan is not None
                    else f"Dose Set {len(groups) + 1}"
                )
                group = {
                    "label": display_name,
                    "plan": selection.plan,
                    "doses_by_key": {},
                    "fallback_dose": selection.dose,
                }
                by_plan_id[plan_id] = group
                groups.append(group)

            if selection.dose is not None:
                dose_key = self._dose_key_from_selection(selection)
                if dose_key is not None:
                    group["doses_by_key"][dose_key] = selection.dose
                if group["fallback_dose"] is None:
                    group["fallback_dose"] = selection.dose

        return groups

    def _current_plan_group(self) -> dict:
        idx = max(0, min(self._active_plan_idx, len(self._plan_groups) - 1))
        return self._plan_groups[idx]

    def _current_max_dose(self) -> float:
        if self._bundle.dose is None:
            return 1.0
        return max(1e-6, float(self._bundle.dose.volume.data.max()))

    def _build_selection_controls(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("Plan / Dose Display")
        form = QtWidgets.QFormLayout(group)

        self.plan_combo = QtWidgets.QComboBox()
        for g in self._plan_groups:
            self.plan_combo.addItem(g["label"])

        self.dose_mode_combo = QtWidgets.QComboBox()
        self.dose_mode_combo.addItem("Full plan dose (Dose_0)", userData="full")
        self.dose_mode_combo.addItem("Selected beam dose", userData="beam")

        self.compare_plan_combo = QtWidgets.QComboBox()
        self.compare_plan_combo.addItem("None", userData=None)
        for idx, g in enumerate(self._plan_groups):
            self.compare_plan_combo.addItem(g["label"], userData=idx)

        form.addRow("Plan", self.plan_combo)
        form.addRow("Dose", self.dose_mode_combo)
        form.addRow("Compare", self.compare_plan_combo)
        group.setVisible(True)
        return group

    def _build_bev_controls(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("BEV Controls")
        form = QtWidgets.QFormLayout(group)

        self.beam_combo = QtWidgets.QComboBox()
        self.cp_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.cp_slider.setRange(0, 0)
        self.cp_spin = QtWidgets.QSpinBox()
        self.cp_spin.setRange(0, 0)
        self.play_btn = QtWidgets.QPushButton("Play")

        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.cp_slider)
        row.addWidget(self.cp_spin)

        form.addRow("Beam", self.beam_combo)
        form.addRow("Control Point", row)
        form.addRow(self.play_btn)

        self._populate_beam_combo()

        return group

    def _populate_beam_combo(self) -> None:
        self.beam_combo.blockSignals(True)
        self.beam_combo.clear()
        if self._bundle.plan is not None:
            for beam in self._bundle.plan.beams:
                self.beam_combo.addItem(f"Beam {beam.beam_number}")
        self.beam_combo.blockSignals(False)

    def _wire_events(self) -> None:
        self.plan_combo.currentIndexChanged.connect(self._on_plan_changed)
        self.dose_mode_combo.currentIndexChanged.connect(self._on_dose_mode_changed)
        self.compare_plan_combo.currentIndexChanged.connect(self._on_compare_plan_changed)
        self.control_panel.doseVisibilityChanged.connect(self._on_dose_visibility)
        self.control_panel.doseAlphaChanged.connect(self._on_dose_alpha)
        self.control_panel.doseThresholdChanged.connect(self._on_dose_threshold)
        self.control_panel.maskVisibilityChanged.connect(self._on_mask_visibility)

        self.beam_combo.currentIndexChanged.connect(self._on_beam_changed)
        self.cp_slider.valueChanged.connect(self._on_cp_changed)
        self.cp_spin.valueChanged.connect(self._on_cp_changed)
        self.play_btn.clicked.connect(self._on_toggle_play)

    def _resolve_active_dose(self) -> object | None:
        return self._resolve_dose_for_group(self._current_plan_group())

    def _resolve_dose_for_group(self, group: dict) -> object | None:
        doses_by_key = group["doses_by_key"]
        mode = self.dose_mode_combo.currentData()

        if mode == "full":
            return doses_by_key.get("0", group["fallback_dose"])

        if self._bundle.plan is not None and self._bundle.plan.beams:
            beam_idx = max(0, min(self._state.beam_idx, len(self._bundle.plan.beams) - 1))
            beam_number = self._bundle.plan.beams[beam_idx].beam_number
            beam_key = str(int(beam_number))
            return doses_by_key.get(beam_key, doses_by_key.get("0", group["fallback_dose"]))

        return doses_by_key.get("0", group["fallback_dose"])

    def _current_compare_group(self) -> dict | None:
        if self._compare_plan_idx is None:
            return None
        idx = max(0, min(self._compare_plan_idx, len(self._plan_groups) - 1))
        return self._plan_groups[idx]

    def _refresh_dvh(self) -> None:
        max_dose = self._current_max_dose()
        active_dose_vol = self._bundle.dose.volume if self._bundle.dose else None
        active_label = self._current_plan_group()["label"]

        compare_group = self._current_compare_group()
        compare_dose = (
            self._resolve_dose_for_group(compare_group) if compare_group is not None else None
        )
        compare_dose_vol = compare_dose.volume if compare_dose is not None else None
        compare_label = compare_group["label"] if compare_group is not None else None

        self.dvh_widget.set_dose(active_dose_vol)
        self.dvh_widget.set_compare_dose(compare_dose_vol)
        self.dvh_widget.set_plan_labels(primary_label=active_label, compare_label=compare_label)
        self.dvh_widget.update_dvh(visible_masks=self._state.visible_masks, dose_max=max_dose)

    def _apply_plan_selection(self, idx: int) -> None:
        self._active_plan_idx = max(0, idx)
        group = self._current_plan_group()

        self._bundle.plan = group["plan"]
        self._state.beam_idx = 0
        self._state.cp_idx = 0
        self._bundle.dose = self._resolve_active_dose()
        self._state.dose_threshold = 0.05 * self._current_max_dose()

        self.tri_view.set_active_dose(self._bundle.dose)
        self.control_panel.set_max_dose(self._current_max_dose())
        self._refresh_dvh()

        # Warm DRR + structure contour caches in background so playback is smooth.
        self.bev_view.precompute_for_plan(
            plan=self._bundle.plan,
            include_structures=bool(self._bundle.masks),
            max_angles=None,  # every control-point angle, so scrubbing the arc is smooth
            async_mode=True,
        )

    def _on_plan_changed(self, idx: int) -> None:
        self._apply_plan_selection(idx)

    def _on_dose_mode_changed(self, _idx: int) -> None:
        self._bundle.dose = self._resolve_active_dose()
        self._state.dose_threshold = 0.05 * self._current_max_dose()
        self.tri_view.set_active_dose(self._bundle.dose)
        self.control_panel.set_max_dose(self._current_max_dose())
        self._refresh_dvh()

    def _on_compare_plan_changed(self, _idx: int) -> None:
        self._compare_plan_idx = self.compare_plan_combo.currentData()
        self._refresh_dvh()

    def _on_dose_visibility(self, checked: bool) -> None:
        self._state.dose_visible = checked
        self.tri_view.render_all()

    def _on_dose_alpha(self, alpha: float) -> None:
        self._state.dose_alpha = alpha
        self.tri_view.render_all()

    def _on_dose_threshold(self, threshold: float) -> None:
        self._state.dose_threshold = threshold
        self.tri_view.render_all()

    def _on_mask_visibility(self, roi_name: str, checked: bool) -> None:
        if checked:
            self._state.visible_masks.add(roi_name)
        else:
            self._state.visible_masks.discard(roi_name)
        self.tri_view.render_all()
        self._refresh_dvh()

    def _on_beam_changed(self, beam_idx: int) -> None:
        self._state.beam_idx = max(0, beam_idx)
        self._state.cp_idx = 0
        if self.dose_mode_combo.currentData() == "beam":
            self._bundle.dose = self._resolve_active_dose()
            self.tri_view.set_active_dose(self._bundle.dose)
            self.control_panel.set_max_dose(self._current_max_dose())
            self._state.dose_threshold = 0.05 * self._current_max_dose()
            self._refresh_dvh()
        self._sync_cp_controls()
        self._render_bev()

    def _on_cp_changed(self, cp_idx: int) -> None:
        self._state.cp_idx = cp_idx
        self.cp_slider.blockSignals(True)
        self.cp_spin.blockSignals(True)
        self.cp_slider.setValue(cp_idx)
        self.cp_spin.setValue(cp_idx)
        self.cp_slider.blockSignals(False)
        self.cp_spin.blockSignals(False)
        self._render_bev()

    def _on_toggle_play(self) -> None:
        running = self._playback.toggle()
        self.play_btn.setText("Pause" if running else "Play")

    def _advance_cp(self) -> None:
        if self._bundle.plan is None or not self._bundle.plan.beams:
            return
        beam = self._bundle.plan.beams[self._state.beam_idx]
        if not beam.control_points:
            return
        next_idx = (self._state.cp_idx + 1) % len(beam.control_points)
        self._on_cp_changed(next_idx)

    def _sync_cp_controls(self) -> None:
        if self._bundle.plan is None or not self._bundle.plan.beams:
            self.cp_slider.setRange(0, 0)
            self.cp_spin.setRange(0, 0)
            return
        beam = self._bundle.plan.beams[self._state.beam_idx]
        max_cp = max(0, len(beam.control_points) - 1)
        self.cp_slider.setRange(0, max_cp)
        self.cp_spin.setRange(0, max_cp)
        self.cp_slider.setValue(min(self._state.cp_idx, max_cp))
        self.cp_spin.setValue(min(self._state.cp_idx, max_cp))

    def _update_bev_visibility(self) -> None:
        self._populate_beam_combo()
        has_plan = self._bundle.plan is not None and bool(self._bundle.plan.beams)
        self.bev_view.setVisible(has_plan)
        self._bev_controls.setVisible(has_plan)
        if has_plan:
            self._sync_cp_controls()
            self._render_bev()

    def _render_bev(self) -> None:
        if self._bundle.plan is None or not self._bundle.plan.beams:
            self.bev_view.status_label.setText("No plan available")
            return

        beam = self._bundle.plan.beams[self._state.beam_idx]
        if not beam.control_points:
            self.bev_view.status_label.setText("No control points in selected beam")
            return

        cp = beam.control_points[self._state.cp_idx]
        cp_list = beam.control_points
        next_cp = cp_list[self._state.cp_idx + 1] if self._state.cp_idx + 1 < len(cp_list) else None
        compare_cp = None
        compare_leaf_boundaries = None

        compare_next_cp = None
        compare_possible = True
        compare_group = self._current_compare_group()
        if compare_group is not None and compare_group.get("plan") is not None:
            compare_plan = compare_group["plan"]
            if self._state.beam_idx >= len(compare_plan.beams):
                compare_possible = False
            else:
                compare_beam = compare_plan.beams[self._state.beam_idx]
                if self._state.cp_idx >= len(compare_beam.control_points):
                    compare_possible = False
                else:
                    candidate_cp = compare_beam.control_points[self._state.cp_idx]
                    compare_possible = self._angles_match(
                        cp.gantry_angle_deg, candidate_cp.gantry_angle_deg
                    ) and self._angles_match(
                        cp.collimator_angle_deg,
                        candidate_cp.collimator_angle_deg,
                    )
                    if compare_possible:
                        compare_cp = candidate_cp
                        compare_leaf_boundaries = compare_beam.leaf_boundaries_mm
                        cmp_list = compare_beam.control_points
                        if self._state.cp_idx + 1 < len(cmp_list):
                            compare_next_cp = cmp_list[self._state.cp_idx + 1]

        visible_masks = self._state.visible_masks

        active_group = self._current_plan_group()
        primary_label = active_group["label"] if active_group else "Primary"
        compare_label = compare_group["label"] if compare_group else "Compare"
        compare_beam_meterset = None
        if (
            compare_cp is not None
            and compare_group is not None
            and compare_group.get("plan") is not None
        ):
            compare_beam_meterset = compare_group["plan"].beams[self._state.beam_idx].beam_meterset

        self.bev_view.render(
            cp=cp,
            next_cp=next_cp,
            compare_cp=compare_cp,
            compare_next_cp=compare_next_cp,
            beam_meterset=beam.beam_meterset,
            beam_number=beam.beam_number,
            visible_masks=visible_masks,
            primary_label=primary_label,
            compare_label=compare_label,
            compare_beam_meterset=compare_beam_meterset,
            isocenter_mm=beam.isocenter_mm,
            leaf_boundaries_mm=beam.leaf_boundaries_mm,
            compare_leaf_boundaries_mm=compare_leaf_boundaries,
            patient_support_angle_deg=beam.patient_support_angle_deg,
            patient_position=beam.patient_position,
        )
        if compare_group is not None and not compare_possible:
            self.bev_view.status_label.setText("No comparison possible")
