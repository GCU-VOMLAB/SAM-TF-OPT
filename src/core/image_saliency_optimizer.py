"""Opacity-only transfer-function optimization using image saliency."""

from __future__ import annotations

import csv
import json
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize

from src.core.hdct_saliency_backend import (
    compute_roi_saliency,
    normalized_roi_to_pixel_bounds,
)


class ImageSaliencyOptimizer:
    """Nelder-Mead optimizer matching the reference C++ objective."""

    def __init__(
        self,
        initial_nodes,
        normalized_roi,
        target_saliency,
        score_mode,
        render_callback,
        saliency_backend,
        result_dir,
        max_iterations=10,
        tolerance=1e-4,
        opacity_step=5.0 / 255.0,
        progress_callback=None,
        segmentation_visibility_optimizer=None,
    ):
        self.initial_nodes = deepcopy(initial_nodes)
        self.normalized_roi = tuple(normalized_roi)
        self.target_saliency = float(target_saliency)
        self.score_mode = str(score_mode).lower()
        self.render_callback = render_callback
        self.saliency_backend = saliency_backend
        self.result_dir = Path(result_dir)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.opacity_step = float(opacity_step)
        self.progress_callback = progress_callback
        self.segmentation_visibility_optimizer = segmentation_visibility_optimizer
        self.first_segmentation_visibility = None
        self.last_segmentation_visibility = None

        self.parameter_indices = [
            index
            for index, node in enumerate(self.initial_nodes)
            if len(node) >= 5 and float(node[4]) > 0.0
        ]
        if not self.parameter_indices:
            raise ValueError(
                "Image saliency optimization needs at least one TF node "
                "with opacity greater than zero."
            )
        if not 0.0 <= self.target_saliency <= 255.0:
            raise ValueError("target_saliency must be in the range 0..255.")
        if self.score_mode not in ("absolute", "relative"):
            raise ValueError("score_mode must be absolute or relative.")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive.")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive.")
        if self.opacity_step <= 0.0:
            raise ValueError("opacity_step must be positive.")

        self.rendering_dir = self.result_dir / "rendering"
        self.saliency_dir = self.result_dir / "saliency"
        self.tf_graphs_dir = self.result_dir / "tf_graphs"
        self.roi_overlay_dir = self.result_dir / "roi_overlay"
        self.rendering_dir.mkdir(parents=True, exist_ok=True)
        self.saliency_dir.mkdir(parents=True, exist_ok=True)
        self.tf_graphs_dir.mkdir(parents=True, exist_ok=True)
        self.roi_overlay_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.result_dir / "metrics.csv"

        self.evaluation_count = 0
        self.cache = {}
        self.best_loss = float("inf")
        self.best_score = None
        self.best_nodes = deepcopy(self.initial_nodes)

        with self.metrics_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "evaluation",
                    "loss",
                    "roi_saliency",
                    "target_saliency",
                    "opacities",
                    "segmentation_visibility",
                ]
            )

    def _initial_parameters(self):
        return np.asarray(
            [
                float(self.initial_nodes[index][4])
                for index in self.parameter_indices
            ],
            dtype=np.float64,
        )

    def _initial_simplex(self, initial):
        dimension = len(initial)
        simplex = np.tile(initial, (dimension + 1, 1))
        for index in range(dimension):
            simplex[index, index] = max(
                0.0, min(1.0, initial[index] - self.opacity_step)
            )
            if simplex[index, index] == initial[index]:
                simplex[index, index] = max(
                    0.0, min(1.0, initial[index] + self.opacity_step)
                )
        return simplex

    def parameters_to_nodes(self, parameters):
        clipped = np.clip(np.asarray(parameters, dtype=np.float64), 0.0, 1.0)
        nodes = deepcopy(self.initial_nodes)
        for parameter, node_index in zip(clipped, self.parameter_indices):
            nodes[node_index][4] = float(parameter)
        return nodes

    def _objective(self, parameters):
        clipped = np.clip(np.asarray(parameters, dtype=np.float64), 0.0, 1.0)
        cache_key = tuple(np.round(clipped, 8))
        if cache_key in self.cache:
            return self.cache[cache_key]

        self.evaluation_count += 1
        evaluation = self.evaluation_count
        nodes = self.parameters_to_nodes(clipped)
        rendered_path = Path(self.render_callback(nodes)).resolve()
        if not rendered_path.is_file():
            raise RuntimeError(
                f"Renderer did not produce an image: {rendered_path}"
            )

        rendering_copy = self.rendering_dir / f"eval_{evaluation:04d}.png"
        shutil.copy2(rendered_path, rendering_copy)

        self._save_tf_graph(nodes, evaluation)
        self._save_roi_overlay(rendered_path, evaluation)

        saliency_path = self.saliency_dir / f"eval_{evaluation:04d}.png"
        saliency_map = self.saliency_backend.compute(
            rendered_path, saliency_path
        )
        score = compute_roi_saliency(
            saliency_map, self.normalized_roi, self.score_mode
        )
        loss = abs(self.target_saliency - score)
        self.cache[cache_key] = float(loss)

        if loss < self.best_loss:
            self.best_loss = float(loss)
            self.best_score = float(score)
            self.best_nodes = deepcopy(nodes)

        seg_visibility = None
        if self.segmentation_visibility_optimizer is not None:
            from src.core.visibility_optimizer import score_segmentation_visibility

            seg_visibility = score_segmentation_visibility(
                self.segmentation_visibility_optimizer, nodes
            )
            print(
                f"[Segmentation Visibility] Evaluation {evaluation}: "
                f"V={seg_visibility:.4f}"
            )
            if self.first_segmentation_visibility is None:
                self.first_segmentation_visibility = seg_visibility
            self.last_segmentation_visibility = seg_visibility

        with self.metrics_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    evaluation,
                    f"{loss:.9f}",
                    f"{score:.9f}",
                    f"{self.target_saliency:.9f}",
                    json.dumps(clipped.tolist()),
                    "" if seg_visibility is None else f"{seg_visibility:.9f}",
                ]
            )

        if self.progress_callback is not None:
            self.progress_callback(
                {
                    "evaluation": evaluation,
                    "loss": float(loss),
                    "score": float(score),
                    "nodes": deepcopy(nodes),
                    "rendering_path": str(rendering_copy),
                    "saliency_path": str(saliency_path),
                    "segmentation_visibility": seg_visibility,
                }
            )
        return float(loss)

    def _save_tf_graph(self, nodes, evaluation):
        """TF Graph 시각화 저장 - 색상별 filled tent 스타일."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        try:
            sorted_nodes = sorted(nodes, key=lambda x: x[0])

            lut_size = 512
            x_vals = np.linspace(0, 255, lut_size)
            opacity_vals = np.zeros(lut_size)

            for i in range(lut_size):
                intensity = x_vals[i] / 255.0
                if intensity <= sorted_nodes[0][0]:
                    opacity_vals[i] = sorted_nodes[0][4]
                elif intensity >= sorted_nodes[-1][0]:
                    opacity_vals[i] = sorted_nodes[-1][4]
                else:
                    for j in range(len(sorted_nodes) - 1):
                        if sorted_nodes[j][0] <= intensity <= sorted_nodes[j + 1][0]:
                            denom = sorted_nodes[j + 1][0] - sorted_nodes[j][0]
                            t = (
                                (intensity - sorted_nodes[j][0]) / denom
                                if denom > 0
                                else 0
                            )
                            opacity_vals[i] = (
                                sorted_nodes[j][4] * (1 - t)
                                + sorted_nodes[j + 1][4] * t
                            )
                            break

            fig, ax = plt.subplots(figsize=(10, 3), facecolor="white")
            ax.set_facecolor("white")

            for j in range(len(sorted_nodes) - 1):
                x_start = sorted_nodes[j][0] * 255
                x_end = sorted_nodes[j + 1][0] * 255
                y_start = sorted_nodes[j][4]
                y_end = sorted_nodes[j + 1][4]

                if y_start < 0.001 and y_end < 0.001:
                    continue

                if y_start >= y_end:
                    seg_color = [max(0, min(1, c)) for c in sorted_nodes[j][1:4]]
                else:
                    seg_color = [
                        max(0, min(1, c)) for c in sorted_nodes[j + 1][1:4]
                    ]

                poly_x = [x_start, x_end, x_end, x_start]
                poly_y = [y_start, y_end, 0, 0]
                ax.fill(
                    poly_x,
                    poly_y,
                    color=seg_color,
                    alpha=0.9,
                    edgecolor=seg_color,
                    linewidth=0.4,
                )

            ax.plot(x_vals, opacity_vals, color="black", linewidth=1.0, alpha=0.6)
            ax.set_xlim(0, 255)
            ax.set_ylim(0, min(1.0, np.max(opacity_vals) * 1.2 + 0.05))
            ax.set_title(
                f"Transfer Function — Evaluation {evaluation}",
                fontsize=10,
                fontweight="bold",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#000000")
                spine.set_linewidth(2.0)

            plt.tight_layout()
            save_path = self.tf_graphs_dir / f"eval_{evaluation:04d}.png"
            plt.savefig(save_path, dpi=150, facecolor="white", bbox_inches="tight")
            plt.close()
        except Exception as exc:
            print(f"TF graph save failed: {exc}")

    def _save_roi_overlay(self, rendered_path, evaluation):
        """ROI 박스가 그려진 원본 렌더링 이미지 저장."""
        try:
            with Image.open(rendered_path) as source_image:
                overlay_image = source_image.convert("RGB").copy()
            x0, y0, x1, y1 = normalized_roi_to_pixel_bounds(
                (overlay_image.height, overlay_image.width), self.normalized_roi
            )
            draw = ImageDraw.Draw(overlay_image)
            draw.rectangle(
                [x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)],
                outline=(255, 0, 0),
                width=3,
            )
            save_path = self.roi_overlay_dir / f"eval_{evaluation:04d}.png"
            overlay_image.save(save_path, "PNG")
        except Exception as exc:
            print(f"ROI overlay save failed: {exc}")

    def optimize(self):
        initial = self._initial_parameters()
        simplex = self._initial_simplex(initial)
        bounds = [(0.0, 1.0)] * len(initial)

        result = minimize(
            self._objective,
            initial,
            method="Nelder-Mead",
            bounds=bounds,
            options={
                "initial_simplex": simplex,
                "maxiter": self.max_iterations,
                "xatol": self.tolerance,
                "fatol": self.tolerance,
                "disp": False,
            },
        )

        if self.last_segmentation_visibility is not None:
            print(
                f"[Segmentation Visibility] {self.first_segmentation_visibility:.4f} "
                f"-> {self.last_segmentation_visibility:.4f}"
            )

        summary = {
            "success": bool(result.success),
            "message": str(result.message),
            "iterations": int(result.nit),
            "evaluations": int(self.evaluation_count),
            "best_loss": float(self.best_loss),
            "best_score": (
                None if self.best_score is None else float(self.best_score)
            ),
            "target_saliency": self.target_saliency,
            "score_mode": self.score_mode,
            "parameter_indices": self.parameter_indices,
            "initial_segmentation_visibility": self.first_segmentation_visibility,
            "final_segmentation_visibility": self.last_segmentation_visibility,
        }
        with (self.result_dir / "summary.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(summary, file, indent=2)

        return deepcopy(self.best_nodes), summary
