"""HDCT saliency backend driven by a local MATLAB installation.

The installed MATLAB R2015b Python engine does not support this project's
Python version, so the first integration uses MATLAB's command-line interface.
The public API is intentionally small so a persistent engine can replace the
subprocess implementation later without changing the optimizer.
"""

from __future__ import annotations

import argparse
import locale
import os
import shutil
import subprocess
import tempfile
import threading
import time
import math
import uuid
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
from PIL import Image


PathLike = Union[str, os.PathLike]

DEFAULT_HDCT_ROOT = Path(__file__).resolve().parents[3] / "2014-CVPR-HDCT"
MATLAB_WRAPPER_DIR = Path(__file__).resolve().parents[2] / "matlab"


class HDCTError(RuntimeError):
    """Base error raised by the HDCT backend."""


class HDCTConfigurationError(HDCTError):
    """Raised when MATLAB or the external HDCT tree is unavailable."""


class HDCTExecutionError(HDCTError):
    """Raised when MATLAB fails or does not produce a valid saliency map."""


def normalized_roi_to_pixel_bounds(
    image_shape, roi
):
    """Convert normalized top-left ROI edges into ``(x0, y0, x1, y1)``."""
    if len(image_shape) < 2:
        raise ValueError("image_shape must contain height and width.")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive.")
    if roi is None or len(roi) != 4:
        raise ValueError("ROI must contain x_min, y_min, x_max, y_max.")

    x_min, y_min, x_max, y_max = (float(value) for value in roi)
    if not all(
        np.isfinite(value) for value in (x_min, y_min, x_max, y_max)
    ):
        raise ValueError("ROI values must be finite.")
    if x_min >= x_max or y_min >= y_max:
        raise ValueError("ROI must have positive width and height.")

    x_min = min(1.0, max(0.0, x_min))
    y_min = min(1.0, max(0.0, y_min))
    x_max = min(1.0, max(0.0, x_max))
    y_max = min(1.0, max(0.0, y_max))

    x0 = max(0, min(width - 1, int(math.floor(x_min * width))))
    y0 = max(0, min(height - 1, int(math.floor(y_min * height))))
    x1 = max(x0 + 1, min(width, int(math.ceil(x_max * width))))
    y1 = max(y0 + 1, min(height, int(math.ceil(y_max * height))))
    return x0, y0, x1, y1


def compute_roi_saliency(saliency_map, roi, mode="absolute"):
    """Compute the C++-style 0..255 absolute or relative ROI score.

    ``absolute`` is the mean over non-zero ROI pixels, matching the reference
    C++ implementation. ``relative`` is the ROI sum divided by the full-map
    sum, scaled to 0..255.
    """
    array = np.asarray(saliency_map)
    if array.ndim != 2:
        raise ValueError("saliency_map must be a two-dimensional array.")

    x0, y0, x1, y1 = normalized_roi_to_pixel_bounds(array.shape, roi)
    roi_values = array[y0:y1, x0:x1].astype(np.float64, copy=False)
    normalized_mode = str(mode).strip().lower()

    if normalized_mode == "absolute":
        nonzero_values = roi_values[roi_values > 0]
        if nonzero_values.size == 0:
            return 0.0
        return float(nonzero_values.mean())
    if normalized_mode == "relative":
        total = float(array.astype(np.float64, copy=False).sum())
        if total <= 0.0:
            return 0.0
        return float(roi_values.sum() / total * 255.0)
    raise ValueError("mode must be 'absolute' or 'relative'.")


def _matlab_subprocess_env() -> dict:
    """Environment for launching MATLAB with single-threaded OpenMP.

    The 32-bit SQBMatrixPredict MEX file is built with /openmp. Under
    repeated calls in a long-lived MATLAB session it has crashed the whole
    process with an access violation inside VCOMP140.DLL's vcomp_fork.
    Forcing one OpenMP thread avoids that parallel code path.
    """
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    return env


def _matlab_quote(value: PathLike) -> str:
    """Return a path escaped for a MATLAB single-quoted string."""
    normalized = Path(value).resolve().as_posix()
    return normalized.replace("'", "''")


def _read_text_best_effort(path: Path) -> str:
    data = path.read_bytes()
    encodings = (
        "utf-8",
        locale.getpreferredencoding(False),
        "cp949",
    )
    for encoding in dict.fromkeys(encodings):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _discover_matlab_executable(explicit_path: Optional[PathLike]) -> Path:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))

    env_path = os.environ.get("MATLAB_EXECUTABLE")
    if env_path:
        candidates.append(Path(env_path))

    path_match = shutil.which("matlab")
    if path_match:
        candidates.append(Path(path_match))

    program_files = os.environ.get("ProgramFiles")
    if program_files:
        matlab_root = Path(program_files) / "MATLAB"
        if matlab_root.is_dir():
            candidates.append(matlab_root / "R2015b" / "bin" / "matlab.exe")
            candidates.extend(
                release / "bin" / "matlab.exe"
                for release in sorted(matlab_root.iterdir(), reverse=True)
                if release.is_dir() and release.name != "R2015b"
            )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    checked = ", ".join(str(path) for path in candidates)
    raise HDCTConfigurationError(
        "MATLAB executable was not found. Set MATLAB_EXECUTABLE or pass "
        f"matlab_executable explicitly. Checked: {checked}"
    )


class HDCTSaliencyBackend:
    """Compute one grayscale HDCT saliency map from an image."""

    def __init__(
        self,
        hdct_root: Optional[PathLike] = None,
        matlab_executable: Optional[PathLike] = None,
        timeout_seconds: float = 300.0,
        image_scale: float = 0.5,
    ) -> None:
        if hdct_root is None:
            hdct_root = os.environ.get("HDCT_ROOT") or DEFAULT_HDCT_ROOT
        self.hdct_root = Path(hdct_root).resolve()
        self.matlab_executable = _discover_matlab_executable(matlab_executable)
        self.timeout_seconds = float(timeout_seconds)
        self.image_scale = float(image_scale)
        self.last_elapsed_seconds: Optional[float] = None
        self.last_stdout = ""
        self.last_stderr = ""
        self._validate_configuration()

    def _validate_configuration(self) -> None:
        # MATLAB's own bin layout tells us whether matlab.exe is a 32-bit or
        # 64-bit build (bin\win32 vs bin\win64); hdct_saliency.m picks the
        # matching VLFeat/sqb MEX tree at runtime via computer('arch').
        is_win32 = (self.matlab_executable.parent / "win32").is_dir()
        if is_win32:
            vlfeat_slic_mex = (
                self.hdct_root
                / "vlfeat-0.9.20"
                / "toolbox"
                / "mex"
                / "mexw32"
                / "vl_slic.mexw32"
            )
        else:
            vlfeat_slic_mex = (
                self.hdct_root
                / "vlfeat-0.9.21"
                / "toolbox"
                / "mex"
                / "mexw64"
                / "vl_slic.mexw64"
            )

        required = (
            self.hdct_root / "tools" / "model_class.mat",
            self.hdct_root / "tools" / "Model_all_1000_5.mat",
            self.hdct_root / "tools" / "CheckSp.m",
            vlfeat_slic_mex,
            MATLAB_WRAPPER_DIR / "hdct_saliency.m",
            MATLAB_WRAPPER_DIR / "hdct_server.m",
        )
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise HDCTConfigurationError(
                "Required HDCT files are missing: " + ", ".join(missing)
            )
        if self.timeout_seconds <= 0:
            raise HDCTConfigurationError("timeout_seconds must be positive.")
        if not 0.0 < self.image_scale <= 1.0:
            raise HDCTConfigurationError(
                "image_scale must be in the range (0.0, 1.0]."
            )

    def _prepare_scaled_input(
        self, image_path: Path, output_path: Path
    ) -> Path:
        """Downscale the input before handing it to MATLAB.

        Full-resolution renderings can exhaust MATLAB's memory during HDCT's
        superpixel/feature-matrix stages, so the image is shrunk to
        ``image_scale`` first (matching the reduced size used when this was
        run manually).
        """
        if self.image_scale >= 1.0:
            return image_path

        with Image.open(image_path) as source_image:
            width, height = source_image.size
            scaled_size = (
                max(1, round(width * self.image_scale)),
                max(1, round(height * self.image_scale)),
            )
            resized_image = source_image.resize(scaled_size, Image.LANCZOS)
            scaled_path = output_path.with_name(
                output_path.stem + "_scaled_input.png"
            )
            resized_image.save(scaled_path, "PNG")
        return scaled_path

    def _build_matlab_expression(
        self, image_path: Path, output_path: Path
    ) -> str:
        wrapper_dir = _matlab_quote(MATLAB_WRAPPER_DIR)
        input_arg = _matlab_quote(image_path)
        output_arg = _matlab_quote(output_path)
        root_arg = _matlab_quote(self.hdct_root)
        return (
            "try, "
            f"addpath('{wrapper_dir}'); "
            f"hdct_saliency('{input_arg}', '{output_arg}', '{root_arg}'); "
            "catch ME, "
            "disp(getReport(ME, 'extended')); "
            "exit(1); "
            "end; "
            "exit(0);"
        )

    def _run_matlab(self, image_path: Path, output_path: Path) -> None:
        expression = self._build_matlab_expression(image_path, output_path)
        log_path = output_path.with_suffix(".matlab.log")
        if log_path.exists():
            log_path.unlink()
        command: Sequence[str] = (
            str(self.matlab_executable),
            "-wait",
            "-nosplash",
            "-nodesktop",
            "-minimize",
            "-logfile",
            str(log_path),
            "-r",
            expression,
        )

        creation_flags = 0
        if os.name == "nt":
            creation_flags = subprocess.CREATE_NO_WINDOW

        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=str(self.hdct_root),
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
                creationflags=creation_flags,
                env=_matlab_subprocess_env(),
            )
        except subprocess.TimeoutExpired as exc:
            self.last_elapsed_seconds = time.perf_counter() - started
            raise HDCTExecutionError(
                f"MATLAB timed out after {self.timeout_seconds:.1f} seconds."
            ) from exc
        except OSError as exc:
            self.last_elapsed_seconds = time.perf_counter() - started
            raise HDCTExecutionError(f"Failed to start MATLAB: {exc}") from exc

        self.last_elapsed_seconds = time.perf_counter() - started
        matlab_log = ""
        if log_path.is_file():
            try:
                matlab_log = _read_text_best_effort(log_path)
            except OSError:
                matlab_log = ""

        self.last_stdout = "\n".join(
            part for part in (completed.stdout or "", matlab_log) if part
        )
        self.last_stderr = completed.stderr or ""

        if completed.returncode != 0:
            details = (self.last_stdout + "\n" + self.last_stderr).strip()
            raise HDCTExecutionError(
                f"MATLAB exited with code {completed.returncode}. "
                f"Log: {log_path}\n{details}"
            )

        if log_path.exists():
            log_path.unlink()

    def compute(
        self,
        image_path: PathLike,
        output_path: Optional[PathLike] = None,
    ) -> np.ndarray:
        """Compute and return an ``(H, W)`` uint8 saliency map."""
        source = Path(image_path).resolve()
        if not source.is_file():
            raise HDCTConfigurationError(f"Input image does not exist: {source}")

        if output_path is None:
            with tempfile.TemporaryDirectory(prefix="hdct_saliency_") as temp_dir:
                temporary_output = Path(temp_dir) / "saliency.png"
                return self._compute_to_path(source, temporary_output)

        destination = Path(output_path).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        return self._compute_to_path(source, destination)

    def close(self) -> None:
        """No persistent process to release; kept for interface parity
        with PersistentHDCTSaliencyBackend so callers can treat both
        backends the same way."""

    def _compute_to_path(
        self, image_path: Path, output_path: Path
    ) -> np.ndarray:
        if output_path.exists():
            output_path.unlink()

        scaled_path = self._prepare_scaled_input(image_path, output_path)
        try:
            self._run_matlab(scaled_path, output_path)
            return self._load_output(scaled_path, output_path)
        finally:
            if scaled_path != image_path and scaled_path.exists():
                scaled_path.unlink()

    def _load_output(
        self, image_path: Path, output_path: Path
    ) -> np.ndarray:
        if not output_path.is_file():
            raise HDCTExecutionError(
                f"MATLAB completed without creating the output: {output_path}"
            )

        try:
            with Image.open(output_path) as result_image:
                saliency_map = np.asarray(
                    result_image.convert("L"), dtype=np.uint8
                ).copy()
            with Image.open(image_path) as source_image:
                source_size = source_image.size
        except Exception as exc:
            raise HDCTExecutionError(
                f"Failed to read HDCT output {output_path}: {exc}"
            ) from exc

        expected_shape = (source_size[1], source_size[0])
        if saliency_map.shape != expected_shape:
            raise HDCTExecutionError(
                "HDCT output resolution does not match the input: "
                f"expected {expected_shape}, got {saliency_map.shape}."
            )

        return saliency_map


class PersistentHDCTSaliencyBackend(HDCTSaliencyBackend):
    """HDCT backend that keeps one MATLAB process alive across evaluations."""

    def __init__(
        self,
        hdct_root: Optional[PathLike] = None,
        matlab_executable: Optional[PathLike] = None,
        timeout_seconds: float = 300.0,
        startup_timeout_seconds: float = 120.0,
    ) -> None:
        super().__init__(
            hdct_root=hdct_root,
            matlab_executable=matlab_executable,
            timeout_seconds=timeout_seconds,
        )
        self.startup_timeout_seconds = float(startup_timeout_seconds)
        self.session_dir = Path(
            tempfile.mkdtemp(prefix="hdct_matlab_server_")
        ).resolve()
        self.log_path = self.session_dir / "matlab_server.log"
        self.process = None
        self._request_lock = threading.Lock()
        self._closed = False
        self._start_server()

    def _start_server(self) -> None:
        wrapper = _matlab_quote(MATLAB_WRAPPER_DIR)
        session = _matlab_quote(self.session_dir)
        root = _matlab_quote(self.hdct_root)
        expression = (
            "try, "
            f"addpath('{wrapper}'); "
            f"hdct_server('{session}', '{root}'); "
            "catch ME, disp(getReport(ME, 'extended')); exit(1); "
            "end; exit(0);"
        )
        command = (
            str(self.matlab_executable),
            "-wait",
            "-nosplash",
            "-nodesktop",
            "-minimize",
            "-logfile",
            str(self.log_path),
            "-r",
            expression,
        )
        creation_flags = (
            subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        )
        self.process = subprocess.Popen(
            command,
            cwd=str(self.hdct_root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
            env=_matlab_subprocess_env(),
        )

        ready_path = self.session_dir / "ready"
        deadline = time.monotonic() + self.startup_timeout_seconds
        while time.monotonic() < deadline:
            if ready_path.is_file():
                return
            if self.process.poll() is not None:
                details = (
                    _read_text_best_effort(self.log_path)
                    if self.log_path.is_file()
                    else ""
                )
                self.close()
                raise HDCTExecutionError(
                    "Persistent MATLAB server exited during startup.\n"
                    + details
                )
            time.sleep(0.1)

        self.close()
        raise HDCTExecutionError(
            "Persistent MATLAB server did not become ready within "
            f"{self.startup_timeout_seconds:.1f} seconds."
        )

    def compute(
        self,
        image_path: PathLike,
        output_path: Optional[PathLike] = None,
    ) -> np.ndarray:
        if self._closed:
            raise HDCTExecutionError("Persistent MATLAB backend is closed.")

        source = Path(image_path).resolve()
        if not source.is_file():
            raise HDCTConfigurationError(
                f"Input image does not exist: {source}"
            )

        temporary_output = output_path is None
        if temporary_output:
            destination = self.session_dir / (
                f"saliency_{uuid.uuid4().hex}.png"
            )
        else:
            destination = Path(output_path).resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)

        scaled_source = self._prepare_scaled_input(source, destination)
        try:
            self._request_compute(scaled_source, destination)
            return self._load_output(scaled_source, destination)
        finally:
            if scaled_source != source and scaled_source.exists():
                scaled_source.unlink()
            if temporary_output and destination.exists():
                destination.unlink()

    def _request_compute(
        self, image_path: Path, output_path: Path
    ) -> None:
        with self._request_lock:
            if output_path.exists():
                output_path.unlink()

            request_id = uuid.uuid4().hex
            request_path = self.session_dir / "request.txt"
            request_tmp = self.session_dir / "request.tmp"
            response_path = self.session_dir / "response.txt"
            for stale in (request_path, request_tmp, response_path):
                if stale.exists():
                    stale.unlink()

            request_tmp.write_text(
                f"{request_id}\n{image_path}\n{output_path}\n",
                encoding="utf-8",
            )
            os.replace(request_tmp, request_path)

            started = time.perf_counter()
            deadline = time.monotonic() + self.timeout_seconds
            while time.monotonic() < deadline:
                if response_path.is_file():
                    response = _read_text_best_effort(response_path)
                    response_path.unlink()
                    break
                if self.process.poll() is not None:
                    details = (
                        _read_text_best_effort(self.log_path)
                        if self.log_path.is_file()
                        else ""
                    )
                    raise HDCTExecutionError(
                        "Persistent MATLAB server exited unexpectedly.\n"
                        + details
                    )
                time.sleep(0.05)
            else:
                raise HDCTExecutionError(
                    "Persistent MATLAB request timed out after "
                    f"{self.timeout_seconds:.1f} seconds."
                )

            self.last_elapsed_seconds = time.perf_counter() - started
            lines = response.splitlines()
            if len(lines) < 2 or lines[0] != request_id:
                raise HDCTExecutionError(
                    "Malformed response from persistent MATLAB server: "
                    + response
                )
            if lines[1] != "OK":
                details = "\n".join(lines[2:]).strip()
                raise HDCTExecutionError(
                    "HDCT MATLAB evaluation failed.\n" + details
                )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = self.process
        if process is not None and process.poll() is None:
            try:
                (self.session_dir / "stop").write_text(
                    "STOP\n", encoding="ascii"
                )
                process.wait(timeout=10.0)
            except (OSError, subprocess.TimeoutExpired):
                process.terminate()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.0)
        shutil.rmtree(self.session_dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the local MATLAB HDCT saliency implementation."
    )
    parser.add_argument("image", help="Input image path")
    parser.add_argument("--output", help="Optional output PNG path")
    parser.add_argument(
        "--hdct-root",
        help="Path to the 2014-CVPR-HDCT source tree (defaults to HDCT_ROOT or a sibling directory)",
    )
    parser.add_argument(
        "--matlab",
        help="Path to matlab.exe (auto-detected by default)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="MATLAB timeout in seconds",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_argument_parser().parse_args(argv)
    backend = HDCTSaliencyBackend(
        hdct_root=args.hdct_root,
        matlab_executable=args.matlab,
        timeout_seconds=args.timeout,
    )
    saliency_map = backend.compute(args.image, args.output)
    print(
        "HDCT saliency complete: "
        f"shape={saliency_map.shape}, dtype={saliency_map.dtype}, "
        f"range=({int(saliency_map.min())}, {int(saliency_map.max())}), "
        f"elapsed={backend.last_elapsed_seconds:.2f}s"
    )
    if args.output:
        print(f"Output: {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
