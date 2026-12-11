# SAM-TF-OPT

SAM-TF-OPT is a research tool for cross-viewpoint transfer function (TF) optimization in direct volume rendering. It uses Segment Anything (SAM) and ray profiles to estimate a 3D region of interest (ROI) from point prompts in an initial view. A differentiable optimizer adjusts opacity in a target view to improve ROI visibility while preserving surrounding structures.

## Paper

Suhyeon Kim, Haill An, Lei Bi, and Younhyun Jung. “Cross-Viewpoint Consistent TF Optimization Using SAM and a Structure-Preserving Differentiable Objective for Medical Volume Visualization.” IEEE International Conference on Bioinformatics and Biomedicine (BIBM), 2026. Accepted for publication.

## Installation

Use Python 3.10 or newer in a virtual environment. A CUDA-enabled PyTorch build is recommended for GPU inference and optimization. Install the build that matches your system using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. From the repository root, run the following commands in the activated environment.

```sh
python -m pip install -r requirements.txt
hf auth login
python main.py
```

Obtain access to [Meta's SAM 3 weights](https://huggingface.co/facebook/sam3) with the Hugging Face account you use to sign in. The app loads the weights on the first SAM operation and reuses the local cache on subsequent runs.

## Run the paper method

1. Select **Load Volume Data** and open a NIfTI (`.nii`, `.nii.gz`), NumPy (`.npy`), or raw volume (`.raw`, `.dat`).
2. Set the initial camera view so the ROI is at least partly visible. Turn on **Enable Set Mode**, place positive prompts on the ROI, and select **Check SAM**. Review the mask before changing the camera.
3. Rotate to a target view, select **PyTorch Gradient (Fast)**, and click **Run Optimization**. To optimize another view from the same prompts, rotate again and rerun optimization.
4. Save the resulting transfer function using the TF editor if you want to reuse it.

The paper uses Adam with a learning rate of 0.01 and at most 30 iterations. It reports weights of 1.0 for visibility, 10.0 for target preservation, 50.0 for stability, 15.0 for suppression, and 5.0 for smoothness. See Section III-C of the paper for the experimental setup.

### Comparison methods

- **Visibility-based (Comp.)** takes a matching 3D segmentation mask, which can be loaded through **Load Segmentation (.nii)**.
- **Image Saliency (HDCT)** takes an ROI drawn in the target view. This optional baseline requires MATLAB for Windows and a separate HDCT installation with its models and compatible VLFeat/SQB MEX binaries. Set `HDCT_ROOT` to the HDCT installation directory and set `MATLAB_EXECUTABLE` if MATLAB is not detected. The adapter also recognizes an HDCT directory named `2014-CVPR-HDCT` next to this repository.

## Data and outputs

Use a volume you are authorized to access. The paper cites [Open SciVis Datasets](https://klacansky.com/open-scivis-datasets/) and the [OsiriX DICOM Image Library](https://www.osirix-viewer.com/resources/dicom-image-library/) as data sources. Obtain the datasets directly from their providers and follow their terms. The release package contains source code and documentation. Keep input volumes, segmentation labels, and generated outputs local.

## Acknowledgments

This work was supported by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (RS-2025-00554526) and the Institute of Information & Communications Technology Planning & Evaluation (IITP) under the Leading Generative AI Human Resources Development (IITP-2026-RS-2026-25545512) grant funded by the Korea government (MSIT). The authors gratefully acknowledge the financial support through the Shanghai Global Science and Technology Partnership Plan of the Science and Technology Commission of Shanghai Municipality (26HB2701400).
