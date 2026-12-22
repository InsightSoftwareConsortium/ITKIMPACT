<p align="center">
  <img src="logo.png" alt="IMPACT-Reg logo" width="300"/>
</p>

# ITKImpact

[![Build Status](https://github.com/InsightSoftwareConsortium/ITKIMPACT/actions/workflows/build-test-package.yml/badge.svg)](https://github.com/InsightSoftwareConsortium/ITKIMPACT/actions/workflows/build-test-package.yml)
[![PyPI Version](https://img.shields.io/pypi/v/itk-impact.svg)](https://pypi.python.org/pypi/itk-impact)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/InsightSoftwareConsortium/ITKIMPACT/blob/main/LICENSE)

<p align="center"><em>Compare and register medical images in the deep-feature space of pretrained
models — semantic, model-agnostic, and native to ITK.</em></p>

**At a glance**

- **Semantic, model-agnostic comparison** — match anatomy in the internal features of *any*
  pretrained TorchScript model (TotalSegmentator, SAM 2.1, DINOv2, MIND, …), robust across
  modality, contrast, noise, and artifacts.
- **Drop-in ITK v4 metric** — `itk::ImpactImageToImageMetricv4` plugs straight into
  `itk::ImageRegistrationMethodv4` and any v4 optimizer; only the comparison changes.
- **Torch-backed dense registration** — a self-contained ConvexAdam-style coarse→fine pipeline,
  exposed as ITK filters, refined on GPU with `torch::optim::Adam`.
- **A deep-learning inference engine for ITK** — `itk::ImageToFeaturesMap` runs *any* TorchScript
  model patch-wise (segmentation, synthesis, denoising, …): image in, `itk::VectorImage` out.
- **Python & C++, CPU & CUDA** — one small wheel that reuses the LibTorch inside your installed
  `torch`; the same core also powers the elastix plugin.

## Overview

**ITKImpact** brings the **IMPACT** ecosystem into the heart of [ITK](https://itk.org): an
official ITK remote module that makes **anatomical comparison in the deep-feature space of
pretrained models** a first-class ITK capability, instead of comparing images at the
intensity level.

The same anatomy looks very different across modality (CT / MR / CBCT), contrast, noise, and
artifacts, so a pixel-wise intensity comparison is unreliable. The internal features of a
pretrained model — a segmentation backbone especially — make anatomical structures stand out
and attenuate artifacts, separating *anatomy* (shapes, structure, spatial organization) from
*appearance* (intensity, contrast, noise). Comparing images there stays stable when the
appearance changes — the common thread of the whole IMPACT ecosystem.

**IMPACT** (*Image Metric with Pretrained model-Agnostic Comparison for Transmodality
registration*) is **model-agnostic**: any model mapping an image to features works — a
`TotalSegmentator` / `nnU-Net` backbone, `SAM`, `DINOv2`, MIND descriptors, a self-supervised
encoder — once exported to TorchScript. IMPACT is already an official metric in
[elastix](https://github.com/SuperElastix/elastix); this module puts the *shared core* inside
ITK, so the ITK-native tools and the [**ImpactElastix**](https://github.com/vboussot/ImpactElastix)
plugin build on one implementation.

### The IMPACT ecosystem

Three layers, from the shared foundation up to the applications:

1. **Core — anatomy comparison.** The framework-neutral foundation: **load** a TorchScript
   model (`itk::ImpactModelConfiguration`), **extract** dense feature maps (`itk::ImageToFeaturesMap`),
   and **compare** them with differentiable distances — L1, L2, NCC, cosine, L1-cosine,
   dot-product, Dice (`ImpactLoss.h`). Runs on LibTorch (CPU/CUDA) with ITK images as the
   boundary (`itk::ImageToTensorFilter` / `itk::TensorToImageFilter`). It depends only on ITK
   and LibTorch, and is the backend shared with **ImpactElastix**.

   > **More than features — a deep-learning inference engine for ITK.**
   > `itk::ImageToFeaturesMap` is really a **patch-based TorchScript inference engine**: it tiles
   > the image, runs *any* TorchScript model on each patch (CPU/CUDA, mixed precision), blends the
   > overlaps, and returns the result as an `itk::VectorImage`. Feature extraction for comparison
   > is just one use — the same class runs **segmentation, image synthesis / modality translation,
   > denoising, super-resolution**, any image→image or image→tensor model — so it doubles as a
   > general model-inference filter you can drop into ITK pipelines.

2. **ITK metric — IMPACT-Reg for the v4 framework.** `itk::ImpactImageToImageMetricv4`, a
   drop-in semantic similarity metric for `itk::ImageRegistrationMethodv4` and any
   `itk::*Optimizerv4`. The registration engine stays standard; only the comparison changes.

3. **Registration framework — Torch-backed dense registration.** A self-contained
   [ConvexAdam](https://github.com/multimodallearning/convexAdam)-style pipeline (coarse
   discrete initialization → GPU Adam refinement), exposed as ITK filters but driven by
   *anatomical features* rather than intensities, kept in a single autograd graph for speed.

### Pretrained models

You supply the TorchScript feature extractor. Ready-to-use models are on Hugging Face —
[**VBoussot/impact-torchscript-models**](https://huggingface.co/VBoussot/impact-torchscript-models):
**TotalSegmentator**, **MRSegmentator**, **SAM 2.1**, **DINOv2**, **Anatomix**, and a
TorchScript **MIND** descriptor. The best model / layer / distance is problem-dependent (see
the paper's ablations).

## Installation

### Python

```bash
pip install itk-impact torch
```

The wheel does **not** bundle LibTorch: it links the libtorch that ships inside the `torch`
package, so a single small wheel inherits **CPU or GPU from whichever torch you installed** —
install a CUDA build (`pip install torch --index-url https://download.pytorch.org/whl/cuXXX`)
plus a matching NVIDIA driver for GPU execution, or the default CPU torch otherwise. The torch
version is ABI-coupled to the wheel; `pip` enforces the compatible range. Because the loader
resolves libtorch from the installed torch, `import torch` before the IMPACT filters if you do
not otherwise import it (KonfAI already does).

### C++ (from source)

`itk-impact` is a standard [ITK remote module](https://github.com/InsightSoftwareConsortium/ITKModuleTemplate),
with the one extra dependency of **LibTorch**. By default `find_package(Torch)` is auto-located
from the installed `torch` Python package (`torch.utils.cmake_prefix_path`) — just
`pip install torch` first. Build it against an existing ITK build:

```bash
git clone https://github.com/InsightSoftwareConsortium/ITKIMPACT
cmake -B ITKIMPACT-build -S ITKIMPACT \
  -DCMAKE_BUILD_TYPE=Release \
  -DITK_DIR=/path/to/ITK-build
cmake --build ITKIMPACT-build -j
```

To use a manually downloaded LibTorch C++ distribution instead of the pip package, pass
`-DCMAKE_PREFIX_PATH=/path/to/libtorch` (it takes precedence over the auto-detection). Build it
inside the ITK source tree by enabling `-DModule_Impact=ON`; with `-DITK_WRAP_PYTHON=ON` this
also produces the Python wrapping.

### Python (from source)

Installing from a checkout compiles the module, so it needs what a C++ build needs:

```bash
export ITK_DIR=/path/to/ITK-build          # configured with -DITK_WRAP_PYTHON=ON
pip install -e /path/to/ITKIMPACT
```

**LibTorch is handled for you.** `torch` is a build requirement, so pip provisions it in its
build environment; a plain `cmake` invocation installs the CPU build into the build tree if the
package is missing, never into your Python. Pass `-DTorch_DIR=<prefix>/share/cmake/Torch` to use
a specific one, such as the Debug LibTorch distribution an MSVC Debug build needs.

**ITK is not, and cannot be.** The `itk` wheels ship the built modules only — no CMake
configuration and no wrapping infrastructure — so nothing can be fetched from PyPI to build
against. Point `ITK_DIR` at an ITK build tree, through the environment as above or with
`--config-settings=cmake.define.ITK_DIR=...`; it must be wrapping-enabled
(`-DITK_WRAP_PYTHON=ON`) to produce the Python bindings, and built for the same Python. If you
only want to *use* the module, prefer the released wheel — `pip install itk-impact` needs none
of this.

## The Torch registration pipeline

Layer 3 aligns images by their anatomical features in two stages — a coarse discrete
initializer, then a GPU Adam refinement:

```
fixed image ─┐
moving image ┼─▶ itk::ImpactCoarseRegistration ─▶ initial displacement field
             │     (coarse: discrete cost volume +
             │      coupled-convex global regularization)
             └─▶ itk::ImpactFineRegistration ──▶ refined displacement field
                   (fine: grid_sample warp + IMPACT
                    feature loss + diffusion reg, Adam)
```

- **`itk::ImpactCoarseRegistration`** — coarse stage. A discrete SSD cost volume over a dense
  displacement window on a pooled coarse grid, coupled-convex global regularization, then
  upsampling to a full-resolution field. Robust to large misalignments; runs on raw
  intensities or any IMPACT model's features; 2D and 3D.
- **`itk::ImpactFineRegistration`** — fine stage. Holds the field as a GPU leaf tensor, warps
  the moving image/features with `grid_sample`, and minimizes a similarity loss (intensity MSE
  or IMPACT feature loss) plus a diffusion regularizer with `torch::optim::Adam` — all on
  device, no per-iteration CPU↔GPU round trip. Optional low-resolution control grid
  (`GridShrinkFactor`) and PCA channel reduction. `BSplineGridOn()` makes the field a cubic
  B-spline, elastix's transform: the coefficients of an `itk::BSplineTransform` that
  `BSplineTransformInitializer` lays over the fixed image with a cell per control cell, which
  `GetBSplineTransform()` returns, whole or by regions.
- **By regions (out of core).** With `SetRegionSize(n)` the fine stage never reads an image whole:
  it reads boxes of `n` voxels through the images' own pipelines (an `itk::ImageFileReader` with
  `UseStreamingOn()`, or an image in memory, same code) and holds the control grid alone on the
  device. One pass over the boxes pools each image's features to the control grid; when the pooled
  maps fit `ResidentFeatureBudget` (half the free device memory by default) every iteration
  compares them whole, the dense run on them; otherwise they stay, with the control grid and the
  optimizer's state, in files of `ScratchDirectory` mapped to memory (give a directory on a disk for
  an image larger than the memory), and every iteration steps every cell, by bricks of boxes sized
  to the device (`BrickBytes`, the most bytes a step holds there). Either way the images are read once and the field is the
  whole-image run's, to float precision. `SetRegionsPerIteration(R)` steps, at every iteration, the
  cells of `R` boxes drawn at random (afresh each time, from `Seed`), each with the whole grid's
  gradient on its cells: an iteration then costs and holds what its boxes ask, whatever the image,
  and the field tends to the same limit as the iterations grow. `SetMovingTransform` applies a
  transform (an affine, a coarser pass's field) to the moving side outside the optimization;
  `GetControlGridTransform()` is the result on the control grid, `GetOutput()` the dense field,
  produced for the region requested of it (stream it to a writer). With the maps in mapped files
  that control grid is a mapped file too, kept by the field it backs, and the initial field is read
  by regions: nothing held in memory grows with the image. Static mode, point-wise distances
  and feature layers at the image's resolution (MIND) or a whole number of voxels coarser, no coarser
  than the control cells; the caller keeps its readers alive.
- **The coarse stage by regions.** `SetRegionSize(n)` on `ImpactCoarseRegistration` reads the pair the same
  way: one pass over the boxes (each with its halo, the moving image brought onto the fixed grid region by
  region) extracts the features and pools them to the coarse grid; the cost volume
  is then built by boxes of that grid, each within `CostBoxBytes`, never whole, and the coupled-convex
  iterations and the inverse consistency run on the pooled maps. When those fit `ResidentFeatureBudget` they
  stay on the device; otherwise they stay, with the fields of the solve and the coarse grid, in files of
  `ScratchDirectory` mapped to memory, and every step goes by those boxes with the cells around each that it
  reads: nothing held in memory then grows with the image. `SetMovingTransform` reads the moving image
  through an affine pre-alignment. The field is the whole-image run's to float precision for a model whose
  features are local; the shipped MIND bounds its variance by an image-wide mean (`mind_var_mean`), so its
  region features differ slightly where that bound binds (on the test CT pair the coarse grids differ by
  0.01 mm on average). `GetCoarseGridTransform()` is it on the coarse grid, `GetOutput()` the dense field for the
  region requested.

Both output a geometry-correct `itk::DisplacementFieldTransform` (physical millimetres,
fixed→moving); the ITK↔Torch axis/units/direction conventions are handled internally.

## Quick start (Python)

```python
import itk

ImageType = itk.Image[itk.F, 3]
fixed  = itk.imread("fixed.mha",  itk.F)
moving = itk.imread("moving.mha", itk.F)

# Stage 1 — coarse initialization (intensity SSD cost volume)
coarse = itk.ImpactCoarseRegistration[ImageType, ImageType].New()
coarse.SetFixedImage(fixed)
coarse.SetMovingImage(moving)
coarse.SetGridSpacing(4)
coarse.SetDisplacementHalfWidth(5)
coarse.SetDevice("cuda:0")          # or "cpu"
coarse.Update()

# Stage 2 — fast Adam refinement on IMPACT features
cfg = itk.ImpactModelConfiguration("features_model.pt", 3, 1,
                             [0, 0, 0], [1.0, 1.0, 1.0], [0, 0, 0], [True, False], False)
fine = itk.ImpactFineRegistration[ImageType, ImageType].New()
fine.SetFixedImage(fixed)
fine.SetMovingImage(moving)
fine.SetDevice("cuda:0")
fine.SetInitialDisplacementField(coarse.GetDisplacementField())  # warm start
fine.AddModelConfiguration(cfg)
fine.SetDistance(["L2"])            # per-layer loss: L1, L2, NCC, Cosine, Dice, ...
fine.SetNumberOfIterations(100)
fine.SetLearningRate(0.1)
fine.SetRegularizationWeight(1.0)
fine.Update()

field     = fine.GetDisplacementField()           # itk.Image[itk.Vector[itk.F,3],3]
transform = fine.GetDisplacementFieldTransform()   # ready for itk.ResampleImageFilter
warped    = fine.GetWarpedMovingImage()
```

Leaving the model configuration empty makes both filters use a raw-intensity (MSE/SSD)
similarity instead of features. See [`examples/`](examples/) for the runnable scripts below
(C++ and Python).

## Examples

Runnable scripts in [`examples/`](examples/), each shown below on clinical data (an abdominal
CT, and a CT–MR pair). Everything runs from Python — no `import torch`. The
[examples README](examples/README.md) walks through each one with the code.

### 1. Inference engine — [`ImpactInferenceExample.py`](examples/ImpactInferenceExample.py)

`itk.ImageToFeaturesMap` turns any patch-based TorchScript model into an ITK filter. A single
forward pass exposes the whole hierarchy, so one run of a TotalSegmentator network yields both
a mid-level **feature map** and the final **segmentation** — the layers you keep are chosen by
the `layersMask`. Patch tiling with blended overlap keeps memory bounded on full volumes.

![Inference: CT, feature map (PCA-RGB), segmentation](examples/images/example-inference.png)

The last layer is a stack of class logits, so an arg-max over the channel axis is the label map.
Reassembly follows nnU-Net's, so the result matches what TotalSegmentator produces itself
(macro Dice 0.889 against the official tool on this case).

![Segmentation: axial, coronal and sagittal views of 20 organs](examples/images/example-segmentation.png)

### 2. Similarity metric — [`ImpactMetricExample.py`](examples/ImpactMetricExample.py)

`itk.ImpactImageToImageMetricv4` compares images through features rather than intensities, and
plugs straight into `itk.ImageRegistrationMethodv4`. Driven by the modality-invariant MIND
descriptor with an NCC distance, it takes back a known 12 mm / 4° **CT↔MR** misalignment on an
abdominal pair — organ Dice 0.225 → 0.355, of the 0.422 the pair reaches perfectly aligned.
Overlaying the CT's edges on the MR makes the alignment easy to check.

![Metric v4: MR, CT, before, after](examples/images/example-metricv4.png)

### 3. ConvexAdam deformable — [`ImpactConvexAdamExample.py`](examples/ImpactConvexAdamExample.py)

`itk.ImpactCoarseRegistration` builds a coarse displacement field from a cost volume, then
`itk.ImpactFineRegistration` refines it with Adam on the same features — a dense, multi-modal
deformable registration entirely on the GPU. On the same pair it reaches Dice 0.465 in 3 s,
past what a rigid transform can do, because the field also takes up the deformation between
the two acquisitions.

![ConvexAdam: MR, before, after, displacement](examples/images/example-convexadam.png)

## Quick start (C++)

```cpp
using ImageType = itk::Image<float, 3>;

auto coarse = itk::ImpactCoarseRegistration<ImageType>::New();
coarse->SetFixedImage(fixed);
coarse->SetMovingImage(moving);
coarse->SetGridSpacing(4);
coarse->SetDisplacementHalfWidth(5);
coarse->SetDevice("cuda:0");
coarse->Update();

auto fine = itk::ImpactFineRegistration<ImageType>::New();
fine->SetFixedImage(fixed);
fine->SetMovingImage(moving);
fine->SetDevice("cuda:0");
fine->SetInitialDisplacementField(coarse->GetDisplacementField());
itk::ImpactModelConfiguration cfg("features_model.pt", 3, 1, {0,0,0}, {1,1,1}, {0,0,0}, {true,false}, false);
fine->AddModelConfiguration(cfg);
fine->SetDistance({"L2"});
fine->SetNumberOfIterations(100);
fine->Update();

auto * transform = fine->GetDisplacementFieldTransform();
```

## Components

| Layer | Class / file | Role |
|---|---|---|
| Core | `itk::ImpactModelConfiguration` | Configures and loads a TorchScript feature model. |
| Core | `itk::ImageToFeaturesMap` | Patch-based TorchScript inference engine (tiling, overlap blending, PCA): dense feature maps — or any model output (segmentation, synthesis, denoising…). |
| Core | `itk::ImageToTensorFilter` / `itk::TensorToImageFilter` | ITK image ↔ `torch::Tensor` bridge. |
| Core | `ImpactLoss.h` (`itk::Impact`) | Differentiable feature losses: L1, L2, NCC, Cosine, L1Cosine, Dice, all positive and 0 at a perfect match. |
| Metric | `itk::ImpactImageToImageMetricv4` | Semantic similarity metric for the ITK v4 framework. |
| Registration | `itk::ImpactCoarseRegistration` | ConvexAdam-style coarse discrete initializer (stage 1). |
| Registration | `itk::ImpactFineRegistration` | Torch-backed Adam dense registration (fine stage). |

## Dependencies

- **ITK** (the metric uses the v4 registration framework).
- **LibTorch** (the C++ PyTorch distribution), built with the matching CUDA toolkit for GPU
  support. Found via `find_package(Torch)`; every client links LibTorch.
- A **pretrained feature model exported to TorchScript** (`.pt`) for the feature modes (not
  needed for the raw-intensity modes) —
  [ready-to-use models](https://huggingface.co/VBoussot/impact-torchscript-models).

The public, Python-wrapped headers are intentionally free of any LibTorch include (torch state
lives behind opaque handles), so the Python bindings build without exposing `torch::*`.

## Notes

- Devices: `"cpu"`, `"cuda"`, `"cuda:0"`, … via `SetDevice`.
- GPU memory takes care of itself. In Jacobian mode the metric measures what one patch costs
  at initialisation and runs the samples in batches of as many patches as fit; a batch that
  still fails is halved and replayed. `BatchSize` on the v4 metric is only a cap. In Static
  mode a patch size of `0` runs the whole image, and an image that does not fit is split along
  its largest axis until it does. See `itkImpactBatchBudget.h`.
- Speed. `ImpactMetric.OnlineModeRunsTheModelsOnceABatch` counts how often the online mode runs
  the models, a cost no machine changes. `benchmarks/ab.sh BUILD_DIR REF [REV]` times two
  revisions side by side on one machine, busy or not. The metric runs each of its threads on one
  OpenMP thread; with a single work unit on a busy machine, `OMP_NUM_THREADS=1` does the same.
- Displacement fields are `itk::Image<itk::Vector<float, N>, N>`.
- The feature path runs each model once on the whole volume and warps the resulting feature
  maps; layers may be coarser than the input and are handled at their native (possibly
  downsampled) resolution, without ever upsampling the features.

## References

If you use IMPACT, please cite the paper ([arXiv:2503.24121](https://arxiv.org/abs/2503.24121)):

```bibtex
@article{boussot2025impact,
  title   = {IMPACT: A Generic Semantic Loss for Multimodal Medical Image Registration},
  author  = {Boussot, Valentin and H{\'e}mon, C{\'e}dric and Nunes, Jean-Claude and
             Dowling, Jason and Rouz{\'e}, Simon and Lafond, Caroline and
             Barateau, Ana{\"i}s and Dillenseger, Jean-Louis},
  journal = {arXiv preprint arXiv:2503.24121},
  year    = {2025}
}
```

The IMPACT ecosystem:

- **Paper:** [arXiv:2503.24121](https://arxiv.org/abs/2503.24121)
- **Reference implementation (PyTorch):** [vboussot/ImpactLoss](https://github.com/vboussot/ImpactLoss)
- **elastix integration:** [vboussot/ImpactElastix](https://github.com/vboussot/ImpactElastix)
- **Pretrained TorchScript models:** [VBoussot/impact-torchscript-models](https://huggingface.co/VBoussot/impact-torchscript-models)

Applications built on IMPACT:

- **3D Slicer extension** — [vboussot/SlicerImpactReg](https://github.com/vboussot/SlicerImpactReg): multimodal registration with the IMPACT metric, directly in 3D Slicer.
- **KonfAI CLI** — [vboussot/KonfAI](https://github.com/vboussot/KonfAI) (PyPI [`impact_reg_konfai`](https://pypi.org/project/impact_reg_konfai/)): ready-to-run IMPACT-Reg registration presets in the KonfAI framework.
