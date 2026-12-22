/*=========================================================================
 *
 *  Copyright NumFOCUS
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *         https://www.apache.org/licenses/LICENSE-2.0.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *=========================================================================*/
#ifndef itkImpactFineRegistration_h
#define itkImpactFineRegistration_h

// Torch-free public header so castxml can parse it and it is exposable to Python (WrapITK),
// like itkImpactModelConfiguration.h and itkImpactImageToImageMetricv4.h. All torch state (the
// displacement-field leaf tensor, the grid_sample warp, the IMPACT feature loss and the
// torch::optim::Adam loop) lives in the .hxx, included only when ITK_MANUAL_INSTANTIATION
// is undefined.

#include <itkImageSource.h>
#include <itkImage.h>
#include <itkVector.h>
#include <itkDisplacementFieldTransform.h>
#include <itkBSplineTransform.h>
#include <itkTransform.h>
#include <itkImpactModelConfiguration.h>
#include <itkImpactLossNormalization.h>

#include <string>
#include <vector>

namespace itk
{

/** \class ImpactFineRegistration
 *
 * \brief Fast dense displacement-field registration refined with a Torch-backed Adam
 * optimizer (stage 2): ConvexAdam's instance optimization.
 *
 * With the authors' settings (one MIND layer, L2, no loss normalization, GridShrinkFactor 2, three smoothing
 * passes, 79 steps for their 80 iterations, a learning rate of 2 voxels, a regularization weight of 1.25) on a
 * pair without masks, it is their algorithm, down to their grid conventions, the scale of their sampling grid
 * included: the control field is divided by (n - 1)/2 cells where the grid counts n/2, so the field returned is
 * (n - 1)/n of the displacement that was matched. test/itkImpactConvexAdamParityTest.py compares the two.
 *
 * Self-contained ITK filter: takes a fixed and a moving image (plus an optional initial
 * displacement field as a warm start) and produces a dense displacement field mapping the
 * fixed domain onto the moving image (fixed \f$\to\f$ moving, physical millimetres, ITK
 * \f$x,y,z\f$ component order). The heavy computation runs entirely with LibTorch: the field
 * is a GPU-resident leaf tensor, the moving image is warped with \c grid_sample, a similarity
 * loss and a diffusion (smoothness) regularizer are evaluated, and \c torch::optim::Adam steps
 * the field in place. No per-voxel C++ loop and no per-iteration CPU/GPU round trip.
 *
 * The similarity term is pluggable: with no model configuration it compares raw intensities
 * (MSE); with IMPACT model configurations it compares deep features from the pretrained
 * TorchScript models (reusing the \c ImpactModelConfiguration / loss vocabulary of
 * ImpactImageToImageMetricv4).
 *
 * ITK convention handling (axis reversal between ITK \f$x,y,z\f$ and the torch \f$z,y,x\f$
 * tensor layout, voxel\f$\to\f$millimetre scaling, rotation by the fixed-image direction
 * cosines) is internal; callers only see ITK images and a standard
 * itk::DisplacementFieldTransform.
 *
 * \ingroup Impact
 */
template <typename TFixedImage, typename TMovingImage = TFixedImage>
class ITK_TEMPLATE_EXPORT ImpactFineRegistration
  : public ImageSource<Image<Vector<float, TFixedImage::ImageDimension>, TFixedImage::ImageDimension>>
{
public:
  ITK_DISALLOW_COPY_AND_MOVE(ImpactFineRegistration);

  static constexpr unsigned int ImageDimension = TFixedImage::ImageDimension;

  // Float displacement field: sub-voxel precision is unaffected, it is the ITK-idiomatic
  // displacement-field precision, and (unlike Vector<double>) its ImageSource base is wrapped,
  // so the filter is exposable to Python.
  using VectorType = Vector<float, ImageDimension>;
  using DisplacementFieldType = Image<VectorType, ImageDimension>;

  using Self = ImpactFineRegistration;
  using Superclass = ImageSource<DisplacementFieldType>;
  using Pointer = SmartPointer<Self>;
  using ConstPointer = SmartPointer<const Self>;

  itkNewMacro(Self);
  itkOverrideGetNameOfClassMacro(ImpactFineRegistration);

  using FixedImageType = TFixedImage;
  using MovingImageType = TMovingImage;
  using DisplacementFieldTransformType = DisplacementFieldTransform<float, ImageDimension>;
  using BSplineTransformType = BSplineTransform<double, ImageDimension, 3>;
  using WarpedImageType = Image<float, ImageDimension>;

  /** Set/Get the fixed image. Its grid (size, spacing, origin, direction) defines the
   * domain of the output displacement field. */
  void
  SetFixedImage(const FixedImageType * image);
  itkGetConstObjectMacro(FixedImage, FixedImageType);

  /** Set/Get the moving image to be registered onto the fixed image. */
  void
  SetMovingImage(const MovingImageType * image);
  itkGetConstObjectMacro(MovingImage, MovingImageType);

  /** Optional masks (a voxel is in where the mask is not 0), each on its image's grid or brought onto the fixed grid by
   * nearest neighbour (by regions, region by region, the moving one through MovingTransform); absent, the whole image
   * counts, at no cost. As in the FireANTs engine, a voxel counts where the fixed mask and the moving mask warped by
   * the current field both hold (>= 0.5), on the grid each distance compares: every distance's terms are averaged
   * over those voxels only (NCC correlates them, LNCC averages its local terms there), in Static and Jacobian mode;
   * the sampled modes draw their points in the fixed mask and keep those the warped moving mask holds. */
  using MaskImageType = Image<unsigned char, ImageDimension>;
  itkSetConstObjectMacro(FixedMask, MaskImageType);
  itkGetConstObjectMacro(FixedMask, MaskImageType);
  itkSetConstObjectMacro(MovingMask, MaskImageType);
  itkGetConstObjectMacro(MovingMask, MaskImageType);

  /** Set/Get an optional initial displacement field used as a warm start (e.g. the output
   * of an affine or a ConvexAdam-style discrete stage). Must be defined on the fixed grid. */
  itkSetObjectMacro(InitialDisplacementField, DisplacementFieldType);
  itkGetConstObjectMacro(InitialDisplacementField, DisplacementFieldType);

  /** \name IMPACT feature-loss configuration (mirrors ImpactImageToImageMetricv4).
   * Leaving the model configuration empty selects the intensity (MSE) similarity. */
  /** @{ */
  itkSetMacro(FixedModelsConfiguration, std::vector<ImpactModelConfiguration>);
  itkGetConstReferenceMacro(FixedModelsConfiguration, std::vector<ImpactModelConfiguration>);
  itkSetMacro(MovingModelsConfiguration, std::vector<ImpactModelConfiguration>);
  itkGetConstReferenceMacro(MovingModelsConfiguration, std::vector<ImpactModelConfiguration>);

  void
  SetModelsConfiguration(const std::vector<ImpactModelConfiguration> & configuration)
  {
    this->SetFixedModelsConfiguration(configuration);
    this->SetMovingModelsConfiguration(configuration);
  }
  void
  AddModelConfiguration(const ImpactModelConfiguration & configuration)
  {
    m_FixedModelsConfiguration.push_back(configuration);
    m_MovingModelsConfiguration.push_back(configuration);
    this->Modified();
  }

  itkSetMacro(Distance, std::vector<std::string>);
  itkGetConstReferenceMacro(Distance, std::vector<std::string>);
  /** Divide each layer's loss by its value at the stage's first iteration, so every layer starts at 1
   * and LayersWeight weighs comparable quantities (see Impact::LossNormalization). Default on. */
  itkSetMacro(NormalizeLosses, bool);
  itkGetConstMacro(NormalizeLosses, bool);
  itkBooleanMacro(NormalizeLosses);
  itkSetMacro(LayersWeight, std::vector<float>);
  itkGetConstReferenceMacro(LayersWeight, std::vector<float>);
  /** Per kept layer, the number of its channels the loss compares, drawn at random at every iteration from
   * the seeded generator (0 or a missing entry = all), as the metric's SubsetFeatures. */
  itkSetMacro(SubsetFeatures, std::vector<unsigned int>);
  itkGetConstReferenceMacro(SubsetFeatures, std::vector<unsigned int>);
  /** Side of the window the "LNCC" distance correlates each channel over, in voxels of the fixed image: on a
   * feature map pooled along some axes, the odd number of the map's voxels nearest that length along each. Odd;
   * default 5. */
  itkSetMacro(LNCCKernel, unsigned int);
  itkGetConstMacro(LNCCKernel, unsigned int);
  /** Share of the voxels the feature similarity reads at every iteration, drawn anew at random from the seeded
   * generator, as the metric draws its points (1 = every voxel, the default). In (0, 1]; point-wise distances and
   * NCC only (LNCC reads whole maps).
   * - Static mode: that share of each feature layer's voxels; only the drawn points are warped, so an iteration
   *   costs that share of a full one.
   * - Jacobian mode, elastix's scheme: that share of the fixed voxels, of which the points whose every model patch
   *   fits in the image are kept (elastix's SampleCheck). Each model runs on its patch (PatchSize, its receptive
   *   field: strictly positive on every model axis) around every point, cut in the fixed image and in the moving
   *   image as the field warps it -- a 2D model on a plane drawn for each point, as the metric's PatchPlane --, and
   *   its layers' centre voxels are compared. The whole images are never run through the network. */
  itkSetMacro(SamplingPercentage, double);
  itkGetConstMacro(SamplingPercentage, double);
  /** Jacobian mode with SamplingPercentage < 1: most patches one forward takes, as the metric's BatchSize, bounded
   * further by what the device holds (itkImpactBatchBudget.h); 0 (the default) = that bound alone, every point at
   * once on the CPU. A batch that runs out of device memory is replayed at half the size. */
  itkSetMacro(BatchSize, unsigned int);
  itkGetConstMacro(BatchSize, unsigned int);
  itkSetMacro(PCA, std::vector<unsigned int>);
  itkGetConstReferenceMacro(PCA, std::vector<unsigned int>);
  /** @} */

  /** Set/Get the torch device ("cpu", "cuda", "cuda:0", ...). */
  itkSetMacro(Device, std::string);
  itkGetConstReferenceMacro(Device, std::string);

  /** Set/Get the manual random seed used for any stochastic feature subsetting. */
  itkSetMacro(Seed, unsigned int);
  itkGetConstMacro(Seed, unsigned int);

  /** \name Adam / displacement-field optimization parameters.
   * The control grid, its step and its smoothing are counted in voxels of the fixed image, the same number along
   * every axis whatever its spacing, as ConvexAdam counts them. */
  /** @{ */
  /** Number of Adam steps (default 80). ConvexAdam returns the field its last iteration evaluates, before that
   * iteration's step: its selected_niter iterations are selected_niter - 1 steps here. */
  itkSetMacro(NumberOfIterations, unsigned int);
  itkGetConstMacro(NumberOfIterations, unsigned int);
  /** Adam learning rate, in voxels: a step moves up to LearningRate voxels along every axis (default 1.0). */
  itkSetMacro(LearningRate, double);
  itkGetConstMacro(LearningRate, double);
  itkSetMacro(Beta1, double);
  itkGetConstMacro(Beta1, double);
  itkSetMacro(Beta2, double);
  itkGetConstMacro(Beta2, double);
  /** Adam's epsilon (default 1e-8), against the gradient per control cell, as ConvexAdam's, whose parameters count
   * cells: divided by GridShrinkFactor against the gradient per voxel this filter steps. */
  itkSetMacro(Epsilon, double);
  itkGetConstMacro(Epsilon, double);
  /** Weight of the diffusion regularizer: the mean squared gradient of the (smoothed) displacement in voxels per
   * voxel, summed over the axes, as ConvexAdam's (default 1.25). */
  itkSetMacro(RegularizationWeight, double);
  itkGetConstMacro(RegularizationWeight, double);
  /** Low-resolution control-grid shrink factor: the field is optimized on a grid GridShrinkFactor times coarser
   * than the image along every axis (ConvexAdam's grid_sp_adam) and upsampled to full resolution each iteration --
   * faster on large volumes and adds regularity. Default 1 (full resolution). */
  itkSetMacro(GridShrinkFactor, unsigned int);
  itkGetConstMacro(GridShrinkFactor, unsigned int);
  /** Number of 3x3x3 average-pool smoothing passes applied to the control grid each iteration
   * (B-spline-like control-point smoothing), in control cells. Default 0. */
  itkSetMacro(ControlGridSmoothingIterations, unsigned int);
  itkGetConstMacro(ControlGridSmoothingIterations, unsigned int);
  /** Parametrize the field by a cubic B-spline, elastix's transform, rather than by the cells of the control grid:
   * the coefficients of ITK's BSplineTransform over the fixed image, on the lattice BSplineTransformInitializer lays
   * with as many cells as the control grid along every axis (its nodes three more), indexed along the image's axes. The
   * loss and the regularizer read the field at the cells' centres, the output at the voxels, and GetBSplineTransform()
   * returns it. The basis smooths the field: ControlGridSmoothingIterations must be 0. Default off. */
  itkSetMacro(BSplineGrid, bool);
  itkGetConstMacro(BSplineGrid, bool);
  itkBooleanMacro(BSplineGrid);
  /** In feature mode, re-extract the moving feature maps from the currently-warped moving image
   * every this many Adam iterations. Helps large deformations, where warping a precomputed feature
   * map diverges from the features of the warped image. <= 0 extracts once (disabled). Default -1. */
  itkSetMacro(FeatureMapUpdateInterval, int);
  itkGetConstMacro(FeatureMapUpdateInterval, int);

  /** Feature-mode strategy, mirroring itk::ImpactImageToImageMetricv4's "Static"/"Jacobian" modes:
   * - "Static" (default): the moving features are extracted once and WARPED each iteration
   *   (grid_sample of a frozen feature map). Fast, and exact for a LOCAL descriptor (MIND) where
   *   F(warp(I)) == warp(F(I)).
   * - "Jacobian": every iteration warps the moving IMAGE by the field and RE-EXTRACTS the features
   *   through the network with autograd, so the loss is the true F(warp(I)) and its gradient carries
   *   the network term d(feature)/d(displacement) -- needed for a non-local backbone (SAM), whose
   *   warped feature map is not the feature of the warped image.
   * (The metric's "Jacobian" samples per-point patches; here, on the dense field, it re-extracts the
   * whole warped image -- same principle, differentiating the similarity through the model.) With RegionSize the
   * Jacobian mode re-extracts the moving features a unit of the grid at a time, never the whole image. */
  itkSetMacro(Mode, std::string);
  itkGetConstReferenceMacro(Mode, std::string);
  /** "Jacobian" mode with a model of lower dimension than the image (a 2D model on a volume): number of
   * slices extracted per autograd chunk, to bound peak memory -- the per-voxel feature loss decomposes
   * over the slices, so chunk gradients accumulate into the field. The slices run along one image axis
   * drawn at random (from Seed) at every iteration, the fixed features of each axis extracted once, so
   * the network sees the anatomy in the three orientations over the iterations. 0 = whole volume in one
   * graph. Default 32. */
  itkSetMacro(FeatureChunkSize, unsigned int);
  itkGetConstMacro(FeatureChunkSize, unsigned int);
  /** @} */

  /** \name Region sampling: an out-of-core run.
   * With RegionSize > 0 the images are never read whole: one pass reads them by boxes of the fixed grid, each
   * RegionSize voxels a side (rounded to whole cells of the control grid), with the region of the
   * moving image each reads, through the images' own pipelines (SetRequestedRegion then Update: an
   * itk::ImageFileReader with UseStreamingOn reads those regions alone; an image in memory serves them from its
   * buffer), and keeps their features pooled to the control grid. The iterations read no image in Static mode, save to
   * refresh the moving maps (FeatureMapUpdateInterval). Where the pooled maps do not fit the device they stay in files
   * of ScratchDirectory mapped to memory, with the control grid and the optimizer's state, and an iteration steps every
   * cell, as the whole-image run does, by bricks of boxes brought to the device one at a time; one the fixed mask does
   * not reach costs its share of the regularizer alone. A
   * brick's loss is the dense loss restricted to its cells, weighed by its share of the cells that count (those the
   * masks keep, the moving one where the field reads it: they are counted over the grid before the bricks are stepped),
   * with the regularizer's differences whose first cell lies in it. Both routes reproduce the whole-image run.
   * RegionsPerIteration steps instead, at every iteration, the cells of that many boxes drawn at random: what an
   * iteration costs and holds then follows those boxes, not the image. With SamplingPercentage < 1, Static mode reads
   * at every iteration each cell with that chance, drawn by a hash of the cell's number on the grid, the iteration and
   * Seed: every unit and every pass of an iteration draw the same cells, as many on average as the whole-image run
   * draws, though not the same ones.
   * Point-wise distances; LNCC, whose windows a unit takes on its cells and half the widest window around them,
   * keeping the terms of its own; NCC and OrganDice, statistics over all the points, from their sums gathered over
   * every unit at every iteration without the graph (with RegionsPerIteration too, a pass over the grid), of whose
   * gradient each unit's step takes its part; feature layers at the image's resolution (MIND) or a whole number of
   * voxels coarser, no coarser than the control cells (a region then starts on the
   * layer's lattice). PCA in Static mode: each layer's basis fitted on the fixed features of every voxel from their
   * sums gathered by one more pass over the boxes, each image's maps centred by its own features' mean and projected on
   * it as they are pooled. In the Jacobian mode a swept model's basis is fitted so for each axis it sweeps, on the
   * slices PcaSlices reads, and its moving features centred by their own slices' mean at every iteration (a pass
   * without the graph); on patches the basis is fitted at every iteration on its points, both sides centred by their
   * mean over them (a pass gathers their sums); the dense mode fits it as Static mode, its moving features centred by
   * their mean over every voxel at every iteration (a pass without the graph, as the whole-image run detaches that
   * mean). A model that resamples the image to its voxel size runs
   * on its own grid: a box's samples of it, those its cells' layers read, resampled from the image's region they lie in
   * as ResampleToVoxelSize resamples the whole image (the corners aligned), its layers pooled over that grid's windows
   * as the whole-image run pools them; every model on one grid, no coarser than the cells (in Static mode a model of
   * one dimension fewer too; the swept Jacobian mode, which compares slices index by index, takes none).
   * In Static mode a model that normalises by its input's statistics (its norm_count and norm_input methods: TS's
   * instance normalisations, MIND's bound on its variance) takes those of the whole image, gathered over the boxes by
   * one pass a normalisation, so that a box is normalised as the image is; in the Jacobian mode every region keeps its
   * own. In Static mode a model of one dimension fewer runs on a box slice by slice along the axis closest to
   * head-feet, as the whole-image run sweeps it, its maps pooled to the cells along every axis (with PCA, fitted and
   * centred on the slices PcaSlices reads). FeatureMapUpdateInterval pools the moving maps again, a box at a time, from
   * the moving image the field warps (with PCA, after a pass that takes their new mean). The Jacobian mode keeps the
   * fixed features pooled to the cells, as Static mode, and at every iteration takes each unit (a brick, or a box
   * drawn) on its own: the field interpolated at the voxels of its cells and RegionHalo around them (cut at the image),
   * the moving image read by regions where they land and warped there, the network run on the warped region with its
   * graph and its layers pooled to the unit's cells, as the whole-image run pools them. A model of one dimension fewer
   * is run slice by slice along the axis drawn for the iteration, against fixed maps kept for each axis. With
   * SamplingPercentage < 1 the points are drawn as the whole-image run draws them, and those of a unit each give a
   * patch read from the two images by regions, run a batch at a time. Every way reproduces the whole-image run; a brick
   * that runs out of device memory is replayed at half its side, down to a box. The initial displacement field may lie
   * on any grid: it is read at the fixed image's voxels and resized to the control grid, as the whole-image run resizes
   * its dense field, by regions through its own pipeline as the images are (a streaming reader, or the output of
   * ImpactCoarseRegistration run by regions, is asked for the region around each box alone). The output is produced by
   * region: request a region of GetOutput() (or stream it to a writer) rather than the whole field, and take the field
   * on the control grid from GetControlGridTransform(). GetWarpedMovingImage() is not produced. With the pooled
   * maps in mapped files, nothing the run holds in host memory or on the device grows with the image, save about
   * a hundred bytes a box (the lists of the boxes and their counts of cells) and, in the sampled Jacobian mode, the
   * points an iteration draws (24 bytes each, on the host): the control grid of GetControlGridTransform() is a mapped
   * file too. */
  /** @{ */
  /** Side of a box, in voxels; 0 (the default) reads the images whole. A model runs on a box with RegionHalo voxels
   * around it, whole, and once on each of two probes, of 65 and 129 voxels a side, which tell where its layers'
   * samples lie. */
  itkSetMacro(RegionSize, unsigned int);
  itkGetConstMacro(RegionSize, unsigned int);
  /** Boxes drawn at random at every iteration, whose cells alone take that iteration's step, with the whole grid's
   * gradient; 0 (the default) steps every cell at every iteration. The draw is new at every iteration, from Seed,
   * without a box twice in one, and NumberOfIterations keeps its meaning. Drawing every box at every iteration is
   * the run with 0, to float precision; with fewer the field tends to that run's limit as the iterations grow, and
   * GetMetricValuesPerIteration() holds the loss over the drawn boxes, scaled to the grid. */
  itkSetMacro(RegionsPerIteration, unsigned int);
  itkGetConstMacro(RegionsPerIteration, unsigned int);
  /** Most bytes a step of a brick may hold on the device when the iterations go by bricks: a brick is as many
   * boxes a side as fit it, one at least, so that a box of RegionSize is the least a step takes. 0 (the default):
   * an eighth of what ResidentFeatureBudget's default allows. The bricks set the memory, not the result. Not read
   * with RegionsPerIteration, whose boxes are stepped one at a time. In the Jacobian mode a step holds besides the
   * network's activations over the brick's voxels and their halo, forward and backward, measured on CUDA on a probe
   * region of 65 voxels a side (four floats a channel of each layer elsewhere). */
  itkSetMacro(BrickBytes, SizeValueType);
  itkGetConstMacro(BrickBytes, SizeValueType);
  /** How far the region read around a box extends past it, in voxels on every axis whatever their spacing: half the
   * receptive field of the feature model, in its input's voxels, so that its features on the box equal those of the
   * whole image (0 for a point-wise model). */
  itkSetMacro(RegionHalo, unsigned int);
  itkGetConstMacro(RegionHalo, unsigned int);
  /** A transform from the fixed to the moving physical space applied before the field, outside the optimization and
   * its regularizer (an affine pre-alignment, or a coarser registration's field): a fixed point x reads the moving
   * image at T(x + u(x)). Each region of the moving image is brought onto the fixed grid through it, by linear
   * interpolation (nearest neighbour for the moving mask); evaluated at the corners of a lattice of at most four
   * voxels a step and interpolated linearly between them, exact for a linear transform. Unset: the identity, the
   * moving image read on its own grid where the fixed one places it. */
  using TransformType = Transform<double, ImageDimension, ImageDimension>;
  itkSetConstObjectMacro(MovingTransform, TransformType);
  itkGetConstObjectMacro(MovingTransform, TransformType);
  /** Most bytes the run may hold on the device, at its peak, for the pooled feature maps to stay resident there.
   * When the graph of an iteration over the whole grid fits it besides, every iteration compares them whole (the
   * dense run on the pooled maps); when only the maps, the control grid and Adam's state fit, with a box's step
   * beside them, every iteration steps the grid a brick at a time on them, the bricks within what the budget leaves;
   * past it they stay in mapped files and every iteration brings them to the device a brick at a time. 0 (the
   * default): half the device memory free when the run starts, a quarter of the machine's on the CPU. What is held
   * against it is GetResidentBytes(), all that grows with the image on the route taken. GetResidentFeatures() tells
   * whether the maps stayed resident. The memory is read once, when the run starts: what another process takes of
   * the device afterwards is not seen, and the resident route can then run out of it. */
  itkSetMacro(ResidentFeatureBudget, SizeValueType);
  itkGetConstMacro(ResidentFeatureBudget, SizeValueType);
  itkGetConstMacro(ResidentFeatures, bool);
  /** What the last run by regions counted that it would hold on the device with everything resident, in bytes. */
  itkGetConstMacro(ResidentBytes, SizeValueType);
  /** Where the run keeps what grows with the image when the pooled maps are not resident: the maps, the masks' cells,
   * the control grid and the optimizer's state, in files mapped to memory that the system pages in and out, removed
   * when the run ends. Empty (the default): the system's temporary directory. A directory held in memory (a tmpfs)
   * keeps them there: give one on a disk for an image larger than the memory. On Linux a file's blocks are reserved
   * when it is mapped, so a directory too small raises an exception then; elsewhere the run checks the space free
   * when it starts, and a disk that fills up afterwards kills the process at a write. */
  itkSetStringMacro(ScratchDirectory);
  itkGetStringMacro(ScratchDirectory);
  /** Bytes requested from the images and masks over the run. */
  itkGetConstMacro(BytesRead, SizeValueType);
  /** Whether the fixed (moving) image served its regions without buffering it whole. */
  itkGetConstMacro(FixedImageStreamed, bool);
  itkGetConstMacro(MovingImageStreamed, bool);
  /** @} */

  /** \name Outputs. */
  /** @{ */
  /** The output displacement field (== GetOutput()), on the fixed grid, in millimetres. */
  DisplacementFieldType *
  GetDisplacementField();

  /** The output field wrapped in a ready-to-use itk::DisplacementFieldTransform. */
  DisplacementFieldTransformType *
  GetDisplacementFieldTransform();

  /** The moving image warped onto the fixed grid by the final field (for inspection). */
  WarpedImageType *
  GetWarpedMovingImage();

  /** The (smoothed) control grid as a displacement field on its own grid, wrapped in a transform: one sample per
   * cell at the cell's centre, padded by two cells of replicated border, so that its linear interpolation is the map
   * the dense output holds at every voxel. Solves the registration if it has not run yet, without allocating the
   * dense field. After a run by regions whose pooled maps were not resident, the pixels of that field are a file of
   * ScratchDirectory mapped to memory: the field's pixel container holds the mapping, so they stay valid for as
   * long as the field, or the transform, is referenced, past the filter and its next run, and the file is removed
   * when the last reference goes. Reading them pages them in; copying the field (to an array) brings it to memory
   * whole. */
  DisplacementFieldTransformType *
  GetControlGridTransform();

  /** With BSplineGrid: the registration's field as ITK's BSplineTransform (fixed to moving, millimetres), the map the
   * dense output holds at every voxel; nullptr otherwise. Solves the registration if it has not run, or if the filter
   * changed since: by regions without allocating the dense field (a whole-image run produces it). */
  BSplineTransformType *
  GetBSplineTransform();

  /** The total (similarity + regularization) loss recorded at each Adam iteration. */
  const std::vector<double> &
  GetMetricValuesPerIteration() const
  {
    return m_MetricValuesPerIteration;
  }
  /** @} */

protected:
  ImpactFineRegistration();
  ~ImpactFineRegistration() override = default;

  void
  PrintSelf(std::ostream & os, Indent indent) const override;

  /** Copy the fixed-image geometry onto the output displacement field. */
  void
  GenerateOutputInformation() override;

  /** Run the whole Torch-backed Adam refinement (defined in the .hxx). */
  void
  GenerateData() override;

  /** With RegionSize > 0: the requested region of the dense field, interpolated from the control grid. */
  void
  DynamicThreadedGenerateData(const typename Superclass::OutputImageRegionType & region) override;

  /** The region-sampled run (RegionSize > 0): solves the control grid without reading an image whole. */
  void
  SolveByRegions();

private:
  typename FixedImageType::ConstPointer   m_FixedImage{ nullptr };
  typename MovingImageType::ConstPointer  m_MovingImage{ nullptr };
  typename MaskImageType::ConstPointer    m_FixedMask{ nullptr };
  typename MaskImageType::ConstPointer    m_MovingMask{ nullptr };
  typename DisplacementFieldType::Pointer m_InitialDisplacementField{ nullptr };

  std::vector<ImpactModelConfiguration> m_FixedModelsConfiguration;
  std::vector<ImpactModelConfiguration> m_MovingModelsConfiguration;
  std::vector<std::string>              m_Distance;
  std::vector<float>                    m_LayersWeight;
  std::vector<unsigned int>             m_SubsetFeatures;
  std::vector<unsigned int>             m_PCA;

  std::string  m_Device{ "cpu" };
  unsigned int m_Seed{ 0 };

  unsigned int  m_NumberOfIterations{ 80 };
  double        m_LearningRate{ 1.0 };
  double        m_Beta1{ 0.9 };
  double        m_Beta2{ 0.999 };
  double        m_Epsilon{ 1e-8 };
  double        m_RegularizationWeight{ 1.25 };
  unsigned int  m_GridShrinkFactor{ 1 };
  unsigned int  m_ControlGridSmoothingIterations{ 0 };
  bool          m_BSplineGrid{ false };
  int           m_FeatureMapUpdateInterval{ -1 };
  bool          m_NormalizeLosses{ true };
  unsigned int  m_LNCCKernel{ 5 };
  double        m_SamplingPercentage{ 1.0 };
  unsigned int  m_BatchSize{ 0 };
  std::string   m_Mode{ "Static" };
  unsigned int  m_FeatureChunkSize{ 32 };
  unsigned int  m_RegionSize{ 0 };
  unsigned int  m_RegionsPerIteration{ 0 };
  SizeValueType m_BrickBytes{ 0 };
  unsigned int  m_RegionHalo{ 0 };
  SizeValueType m_ResidentFeatureBudget{ 0 };
  bool          m_ResidentFeatures{ false };
  SizeValueType m_ResidentBytes{ 0 };
  std::string   m_ScratchDirectory;

  typename TransformType::ConstPointer m_MovingTransform{ nullptr };
  SizeValueType                        m_BytesRead{ 0 };
  bool                                 m_FixedImageStreamed{ false };
  bool                                 m_MovingImageStreamed{ false };
  ModifiedTimeType                     m_SolvedTime{ 0 };

  // Auxiliary outputs (the primary displacement field is the ImageSource output 0).
  typename DisplacementFieldTransformType::Pointer m_DisplacementFieldTransform{ nullptr };
  typename WarpedImageType::Pointer                m_WarpedMovingImage{ nullptr };
  std::vector<double>                              m_MetricValuesPerIteration;
  typename DisplacementFieldType::Pointer          m_ControlGrid{ nullptr };
  typename DisplacementFieldTransformType::Pointer m_ControlGridTransform{ nullptr };
  typename BSplineTransformType::Pointer           m_BSplineTransform{ nullptr };
  // By regions with BSplineGrid: the nodes in millimetres (with the cell grid's border) and a cell's width in voxels
  // along each axis (tensor order), from which the output and, when asked, m_BSplineTransform are made.
  typename DisplacementFieldType::Pointer m_BSplineNodes{ nullptr };
  std::vector<double>                     m_BSplineCell;
};

} // end namespace itk

#ifndef ITK_MANUAL_INSTANTIATION
#  include "itkImpactFineRegistration.hxx"
#endif

#endif // itkImpactFineRegistration_h
