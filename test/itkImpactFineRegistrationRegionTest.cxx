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

// The region-sampled run of ImpactFineRegistration against its whole-image run, on the intensity similarity: it
// reproduces the dense field, with the pooled maps resident and by bricks from mapped files that the run removes; a
// streaming reader gives the same field as the image in memory and is read by regions; a transform set on the moving
// side is applied outside the field; stepping the boxes drawn at each iteration is that run when every box is
// drawn, and tends to it with a few as the iterations grow. The Jacobian mode by regions reproduces its whole-image run
// in its three ways: dense, swept, and sampled.

#include "itkImpactFineRegistration.h"

#include "itkDisplacementFieldTransform.h"
#include "itkImageFileReader.h"
#include "itkImageFileWriter.h"
#include "itkImageRegionIteratorWithIndex.h"
#include "itkTestingMacros.h"
#include "itkTranslationTransform.h"
#include "itkVectorLinearInterpolateImageFunction.h"

#include <cmath>
#include <filesystem>
#include <limits>
#include <string>

namespace
{
using ImageType = itk::Image<float, 3>;
using FineType = itk::ImpactFineRegistration<ImageType>;
using FieldType = FineType::DisplacementFieldType;

// A smooth texture, f(x + shift): waves a dozen voxels long and a blob, so that the registration has structure
// everywhere and a capture range of a few voxels.
ImageType::Pointer
Texture(const ImageType::SizeType & size, double sx, double sy, double sz)
{
  auto                  image = ImageType::New();
  ImageType::RegionType region;
  region.SetSize(size);
  image->SetRegions(region);
  image->Allocate();
  itk::ImageRegionIteratorWithIndex<ImageType> it(image, region);
  for (it.GoToBegin(); !it.IsAtEnd(); ++it)
  {
    const auto   index = it.GetIndex();
    const double x = index[0] + sx, y = index[1] + sy, z = index[2] + sz;
    const double waves =
      std::sin(x / 2.3) * std::cos(y / 3.1) + 0.5 * std::sin((x + y + 2 * z) / 4.0) + 0.7 * std::cos(z / 2.7 + x / 5.0);
    const double blob = 2.0 * std::exp(-((x - 20) * (x - 20) + (y - 18) * (y - 18) + (z - 14) * (z - 14)) / 60.0);
    it.Set(static_cast<float>(waves + blob));
  }
  return image;
}

// A smooth field of a fraction of a voxel on `image`'s grid, for the runs to start from. From a zero field every
// cell reads the moving features exactly at a sample, where linear interpolation has two slopes and float round-off
// picks one: two runs then differ by whole steps there, whatever their agreement elsewhere.
FieldType::Pointer
StartingField(const ImageType * image)
{
  auto field = FieldType::New();
  field->SetRegions(image->GetLargestPossibleRegion());
  field->Allocate();
  itk::ImageRegionIteratorWithIndex<FieldType> it(field, field->GetLargestPossibleRegion());
  for (it.GoToBegin(); !it.IsAtEnd(); ++it)
  {
    const auto           index = it.GetIndex();
    FieldType::PixelType value;
    value[0] = static_cast<float>(0.31 + 0.2 * std::sin(index[1] / 7.0));
    value[1] = static_cast<float>(-0.27 + 0.2 * std::cos(index[2] / 5.0));
    value[2] = static_cast<float>(0.23 + 0.2 * std::sin(index[0] / 9.0));
    it.Set(value);
  }
  return field;
}

void
Configure(FineType * fine, unsigned int iterations, double epsilon = 1.0)
{
  fine->SetGridShrinkFactor(2);
  fine->SetControlGridSmoothingIterations(1);
  fine->SetNumberOfIterations(iterations);
  fine->SetLearningRate(0.5);
  fine->SetRegularizationWeight(1.25);
  // Adam's first steps are lr * g / (|g| + eps): with the default eps a gradient near zero takes a full step whose
  // sign float round-off decides. A unit eps makes the step proportional to the gradient, so that two runs whose
  // gradients agree to float precision take the same path.
  fine->SetEpsilon(epsilon);
  fine->SetDevice("cpu");
  fine->SetSeed(3);
}

// A mask on `image`'s grid that cuts the boxes unevenly.
FineType::MaskImageType::Pointer
CutMask(const ImageType * image)
{
  auto mask = FineType::MaskImageType::New();
  mask->SetRegions(image->GetLargestPossibleRegion());
  mask->Allocate();
  itk::ImageRegionIteratorWithIndex<FineType::MaskImageType> it(mask, mask->GetLargestPossibleRegion());
  for (it.GoToBegin(); !it.IsAtEnd(); ++it)
  {
    it.Set(it.GetIndex()[1] < 26 && it.GetIndex()[0] + it.GetIndex()[2] > 20 ? 1 : 0);
  }
  return mask;
}

// CutMask's region on a grid of its own, of voxels twice as wide, which a run brings onto the fixed grid.
FineType::MaskImageType::Pointer
CoarseCutMask(const ImageType * image)
{
  using MaskType = FineType::MaskImageType;
  auto               mask = MaskType::New();
  MaskType::SizeType size;
  for (unsigned int a = 0; a < 3; ++a)
  {
    size[a] = (image->GetLargestPossibleRegion().GetSize()[a] + 1) / 2;
  }
  mask->SetRegions(size);
  mask->SetSpacing(MaskType::SpacingType(2.0));
  ImageType::PointType origin = image->GetOrigin();
  for (unsigned int a = 0; a < 3; ++a)
  {
    origin[a] += 0.5;
  }
  mask->SetOrigin(origin);
  mask->Allocate();
  itk::ImageRegionIteratorWithIndex<MaskType> it(mask, mask->GetLargestPossibleRegion());
  for (it.GoToBegin(); !it.IsAtEnd(); ++it)
  {
    MaskType::PointType point;
    mask->TransformIndexToPhysicalPoint(it.GetIndex(), point);
    it.Set(point[1] < 25.5 && point[0] + point[2] > 20.5 ? 1 : 0);
  }
  return mask;
}

double
MaxDifference(const FieldType * a, const FieldType * b, const FieldType::RegionType & region)
{
  double                                            largest = 0.0;
  itk::ImageRegionConstIteratorWithIndex<FieldType> it(a, region);
  for (it.GoToBegin(); !it.IsAtEnd(); ++it)
  {
    const auto va = it.Get();
    const auto vb = b->GetPixel(it.GetIndex());
    for (unsigned int c = 0; c < 3; ++c)
    {
      const double difference = std::abs(va[c] - vb[c]);
      if (!std::isfinite(difference))
      {
        return std::numeric_limits<double>::infinity(); // which std::max would drop
      }
      largest = std::max(largest, difference);
    }
  }
  return largest;
}

// A run by regions of 16 voxels with `halo` voxels around them, stepping every cell at every iteration or, with
// `regionsPerIteration`, the boxes it draws; with `mapped`, nothing resident and by bricks of one box, from files
// mapped in `scratch`.
void
ByRegions(FineType *          fine,
          unsigned int        halo,
          unsigned int        regionsPerIteration,
          bool                mapped,
          const std::string & scratch)
{
  fine->SetRegionSize(16);
  fine->SetRegionHalo(halo);
  fine->SetRegionsPerIteration(regionsPerIteration);
  if (mapped)
  {
    fine->SetResidentFeatureBudget(1);
    fine->SetBrickBytes(1);
    fine->SetScratchDirectory(scratch);
  }
}

// The model `model` of `dimension` axes, on the patch of `patch` voxels a side around each point (0: on maps), at the
// voxel size `voxel` (0: the image's), its two layers compared by `distance` and weighed alike.
void
AddModel(FineType *                       fine,
         const char *                     model,
         unsigned int                     dimension = 3,
         const std::vector<std::string> & distance = { "L2", "L2" },
         unsigned int                     patch = 0,
         float                            voxel = 0.f)
{
  fine->AddModelConfiguration(itk::ImpactModelConfiguration(model,
                                                            dimension,
                                                            1,
                                                            std::vector<unsigned int>(dimension, patch),
                                                            { voxel, voxel, voxel },
                                                            std::vector<unsigned int>(dimension, 0),
                                                            { true, true },
                                                            false));
  fine->SetDistance(distance);
  fine->SetLayersWeight({ 1.f, 1.f });
}

// How far the runs by regions `run(true, mapped, regionsPerIteration)` are from `whole`: on the resident maps, by
// bricks of one box from mapped files and, with `drawn`, with every box drawn at every iteration. Their fields, and
// their losses at every iteration relative to the whole run's (but the drawn boxes', which record theirs scaled).
struct Distances
{
  double field{ 0.0 };
  double loss{ 0.0 };
};
template <typename TRun>
Distances
CompareRoutes(FineType * whole, TRun && run, bool drawn = true, unsigned int boxes = 18)
{
  Distances distances;
  for (const auto & [mapped, regionsPerIteration] :
       { std::make_pair(false, 0u), std::make_pair(true, 0u), std::make_pair(false, boxes) })
  {
    if (regionsPerIteration > 0 && !drawn)
    {
      continue;
    }
    const auto region = run(true, mapped, regionsPerIteration);
    distances.field =
      std::max(distances.field,
               MaxDifference(whole->GetOutput(), region->GetOutput(), whole->GetOutput()->GetLargestPossibleRegion()));
    for (size_t i = 0; regionsPerIteration == 0 && i < whole->GetMetricValuesPerIteration().size(); ++i)
    {
      const double value = whole->GetMetricValuesPerIteration()[i];
      distances.loss =
        std::max(distances.loss, std::abs(value - region->GetMetricValuesPerIteration()[i]) / std::abs(value));
    }
  }
  return distances;
}

// SubsetFeatures with PCA on the patches around a fifth of the voxels: the channels drawn among the components of the
// basis fitted at every iteration, two of the first layer's four. Whole against by regions on the resident maps and by
// bricks of one box from mapped files: the fields, and the losses at every iteration.
int
SubsetOfComponentsOnPatches(const ImageType *   fixed,
                            const ImageType *   moving,
                            FieldType *         start,
                            const char *        model,
                            const std::string & scratch)
{
  auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
    auto fine = FineType::New();
    fine->SetFixedImage(fixed);
    fine->SetMovingImage(moving);
    fine->SetInitialDisplacementField(start);
    AddModel(fine, model, 3, { "L2", "L2" }, 3);
    fine->SetMode("Jacobian");
    fine->SetSamplingPercentage(0.2);
    fine->SetPCA({ 2, 1 });
    fine->SetSubsetFeatures({ 1, 0 });
    Configure(fine, 6);
    if (byRegions)
    {
      ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
    }
    fine->Update();
    return fine;
  };
  const auto      whole = run(false, false, 0);
  const Distances distances = CompareRoutes(whole, run, false);
  std::cout << "a subset of the components on patches, by regions against whole: fields within " << distances.field
            << " mm, losses within " << distances.loss << " of theirs" << std::endl;
  if (!(distances.field < 1e-5) || !(distances.loss < 1e-5))
  {
    std::cerr << "With a subset of the components on patches, the runs by regions differ from the whole-image run."
              << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

// The patches around a fifth of the voxels, every one of them read past the moving image by a field of 34 voxels along
// its shortest axis: each batch reads zeros, whose features (the model's copies of its input, of no parameter) still
// back-propagate, a zero gradient. Whole against by regions on the resident maps and by bricks of one box from mapped
// files.
int
PatchesPastTheImage(const ImageType * fixed, const ImageType * moving, const char * model, const std::string & scratch)
{
  auto pastImage = FieldType::New();
  pastImage->SetRegions(fixed->GetLargestPossibleRegion());
  pastImage->Allocate();
  FieldType::PixelType shift;
  shift.Fill(0.0f);
  shift[2] = 34.0f;
  pastImage->FillBuffer(shift);
  auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
    auto fine = FineType::New();
    fine->SetFixedImage(fixed);
    fine->SetMovingImage(moving);
    fine->SetInitialDisplacementField(pastImage);
    fine->AddModelConfiguration(
      itk::ImpactModelConfiguration(model, 3, 1, { 3, 3, 3 }, { 0.f, 0.f, 0.f }, { 0, 0, 0 }, { false, true }, false));
    fine->SetDistance({ "L2" });
    fine->SetMode("Jacobian");
    fine->SetSamplingPercentage(0.2);
    Configure(fine, 3);
    if (byRegions)
    {
      ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
    }
    fine->Update();
    return fine;
  };
  const auto      whole = run(false, false, 0);
  const Distances distances = CompareRoutes(whole, run, false);
  std::cout << "patches read past the moving image, by regions against whole: fields within " << distances.field
            << " mm, losses within " << distances.loss << " of theirs" << std::endl;
  if (!(distances.field < 1e-5) || !(distances.loss < 1e-5))
  {
    std::cerr << "With patches read past the moving image, the runs by regions differ from the whole-image run."
              << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

// LNCC with a fixed mask that holds the first 32 voxels along y: it leaves out the last row of boxes, next to cells it
// keeps whose windows read the fixed maps there. In Static mode and in the dense Jacobian mode, whole against by
// regions on the resident maps, by bricks of one box from mapped files and with every box drawn at every iteration:
// the fields, and the losses at every iteration.
int
LnccNextToBoxesLeftOut(const ImageType *   fixed,
                       const ImageType *   moving,
                       FieldType *         start,
                       const char *        model,
                       const std::string & scratch)
{
  auto band = FineType::MaskImageType::New();
  band->SetRegions(fixed->GetLargestPossibleRegion());
  band->Allocate();
  for (itk::ImageRegionIteratorWithIndex<FineType::MaskImageType> it(band, band->GetLargestPossibleRegion());
       !it.IsAtEnd();
       ++it)
  {
    it.Set(it.GetIndex()[1] < 32 ? 1 : 0);
  }
  for (const bool jacobian : { false, true })
  {
    auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
      auto fine = FineType::New();
      fine->SetFixedImage(fixed);
      fine->SetMovingImage(moving);
      fine->SetInitialDisplacementField(start);
      fine->SetFixedMask(band);
      AddModel(fine, model, 3, { "LNCC", "L2" });
      fine->SetLNCCKernel(5);
      if (jacobian)
      {
        fine->SetMode("Jacobian");
      }
      Configure(fine, 6);
      if (byRegions)
      {
        ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
      }
      fine->Update();
      return fine;
    };
    const auto      whole = run(false, false, 0);
    const Distances distances = CompareRoutes(whole, run);
    std::cout << "LNCC next to boxes the fixed mask leaves out, " << (jacobian ? "Jacobian mode" : "Static mode")
              << ", by regions against whole: fields within " << distances.field << " mm, losses within "
              << distances.loss << " of theirs" << std::endl;
    if (!(distances.field < 1e-5) || !(distances.loss < 1e-5))
    {
      std::cerr << "With LNCC next to boxes the fixed mask leaves out, the runs by regions differ from the whole-image "
                   "run."
                << std::endl;
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

// The Jacobian mode with a fixed mask of one line of voxels along y: a quarter of each cell it crosses, which no
// cell's share holds, where the points on the patches around a fifth of the voxels count by their voxel, and a swept
// model's by the share of its slice along x and along z. Whole against by regions on the resident maps and by bricks
// of one box from mapped files: the fields, and the losses at every iteration.
int
ThinFixedMask(const ImageType *   fixed,
              const ImageType *   moving,
              FieldType *         start,
              const char *        model,
              const char *        model2D,
              const std::string & scratch)
{
  auto line = FineType::MaskImageType::New();
  line->SetRegions(fixed->GetLargestPossibleRegion());
  line->Allocate();
  for (itk::ImageRegionIteratorWithIndex<FineType::MaskImageType> it(line, line->GetLargestPossibleRegion());
       !it.IsAtEnd();
       ++it)
  {
    it.Set(it.GetIndex()[0] == 20 && it.GetIndex()[2] == 14 ? 1 : 0);
  }
  for (const bool sampled : { true, false })
  {
    auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
      auto fine = FineType::New();
      fine->SetFixedImage(fixed);
      fine->SetMovingImage(moving);
      fine->SetInitialDisplacementField(start);
      fine->SetFixedMask(line);
      if (sampled)
      {
        AddModel(fine, model, 3, { "L2", "L2" }, 3);
        fine->SetSamplingPercentage(0.2);
      }
      else
      {
        AddModel(fine, model2D, 2);
      }
      fine->SetMode("Jacobian");
      Configure(fine, 6);
      if (byRegions)
      {
        ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
      }
      fine->Update();
      return fine;
    };
    const auto      whole = run(false, false, 0);
    const Distances distances = CompareRoutes(whole, run, false);
    std::cout << "a fixed mask of one line, Jacobian mode, " << (sampled ? "sampled" : "swept 2D")
              << ", by regions against whole: fields within " << distances.field << " mm, losses within "
              << distances.loss << " of theirs" << std::endl;
    if (!(distances.field < 1e-5) || !(distances.loss < 1e-5))
    {
      std::cerr << "With a fixed mask of one line, the runs by regions differ from the whole-image run." << std::endl;
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

// A moving mask on a grid of its own, streamed from a file, through a moving transform that is not linear (a field of
// zeros): each region reads the region of the mask it maps to, where a resampler would ask its input whole, and the
// field is that of the run without the transform.
int
MovingMaskThroughAField(const ImageType *   fixed,
                        const ImageType *   moving,
                        FieldType *         start,
                        const std::string & temporary)
{
  const std::string maskFile = temporary + "/itkImpactFineRegistrationRegionTest_mask.mha";
  ITK_TRY_EXPECT_NO_EXCEPTION(itk::WriteImage(CoarseCutMask(moving), maskFile));
  auto reader = itk::ImageFileReader<FineType::MaskImageType>::New();
  reader->SetFileName(maskFile);
  reader->UseStreamingOn();
  using ZeroType = itk::DisplacementFieldTransform<double, 3>;
  auto zeros = ZeroType::DisplacementFieldType::New();
  zeros->SetRegions(fixed->GetLargestPossibleRegion());
  zeros->Allocate(true);
  auto zero = ZeroType::New();
  zero->SetDisplacementField(zeros);
  auto run = [&](const FineType::MaskImageType * mask, const FineType::TransformType * transform) {
    auto fine = FineType::New();
    fine->SetFixedImage(fixed);
    fine->SetMovingImage(moving);
    fine->SetInitialDisplacementField(start);
    fine->SetMovingMask(mask);
    fine->SetMovingTransform(transform);
    Configure(fine, 6);
    ByRegions(fine, 0, 0, false, "");
    fine->Update();
    return fine;
  };
  const auto   through = run(reader->GetOutput(), zero);
  const auto   plain = run(CoarseCutMask(moving), nullptr);
  const double difference = MaxDifference(through->GetOutput(), plain->GetOutput(), fixed->GetLargestPossibleRegion());
  std::cout << "a moving mask on a grid of its own through a field of zeros, against no transform: max |difference| = "
            << difference << " mm; the mask's reader holds " << reader->GetOutput()->GetBufferedRegion().GetSize()
            << " of " << reader->GetOutput()->GetLargestPossibleRegion().GetSize() << std::endl;
  if (reader->GetOutput()->GetBufferedRegion() == reader->GetOutput()->GetLargestPossibleRegion() ||
      !(difference < 1e-5))
  {
    std::cerr << "Through a transform that is not linear, the moving mask is read whole, or differs." << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

// A moving image on a grid of its own, part of it past the fixed one, and its mask on a third: by regions the field
// is the whole run's, which reads them through ITK's resampler (an edge sample within half a voxel past an image,
// zero further).
int
MovingOnItsOwnGrid(const ImageType * fixed, FieldType * start)
{
  const ImageType::Pointer moving = Texture(fixed->GetLargestPossibleRegion().GetSize(), 1.5, -1.0, 0.5);
  moving->SetSpacing(itk::MakeVector(1.1, 0.95, 1.05));
  moving->SetOrigin(itk::MakePoint(-1.7, 2.3, 0.6));
  const auto mask = CoarseCutMask(moving);
  auto       run = [&](bool regions) {
    auto fine = FineType::New();
    fine->SetFixedImage(fixed);
    fine->SetMovingImage(moving);
    fine->SetMovingMask(mask);
    fine->SetInitialDisplacementField(start);
    Configure(fine, 6);
    if (regions)
    {
      ByRegions(fine, 0, 0, false, "");
    }
    fine->Update();
    return fine;
  };
  const auto   whole = run(false);
  const auto   regions = run(true);
  const double difference = MaxDifference(whole->GetOutput(), regions->GetOutput(), fixed->GetLargestPossibleRegion());
  std::cout << "a moving image and its mask on grids of their own, whole vs by regions: max |difference| = "
            << difference << " mm" << std::endl;
  if (!(difference < 1e-5))
  {
    std::cerr << "By regions, a moving image on a grid of its own is read otherwise than the whole run reads it."
              << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
} // namespace

int
itkImpactFineRegistrationRegionTest(int argc, char * argv[])
{
  if (argc < 2)
  {
    std::cerr << "Usage: " << itkNameOfTestExecutableMacro(argv)
              << " <temporary directory> [<model with half-resolution layers> <3x3x3 model> <its 2D counterpart> "
                 "<a model with instance normalisations> <a model with layers of strides 3, 6 and 16>]"
              << std::endl;
    return EXIT_FAILURE;
  }
  const std::string         temporary = argv[1];
  const ImageType::SizeType size = { { 48, 40, 32 } }; // whole cells of 2 voxels, whole boxes of 16
  ImageType::Pointer        fixed = Texture(size, 0.0, 0.0, 0.0);
  ImageType::Pointer        moving = Texture(size, 1.5, -1.0, 0.5);
  const FieldType::Pointer  start = StartingField(fixed);

  // 1. The whole-image run.
  auto dense = FineType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(dense, ImpactFineRegistration, ImageSource);
  dense->SetFixedImage(fixed);
  dense->SetMovingImage(moving);
  dense->SetInitialDisplacementField(start);
  Configure(dense, 6);
  ITK_TRY_EXPECT_NO_EXCEPTION(dense->Update());
  const FieldType * denseField = dense->GetOutput();

  // 2. By regions, the pooled maps resident (one pass over the boxes, then the dense iterations on them): the same
  // field. Then with nothing resident, every cell at every iteration by bricks of one box, from files mapped in a
  // scratch directory and gone with the run: the same field again.
  auto regions = FineType::New();
  regions->SetFixedImage(fixed);
  regions->SetMovingImage(moving);
  regions->SetInitialDisplacementField(start);
  Configure(regions, 6);
  regions->SetRegionSize(16);
  ITK_TEST_SET_GET_VALUE(16u, regions->GetRegionSize());
  ITK_TRY_EXPECT_NO_EXCEPTION(regions->Update());
  if (!regions->GetResidentFeatures())
  {
    std::cerr << "The pooled maps of a small pair should stay resident." << std::endl;
    return EXIT_FAILURE;
  }
  const FieldType * regionField = regions->GetOutput();
  FineType::Pointer bricks = FineType::New();
  bricks->SetFixedImage(fixed);
  bricks->SetMovingImage(moving);
  bricks->SetInitialDisplacementField(start);
  Configure(bricks, 6);
  bricks->SetRegionSize(16);
  bricks->SetResidentFeatureBudget(1); // nothing fits: by bricks
  bricks->SetBrickBytes(1);            // of one box
  ITK_TEST_SET_GET_VALUE(1u, bricks->GetResidentFeatureBudget());
  ITK_TEST_SET_GET_VALUE(1u, bricks->GetBrickBytes());
  const std::string scratch = temporary + "/itkImpactFineRegistrationRegionTest_scratch";
  std::filesystem::create_directories(scratch);
  bricks->SetScratchDirectory(scratch);
  ITK_TEST_SET_GET_VALUE(scratch, std::string(bricks->GetScratchDirectory()));
  ITK_TRY_EXPECT_NO_EXCEPTION(bricks->Update());
  if (bricks->GetResidentFeatures())
  {
    std::cerr << "A budget of one byte should leave nothing resident." << std::endl;
    return EXIT_FAILURE;
  }
  if (bricks->GetBytesRead() != regions->GetBytesRead())
  {
    std::cerr << "By bricks, the images should be read once, as with the maps resident: " << bricks->GetBytesRead()
              << " bytes against " << regions->GetBytesRead() << "." << std::endl;
    return EXIT_FAILURE;
  }
  const double brickDifference = MaxDifference(denseField, bricks->GetOutput(), fixed->GetLargestPossibleRegion());
  std::cout << "dense vs every cell by bricks: max |difference| = " << brickDifference << " mm" << std::endl;
  if (brickDifference > 1e-5)
  {
    std::cerr << "The field of every cell by bricks differs from the dense one by " << brickDifference << " mm."
              << std::endl;
    return EXIT_FAILURE;
  }
  // With room for the maps and Adam's state but not for the graph of a whole iteration, every cell by bricks of one
  // box on the resident maps: the same field again.
  auto residentBricks = FineType::New();
  residentBricks->SetFixedImage(fixed);
  residentBricks->SetMovingImage(moving);
  residentBricks->SetInitialDisplacementField(start);
  Configure(residentBricks, 6);
  residentBricks->SetRegionSize(16);
  residentBricks->SetResidentFeatureBudget(regions->GetResidentBytes() - 1);
  residentBricks->SetBrickBytes(1);
  ITK_TRY_EXPECT_NO_EXCEPTION(residentBricks->Update());
  if (!residentBricks->GetResidentFeatures() || residentBricks->GetResidentBytes() >= regions->GetResidentBytes())
  {
    std::cerr << "With room for the maps alone, they should stay resident and the iterations go by bricks."
              << std::endl;
    return EXIT_FAILURE;
  }
  const double residentBrickDifference =
    MaxDifference(denseField, residentBricks->GetOutput(), fixed->GetLargestPossibleRegion());
  std::cout << "dense vs every cell by bricks on the resident maps: max |difference| = " << residentBrickDifference
            << " mm" << std::endl;
  if (residentBrickDifference > 1e-5)
  {
    std::cerr << "The field of every cell by bricks on the resident maps differs from the dense one by "
              << residentBrickDifference << " mm." << std::endl;
    return EXIT_FAILURE;
  }
  // With room for the maps and the state but not for a step beside them, they go to files: the budget bounds the
  // run's peak, its steps included.
  auto noStepRoom = FineType::New();
  noStepRoom->SetFixedImage(fixed);
  noStepRoom->SetMovingImage(moving);
  noStepRoom->SetInitialDisplacementField(start);
  Configure(noStepRoom, 6);
  noStepRoom->SetRegionSize(16);
  noStepRoom->SetResidentFeatureBudget(residentBricks->GetResidentBytes());
  ITK_TRY_EXPECT_NO_EXCEPTION(noStepRoom->Update());
  if (noStepRoom->GetResidentFeatures())
  {
    std::cerr << "With no room for a step beside them, the maps should go to files." << std::endl;
    return EXIT_FAILURE;
  }
  // The control grid of the run by bricks is a file mapped to memory, which the grid keeps: it outlives the filter,
  // and the file goes with it.
  {
    FineType::DisplacementFieldTransformType::Pointer mapped = bricks->GetControlGridTransform();
    bricks = nullptr;
    const FieldType * residentGrid = regions->GetControlGridTransform()->GetDisplacementField();
    const double      gridDifference =
      MaxDifference(mapped->GetDisplacementField(), residentGrid, residentGrid->GetLargestPossibleRegion());
    std::cout << "control grid by bricks, past its filter, vs resident: max |difference| = " << gridDifference << " mm"
              << std::endl;
    if (gridDifference > 1e-5)
    {
      std::cerr << "The control grid of the run by bricks is not the resident run's." << std::endl;
      return EXIT_FAILURE;
    }
  }
  if (!std::filesystem::is_empty(scratch))
  {
    std::cerr << "The run left files in its scratch directory." << std::endl;
    return EXIT_FAILURE;
  }
  const double difference = MaxDifference(denseField, regionField, fixed->GetLargestPossibleRegion());
  std::cout << "dense vs regions: max |difference| = " << difference << " mm" << std::endl;
  if (difference > 1e-5)
  {
    std::cerr << "The region-sampled field differs from the dense one by " << difference << " mm." << std::endl;
    return EXIT_FAILURE;
  }
  const auto & denseValues = dense->GetMetricValuesPerIteration();
  const auto & regionValues = regions->GetMetricValuesPerIteration();
  for (size_t i = 0; i < denseValues.size(); ++i)
  {
    if (std::abs(denseValues[i] - regionValues[i]) > 1e-4 * std::max(1.0, std::abs(denseValues[i])))
    {
      std::cerr << "Iteration " << i << ": dense loss " << denseValues[i] << ", region loss " << regionValues[i]
                << std::endl;
      return EXIT_FAILURE;
    }
  }
  if (regions->GetFixedImageStreamed() || regions->GetMovingImageStreamed())
  {
    std::cerr << "An image in memory was reported as streamed." << std::endl;
    return EXIT_FAILURE;
  }
  // The control grid is the same map: at a voxel, its transform's displacement is the field's.
  FineType::DisplacementFieldTransformType * control = regions->GetControlGridTransform();
  if (control->GetDisplacementField()->GetLargestPossibleRegion().GetSize()[0] != 28)
  {
    std::cerr << "The control grid has " << control->GetDisplacementField()->GetLargestPossibleRegion().GetSize()
              << " samples where 28 x 24 x 20 were expected: 24 x 20 x 16 cells, two of border each side." << std::endl;
    return EXIT_FAILURE;
  }
  {
    const ImageType::IndexType index = { { 21, 17, 13 } };
    ImageType::PointType       point;
    fixed->TransformIndexToPhysicalPoint(index, point);
    const auto mapped = control->TransformPoint(point);
    const auto field = regionField->GetPixel(index);
    for (unsigned int c = 0; c < 3; ++c)
    {
      if (std::abs((mapped[c] - point[c]) - field[c]) > 1e-4)
      {
        std::cerr << "The control grid transform displaces by " << (mapped[c] - point[c]) << " where the field holds "
                  << field[c] << " (component " << c << ")." << std::endl;
        return EXIT_FAILURE;
      }
    }
  }

  // 3. The pair and the starting field streamed from disk, by regions: the same field, read in pieces, produced for
  // the region asked.
  const std::string fixedFile = temporary + "/itkImpactFineRegistrationRegionTest_fixed.mha";
  const std::string movingFile = temporary + "/itkImpactFineRegistrationRegionTest_moving.mha";
  const std::string startFile = temporary + "/itkImpactFineRegistrationRegionTest_start.mha";
  ITK_TRY_EXPECT_NO_EXCEPTION(itk::WriteImage(fixed, fixedFile));
  ITK_TRY_EXPECT_NO_EXCEPTION(itk::WriteImage(moving, movingFile));
  ITK_TRY_EXPECT_NO_EXCEPTION(itk::WriteImage(start, startFile));
  using ReaderType = itk::ImageFileReader<ImageType>;
  auto fixedReader = ReaderType::New();
  fixedReader->SetFileName(fixedFile);
  fixedReader->UseStreamingOn();
  auto movingReader = ReaderType::New();
  movingReader->SetFileName(movingFile);
  movingReader->UseStreamingOn();
  auto startReader = itk::ImageFileReader<FieldType>::New();
  startReader->SetFileName(startFile);
  startReader->UseStreamingOn();
  auto streamed = FineType::New();
  streamed->SetFixedImage(fixedReader->GetOutput());
  streamed->SetMovingImage(movingReader->GetOutput());
  streamed->SetInitialDisplacementField(startReader->GetOutput());
  Configure(streamed, 6);
  streamed->SetRegionSize(16);
  streamed->UpdateOutputInformation();
  FieldType::RegionType slab = streamed->GetOutput()->GetLargestPossibleRegion();
  slab.SetIndex(2, 10);
  slab.SetSize(2, 5);
  streamed->GetOutput()->SetRequestedRegion(slab);
  ITK_TRY_EXPECT_NO_EXCEPTION(streamed->Update());
  if (streamed->GetOutput()->GetBufferedRegion() != slab)
  {
    std::cerr << "The dense field was produced over " << streamed->GetOutput()->GetBufferedRegion()
              << " where the slab " << slab << " was requested." << std::endl;
    return EXIT_FAILURE;
  }
  const double streamedDifference = MaxDifference(streamed->GetOutput(), regionField, slab);
  std::cout << "regions in memory vs streamed: max |difference| = " << streamedDifference << " mm" << std::endl;
  if (streamedDifference > 1e-4)
  {
    std::cerr << "The streamed run differs from the in-memory one by " << streamedDifference << " mm." << std::endl;
    return EXIT_FAILURE;
  }
  if (!streamed->GetFixedImageStreamed() || !streamed->GetMovingImageStreamed())
  {
    std::cerr << "The readers served the whole images where regions were requested." << std::endl;
    return EXIT_FAILURE;
  }
  if (fixedReader->GetOutput()->GetBufferedRegion() == fixed->GetLargestPossibleRegion() ||
      startReader->GetOutput()->GetBufferedRegion() == fixed->GetLargestPossibleRegion())
  {
    std::cerr << "A reader holds its whole image after the run." << std::endl;
    return EXIT_FAILURE;
  }
  std::cout << "bytes read over the streamed run: " << streamed->GetBytesRead() << std::endl;
  if (streamed->GetBytesRead() == 0)
  {
    std::cerr << "No bytes were counted." << std::endl;
    return EXIT_FAILURE;
  }

  // 4. The moving transform compensates the shift outside the field: the starting loss is near zero with it.
  {
    ImageType::Pointer shifted = Texture(size, 3.0, 0.0, 0.0);
    using TranslationType = itk::TranslationTransform<double, 3>;
    auto                              translation = TranslationType::New();
    TranslationType::OutputVectorType offset;
    offset[0] = -3.0;
    offset[1] = 0.0;
    offset[2] = 0.0;
    translation->SetOffset(offset);
    auto with = FineType::New();
    with->SetFixedImage(fixed);
    with->SetMovingImage(shifted);
    with->SetMovingTransform(translation);
    Configure(with, 1);
    with->SetRegionSize(16);
    ITK_TRY_EXPECT_NO_EXCEPTION(with->Update());
    auto without = FineType::New();
    without->SetFixedImage(fixed);
    without->SetMovingImage(shifted);
    Configure(without, 1);
    without->SetRegionSize(16);
    ITK_TRY_EXPECT_NO_EXCEPTION(without->Update());
    const double compensated = with->GetMetricValuesPerIteration().front();
    const double raw = without->GetMetricValuesPerIteration().front();
    std::cout << "starting loss with the moving transform " << compensated << ", without " << raw << std::endl;
    if (!(compensated < 0.05 * raw))
    {
      std::cerr << "The moving transform did not bring the moving image onto the fixed one." << std::endl;
      return EXIT_FAILURE;
    }
  }

  // 5. An initial field on a coarser grid starts the control grid as its dense field starts the whole-image run.
  {
    auto                  coarse = FieldType::New();
    FieldType::RegionType coarseRegion;
    coarseRegion.SetSize({ { 8, 7, 6 } });
    coarse->SetRegions(coarseRegion);
    FieldType::SpacingType coarseSpacing;
    coarseSpacing.Fill(6.0);
    coarse->SetSpacing(coarseSpacing);
    FieldType::PointType coarseOrigin;
    coarseOrigin.Fill(2.5);
    coarse->SetOrigin(coarseOrigin);
    coarse->Allocate();
    itk::ImageRegionIteratorWithIndex<FieldType> cell(coarse, coarseRegion);
    for (cell.GoToBegin(); !cell.IsAtEnd(); ++cell)
    {
      const auto           index = cell.GetIndex();
      FieldType::PixelType value;
      value[0] = static_cast<float>(2.0 * std::sin(index[0] / 1.3));
      value[1] = static_cast<float>(2.0 * std::cos(index[1] / 1.7));
      value[2] = static_cast<float>(std::sin((index[0] + index[2]) / 1.1));
      cell.Set(value);
    }
    auto interpolator = itk::VectorLinearInterpolateImageFunction<FieldType, double>::New();
    interpolator->SetInputImage(coarse);
    auto resized = FieldType::New();
    resized->SetRegions(fixed->GetLargestPossibleRegion());
    resized->Allocate();
    itk::ImageRegionIteratorWithIndex<FieldType> voxel(resized, resized->GetLargestPossibleRegion());
    for (voxel.GoToBegin(); !voxel.IsAtEnd(); ++voxel)
    {
      FieldType::PointType point;
      resized->TransformIndexToPhysicalPoint(voxel.GetIndex(), point);
      const auto           value = interpolator->Evaluate(point);
      FieldType::PixelType pixel;
      for (unsigned int c = 0; c < 3; ++c)
      {
        pixel[c] = static_cast<float>(value[c]);
      }
      voxel.Set(pixel);
    }
    auto whole = FineType::New();
    whole->SetFixedImage(fixed);
    whole->SetMovingImage(moving);
    whole->SetInitialDisplacementField(resized);
    Configure(whole, 0);
    ITK_TRY_EXPECT_NO_EXCEPTION(whole->Update());
    auto byRegions = FineType::New();
    byRegions->SetFixedImage(fixed);
    byRegions->SetMovingImage(moving);
    byRegions->SetInitialDisplacementField(coarse);
    Configure(byRegions, 0);
    byRegions->SetRegionSize(16);
    ITK_TRY_EXPECT_NO_EXCEPTION(byRegions->Update());
    const double difference =
      MaxDifference(byRegions->GetOutput(), whole->GetOutput(), fixed->GetLargestPossibleRegion());
    std::cout << "initial field on a coarser grid, by regions against its dense field whole: max " << difference
              << std::endl;
    if (!(difference < 1e-4))
    {
      std::cerr << "An initial field on a coarser grid is not read as its dense field." << std::endl;
      return EXIT_FAILURE;
    }
  }

  // 6. A pair of odd sizes, whose tail the control cells leave out: by regions as whole, on the intensities and on a
  // model whose layers are half the image's resolution (an average pooling and a strided convolution), whose whole
  // layers the cells pool by uneven windows.
  for (const bool withModel : { false, true })
  {
    if (withModel && argc < 3)
    {
      continue;
    }
    const ImageType::SizeType odd = { { 49, 41, 33 } };
    ImageType::Pointer        oddFixed = Texture(odd, 0.0, 0.0, 0.0);
    ImageType::Pointer        oddMoving = Texture(odd, 1.5, -1.0, 0.5);
    const FieldType::Pointer  oddStart = StartingField(oddFixed);
    auto                      run = [&](bool byRegions) {
      auto fine = FineType::New();
      fine->SetFixedImage(oddFixed);
      fine->SetMovingImage(oddMoving);
      fine->SetInitialDisplacementField(oddStart);
      if (withModel)
      {
        AddModel(fine, argv[2]);
      }
      Configure(fine, 6);
      if (byRegions)
      {
        ByRegions(fine, 2, 0, false, scratch);
      }
      fine->Update();
      return fine;
    };
    const auto   whole = run(false);
    const auto   byRegions = run(true);
    const char * label = withModel ? "half-resolution layers" : "intensities";
    const double moved = MaxDifference(whole->GetOutput(), oddStart, oddFixed->GetLargestPossibleRegion());
    const double difference =
      MaxDifference(whole->GetOutput(), byRegions->GetOutput(), oddFixed->GetLargestPossibleRegion());
    std::cout << "odd sizes, " << label << ", by regions against whole: max |difference| = " << difference
              << " mm, for a field moved by " << moved << " mm" << std::endl;
    if (!(difference < 1e-5) || !(moved > 1e-3))
    {
      std::cerr << "On odd sizes, " << label << " by regions differ from the whole-image run." << std::endl;
      return EXIT_FAILURE;
    }
  }

  // 7. The least boxes: a control grid of 9 x 7 x 5 cells by boxes of 2, whose last along each axis is one cell,
  // narrower than the smoothing's kernel. With the maps resident and by bricks of one box (BrickBytes 1, the
  // least): the whole-image run's field.
  {
    const ImageType::SizeType few = { { 18, 14, 10 } };
    ImageType::Pointer        fewFixed = Texture(few, 0.0, 0.0, 0.0);
    ImageType::Pointer        fewMoving = Texture(few, 1.5, -1.0, 0.5);
    const FieldType::Pointer  fewStart = StartingField(fewFixed);
    auto                      run = [&](unsigned int regionSize, bool mapped) {
      auto fine = FineType::New();
      fine->SetFixedImage(fewFixed);
      fine->SetMovingImage(fewMoving);
      fine->SetInitialDisplacementField(fewStart);
      Configure(fine, 6);
      fine->SetRegionSize(regionSize);
      if (mapped)
      {
        fine->SetResidentFeatureBudget(1);
        fine->SetBrickBytes(1);
        fine->SetScratchDirectory(scratch);
      }
      fine->Update();
      return fine;
    };
    const auto   whole = run(0, false);
    const double residentDifference =
      MaxDifference(whole->GetOutput(), run(4, false)->GetOutput(), fewFixed->GetLargestPossibleRegion());
    const double mappedDifference =
      MaxDifference(whole->GetOutput(), run(4, true)->GetOutput(), fewFixed->GetLargestPossibleRegion());
    std::cout << "boxes whose last is one cell, against whole: max |difference| = " << residentDifference
              << " mm with the maps resident, " << mappedDifference << " mm by bricks of one box" << std::endl;
    if (!(residentDifference < 1e-5) || !(mappedDifference < 1e-5))
    {
      std::cerr << "By boxes whose last is one cell, the field differs from the whole-image run's." << std::endl;
      return EXIT_FAILURE;
    }
  }

  // 8. RegionsPerIteration: an iteration steps the cells of the boxes it draws, with the whole grid's gradient.
  {
    auto drawing = [&](unsigned int regionsPerIteration, unsigned int iterations, double epsilon, bool mapped) {
      auto fine = FineType::New();
      fine->SetFixedImage(fixed);
      fine->SetMovingImage(moving);
      fine->SetInitialDisplacementField(start);
      Configure(fine, iterations, epsilon);
      fine->SetRegionSize(16);
      fine->SetRegionsPerIteration(regionsPerIteration);
      if (mapped)
      {
        fine->SetResidentFeatureBudget(1);
        fine->SetScratchDirectory(scratch);
      }
      fine->Update();
      return fine;
    };
    auto differenceOf = [&](const FineType * a, const FieldType * b) {
      return MaxDifference(a->GetOutput(), b, fixed->GetLargestPossibleRegion());
    };
    // All 18 boxes at every iteration: the run that steps every cell, with the maps resident and in mapped files.
    const auto everyResident = drawing(18, 6, 1.0, false);
    ITK_TEST_SET_GET_VALUE(18u, everyResident->GetRegionsPerIteration());
    const auto   everyMapped = drawing(1000, 6, 1.0, true);
    const double residentDifference = differenceOf(everyResident, denseField);
    const double mappedDifference = differenceOf(everyMapped, denseField);
    std::cout << "every box drawn at every iteration, against the dense run: max |difference| = " << residentDifference
              << " mm with the maps resident, " << mappedDifference << " mm from mapped files" << std::endl;
    if (everyResident->GetMetricValuesPerIteration().size() != 6 || !everyResident->GetResidentFeatures() ||
        everyMapped->GetResidentFeatures() || !(residentDifference < 1e-5) || !(mappedDifference < 1e-5))
    {
      std::cerr << "Drawing every box at every iteration is not the run that steps every cell." << std::endl;
      return EXIT_FAILURE;
    }
    // With room for the maps and the state but not for a drawn box's step beside them, they go to files.
    auto noStepRoom = FineType::New();
    noStepRoom->SetFixedImage(fixed);
    noStepRoom->SetMovingImage(moving);
    noStepRoom->SetInitialDisplacementField(start);
    Configure(noStepRoom, 6, 1.0);
    noStepRoom->SetRegionSize(16);
    noStepRoom->SetRegionsPerIteration(18);
    noStepRoom->SetResidentFeatureBudget(everyResident->GetResidentBytes());
    noStepRoom->SetScratchDirectory(scratch);
    noStepRoom->Update();
    if (noStepRoom->GetResidentFeatures())
    {
      std::cerr << "With no room for a drawn box's step beside them, the maps should go to files." << std::endl;
      return EXIT_FAILURE;
    }
    // Three boxes an iteration: one field for one seed, from mapped files as with the maps resident.
    const auto   fewMapped = drawing(3, 36, 1.0, true);
    const double againDifference = differenceOf(drawing(3, 36, 1.0, true), fewMapped->GetOutput());
    const double routeDifference = differenceOf(drawing(3, 36, 1.0, false), fewMapped->GetOutput());
    std::cout << "three boxes an iteration: max |difference| = " << againDifference << " mm between two runs, "
              << routeDifference << " mm between mapped files and resident maps" << std::endl;
    if (fewMapped->GetMetricValuesPerIteration().size() != 36 || againDifference != 0.0 || !(routeDifference < 1e-5))
    {
      std::cerr << "Three boxes an iteration do not give one field for one seed." << std::endl;
      return EXIT_FAILURE;
    }
    // And the field tends to that of every cell at every iteration: at as many steps a cell on average (six
    // iterations of 3 boxes for one of all 18), the two fields close in as the steps grow. Under an epsilon of the
    // gradients' order, with which Adam's steps die out near the minimum both runs go to. Measured: 0.40, 0.17 and
    // 0.044 mm at 15, 45 and 135 steps a cell, for fields that moved by 2.2 mm.
    double previous = std::numeric_limits<double>::infinity();
    for (const unsigned int steps : { 15u, 45u, 135u })
    {
      const double distance =
        differenceOf(drawing(3, 6 * steps, 1e-4, false), drawing(0, steps, 1e-4, false)->GetOutput());
      std::cout << "three boxes an iteration against every cell, " << steps
                << " steps a cell: max |difference| = " << distance << " mm" << std::endl;
      if (!(distance < previous / 1.5))
      {
        std::cerr << "The field of three boxes an iteration does not close in on that of every cell." << std::endl;
        return EXIT_FAILURE;
      }
      previous = distance;
    }
  }

  // 9. A moving mask, which cuts the boxes unevenly: the cells that count follow the field, and the loss is their
  // mean over the grid. By bricks, and with every box drawn at every iteration, from resident maps and from mapped
  // files: the field of the dense iterations on the resident maps.
  {
    const auto movingMask = CutMask(moving);
    auto       masked = [&](unsigned int regionsPerIteration, bool mapped) {
      auto fine = FineType::New();
      fine->SetFixedImage(fixed);
      fine->SetMovingImage(moving);
      fine->SetMovingMask(movingMask);
      fine->SetInitialDisplacementField(start);
      Configure(fine, 6);
      ByRegions(fine, 0, regionsPerIteration, mapped, scratch);
      fine->Update();
      return fine;
    };
    const auto resident = masked(0, false);
    auto       differenceOf = [&](unsigned int regionsPerIteration, bool mapped) {
      return MaxDifference(
        resident->GetOutput(), masked(regionsPerIteration, mapped)->GetOutput(), fixed->GetLargestPossibleRegion());
    };
    const double bricksDifference = differenceOf(0, true);
    const double everyResident = differenceOf(18, false);
    const double everyMapped = differenceOf(18, true);
    const double unmasked = MaxDifference(resident->GetOutput(), denseField, fixed->GetLargestPossibleRegion());
    std::cout << "with a moving mask, against the dense iterations on resident maps: max |difference| = "
              << bricksDifference << " mm by bricks, " << everyResident << " and " << everyMapped
              << " mm with every box drawn, resident and mapped; " << unmasked << " mm from the run without the mask"
              << std::endl;
    if (!(bricksDifference < 1e-5) || !(everyResident < 1e-5) || !(everyMapped < 1e-5) || !(unmasked > 1e-4))
    {
      std::cerr << "With a moving mask, the runs by units differ from the dense iterations on resident maps."
                << std::endl;
      return EXIT_FAILURE;
    }
  }

  // 10. A moving image with an empty band, from a zero field and from a field of whole voxels. Where a point reads a
  // map exactly at a sample the interpolation has a kink, and the slope it takes there must not hang on the grid the
  // map is read through: in the band, where nothing pulls the field back, the routes would part. The intensities and a
  // 3x3x3 convolution (RegionHalo 1), and the Jacobian mode, which warps the image itself, with that convolution, its
  // 2D counterpart swept along an axis drawn at every iteration, and on the patches around a fifth of the voxels. Whole
  // against by regions: on the resident maps, by bricks of one box from mapped files, and, but for the swept and the
  // sampled runs, with every box drawn at every iteration.
  if (argc >= 4)
  {
    ImageType::Pointer banded = Texture(size, 1.5, -1.0, 0.5);
    for (itk::ImageRegionIteratorWithIndex<ImageType> it(banded, banded->GetLargestPossibleRegion()); !it.IsAtEnd();
         ++it)
    {
      if (it.GetIndex()[2] < 6)
      {
        it.Set(0.0f);
      }
    }
    auto wholeVoxels = FieldType::New(); // a translation of whole voxels, (1, -1, 2)
    wholeVoxels->SetRegions(fixed->GetLargestPossibleRegion());
    wholeVoxels->Allocate();
    FieldType::PixelType translation;
    translation[0] = 1.0f;
    translation[1] = -1.0f;
    translation[2] = 2.0f;
    wholeVoxels->FillBuffer(translation);
    struct Variant
    {
      const char * label;
      const char * model; // none: the intensities
      unsigned int dimension;
      bool         jacobian;
      double       sampling;
    };
    std::vector<Variant> variants{ Variant{ "the intensities", nullptr, 3, false, 1.0 },
                                   Variant{ "a 3x3x3 convolution", argv[3], 3, false, 1.0 } };
    if (argc >= 5)
    {
      variants.push_back(Variant{ "the Jacobian mode, a 3x3x3 convolution", argv[3], 3, true, 1.0 });
      variants.push_back(Variant{ "the Jacobian mode, swept 2D", argv[4], 2, true, 1.0 });
      variants.push_back(Variant{ "the Jacobian mode, sampled", argv[3], 3, true, 0.2 });
    }
    for (const Variant & variant : variants)
    {
      for (const bool fromZero : { true, false })
      {
        auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
          auto fine = FineType::New();
          fine->SetFixedImage(fixed);
          fine->SetMovingImage(banded);
          if (!fromZero)
          {
            fine->SetInitialDisplacementField(wholeVoxels);
          }
          if (variant.model)
          {
            // On the patch of three voxels a side around each sampled point.
            AddModel(fine, variant.model, variant.dimension, { "L2", "L2" }, variant.sampling < 1.0 ? 3 : 0);
          }
          if (variant.jacobian)
          {
            fine->SetMode("Jacobian");
          }
          fine->SetSamplingPercentage(variant.sampling);
          Configure(fine, 6);
          if (byRegions)
          {
            ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
          }
          fine->Update();
          return fine;
        };
        const auto   whole = run(false, false, 0);
        const double difference = CompareRoutes(whole, run, variant.dimension == 3 && variant.sampling == 1.0).field;
        std::cout << "an empty band, " << variant.label << ", from " << (fromZero ? "a zero field" : "whole voxels")
                  << ", by regions against whole: max |difference| = " << difference << " mm" << std::endl;
        if (!(difference < 1e-5))
        {
          std::cerr << "With an empty band, the runs by regions differ from the whole-image run." << std::endl;
          return EXIT_FAILURE;
        }
      }
    }
  }

  // 11. The Jacobian mode by regions, a unit at a time, against the whole-image run, with models whose features at a
  // voxel read three voxels a side: a 3x3x3 convolution and the intensities (RegionHalo 1); its 2D counterpart swept
  // along an axis drawn at every iteration; and the 3D one on the patch around each of the points drawn, a fifth of
  // the voxels at every iteration. Each by one brick, the fixed maps resident, and by bricks of one box from mapped
  // files; the dense one also with a moving mask, and with every box drawn at every iteration.
  if (argc >= 5)
  {
    const auto movingMask = CutMask(moving);
    struct Variant
    {
      const char * label;
      const char * model;
      unsigned int dimension;
      double       sampling;
      bool         masked;
    };
    for (const Variant & variant : { Variant{ "dense", argv[3], 3, 1.0, false },
                                     Variant{ "dense, a moving mask", argv[3], 3, 1.0, true },
                                     Variant{ "swept 2D", argv[4], 2, 1.0, false },
                                     Variant{ "sampled", argv[3], 3, 0.2, false } })
    {
      auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
        auto fine = FineType::New();
        fine->SetFixedImage(fixed);
        fine->SetMovingImage(moving);
        fine->SetInitialDisplacementField(start);
        if (variant.masked)
        {
          fine->SetMovingMask(movingMask);
        }
        // On the patch of three voxels a side around each sampled point.
        AddModel(fine, variant.model, variant.dimension, { "L2", "L2" }, variant.sampling < 1.0 ? 3 : 0);
        fine->SetMode("Jacobian");
        fine->SetSamplingPercentage(variant.sampling);
        Configure(fine, 6);
        if (byRegions)
        {
          ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
        }
        fine->Update();
        return fine;
      };
      const auto   whole = run(false, false, 0);
      const auto   resident = run(true, false, 0);
      const auto   mapped = run(true, true, 0);
      const double moved = MaxDifference(whole->GetOutput(), start, fixed->GetLargestPossibleRegion());
      const double residentDifference =
        MaxDifference(whole->GetOutput(), resident->GetOutput(), fixed->GetLargestPossibleRegion());
      const double mappedDifference =
        MaxDifference(whole->GetOutput(), mapped->GetOutput(), fixed->GetLargestPossibleRegion());
      double lossDifference = 0.0;
      for (size_t i = 0; i < whole->GetMetricValuesPerIteration().size(); ++i)
      {
        lossDifference = std::max(
          lossDifference, std::abs(whole->GetMetricValuesPerIteration()[i] - mapped->GetMetricValuesPerIteration()[i]));
      }
      std::cout << "Jacobian mode, " << variant.label
                << ", by regions against whole: max |difference| = " << residentDifference << " mm by one brick, "
                << mappedDifference << " mm by bricks of one box from mapped files, for a field moved by " << moved
                << " mm; losses within " << lossDifference << std::endl;
      if (!(residentDifference < 1e-5) || !(mappedDifference < 1e-5) || !(moved > 1e-3) || !(lossDifference < 1e-4) ||
          !resident->GetResidentFeatures() || mapped->GetResidentFeatures())
      {
        std::cerr << "In Jacobian mode, " << variant.label << ", the runs by regions differ from the whole-image run."
                  << std::endl;
        return EXIT_FAILURE;
      }
      if (variant.dimension == 3 && variant.sampling == 1.0 && !variant.masked)
      {
        const double drawnDifference =
          MaxDifference(whole->GetOutput(), run(true, false, 18)->GetOutput(), fixed->GetLargestPossibleRegion());
        std::cout << "Jacobian mode, every box drawn at every iteration, against whole: max |difference| = "
                  << drawnDifference << " mm" << std::endl;
        if (!(drawnDifference < 1e-5))
        {
          std::cerr << "In Jacobian mode, drawing every box at every iteration is not the whole-image run."
                    << std::endl;
          return EXIT_FAILURE;
        }
      }
    }
  }

  // 12. FeatureMapUpdateInterval: every two iterations the moving maps are pooled again from the moving image the field
  // warps, and read past that field; the moving mask at the whole field. By regions, the dense iterations on the
  // resident maps, by bricks of one box from mapped files and with every box drawn at every iteration, with and without
  // a moving mask: the whole-image run's field, and its losses at every iteration (the boxes drawn record theirs,
  // scaled), right after a refresh too, where every cell reads the maps exactly at a sample.
  if (argc >= 5)
  {
    const auto movingMask = CutMask(moving);
    for (const bool masked : { false, true })
    {
      auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration, int interval = 2) {
        auto fine = FineType::New();
        fine->SetFixedImage(fixed);
        fine->SetMovingImage(moving);
        fine->SetInitialDisplacementField(start);
        if (masked)
        {
          fine->SetMovingMask(movingMask);
        }
        AddModel(fine, argv[3]);
        fine->SetFeatureMapUpdateInterval(interval);
        Configure(fine, 6);
        if (byRegions)
        {
          ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
        }
        fine->Update();
        return fine;
      };
      const auto      whole = run(false, false, 0);
      const Distances distances = CompareRoutes(whole, run);
      const double    fieldDifference = distances.field, lossDifference = distances.loss;
      const double    refreshed =
        MaxDifference(whole->GetOutput(), run(false, false, 0, -1)->GetOutput(), fixed->GetLargestPossibleRegion());
      std::cout << "moving maps refreshed every two iterations" << (masked ? ", a moving mask" : "")
                << ", by regions against whole (resident, by bricks of one box from mapped files, every box drawn): "
                << "losses within " << lossDifference << " of theirs, fields within " << fieldDifference
                << " mm; the refreshes move the field by " << refreshed << " mm" << std::endl;
      if (!(lossDifference < 1e-5) || !(fieldDifference < 1e-5) || !(refreshed > 1e-4))
      {
        std::cerr << "With the moving maps refreshed, the runs by regions differ from the whole-image run."
                  << std::endl;
        return EXIT_FAILURE;
      }
    }
  }

  // 13. LNCC by regions: a unit's terms taken on its cells and half the window around them, and kept on its own. The
  // first layer by LNCC (LNCCKernel 5 and 7, and 3 on maps pooled along every axis; a swept model's window of 3 is
  // one sample in the plane, three along the axis, whose variance cancels), the second by L2, in Static mode and in
  // the Jacobian mode, dense and swept (FeatureChunkSize 0: the whole-image run's windows over the whole volume), with
  // and without a moving mask. Whole against by regions on the resident maps, by bricks of one box from mapped files
  // and, but for the swept run, with every box drawn at every iteration: the fields, and the losses at every iteration.
  if (argc >= 5)
  {
    const auto movingMask = CutMask(moving);
    struct Variant
    {
      const char * label;
      const char * model;
      unsigned int dimension;
      bool         jacobian;
    };
    for (const Variant & variant : { Variant{ "Static mode", argv[3], 3, false },
                                     Variant{ "Jacobian mode, dense", argv[3], 3, true },
                                     Variant{ "Jacobian mode, swept 2D", argv[4], 2, true } })
    {
      for (const auto & setting : { std::make_pair(3u, false),
                                    std::make_pair(5u, false),
                                    std::make_pair(7u, false),
                                    std::make_pair(5u, true) })
      {
        const unsigned int kernel = setting.first;
        const bool         masked = setting.second;
        if (kernel == 3 && variant.dimension < 3)
        {
          continue;
        }
        auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
          auto fine = FineType::New();
          fine->SetFixedImage(fixed);
          fine->SetMovingImage(moving);
          fine->SetInitialDisplacementField(start);
          if (masked)
          {
            fine->SetMovingMask(movingMask);
          }
          AddModel(fine, variant.model, variant.dimension, { "LNCC", "L2" });
          fine->SetLNCCKernel(kernel);
          if (variant.jacobian)
          {
            fine->SetMode("Jacobian");
            fine->SetFeatureChunkSize(0);
          }
          Configure(fine, 6);
          if (byRegions)
          {
            ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
          }
          fine->Update();
          return fine;
        };
        const auto      whole = run(false, false, 0);
        const Distances distances = CompareRoutes(whole, run, variant.dimension == 3);
        const double    fieldDifference = distances.field, lossDifference = distances.loss;
        const double    moved = MaxDifference(whole->GetOutput(), start, fixed->GetLargestPossibleRegion());
        std::cout << "LNCC, " << variant.label << ", a window of " << kernel << (masked ? ", a moving mask" : "")
                  << ", by regions against whole: fields within " << fieldDifference << " mm, losses within "
                  << lossDifference << " of theirs, for a field moved by " << moved << " mm" << std::endl;
        if (!(fieldDifference < 1e-5) || !(lossDifference < 1e-5) || !(moved > 1e-3))
        {
          std::cerr << "With LNCC, the runs by regions differ from the whole-image run." << std::endl;
          return EXIT_FAILURE;
        }
      }
    }
  }

  // 14. Statistics over all the points: the first layer by NCC, the second by OrganDice, from their sums gathered
  // over the units at every iteration. In Static mode and in the Jacobian mode, dense, swept (FeatureChunkSize 0) and
  // on the patches around a fifth of the voxels, with and without a moving mask. Whole against by regions on the
  // resident maps, by bricks of one box from mapped files and, on the dense maps, with every box drawn at every
  // iteration: the fields, and the losses at every iteration.
  if (argc >= 5)
  {
    const auto movingMask = CutMask(moving);
    struct Variant
    {
      const char * label;
      const char * model;
      unsigned int dimension;
      bool         jacobian;
      double       sampling;
    };
    for (const Variant & variant : { Variant{ "Static mode", argv[3], 3, false, 1.0 },
                                     Variant{ "Jacobian mode, dense", argv[3], 3, true, 1.0 },
                                     Variant{ "Jacobian mode, swept 2D", argv[4], 2, true, 1.0 },
                                     Variant{ "Jacobian mode, sampled", argv[3], 3, true, 0.2 } })
    {
      for (const bool masked : { false, true })
      {
        auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
          auto fine = FineType::New();
          fine->SetFixedImage(fixed);
          fine->SetMovingImage(moving);
          fine->SetInitialDisplacementField(start);
          if (masked)
          {
            fine->SetMovingMask(movingMask);
          }
          // On the patch of three voxels a side around each sampled point.
          AddModel(fine, variant.model, variant.dimension, { "NCC", "OrganDice" }, variant.sampling < 1.0 ? 3 : 0);
          fine->SetSamplingPercentage(variant.sampling);
          if (variant.jacobian)
          {
            fine->SetMode("Jacobian");
            fine->SetFeatureChunkSize(0);
          }
          Configure(fine, 6);
          if (byRegions)
          {
            ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
          }
          fine->Update();
          return fine;
        };
        const auto      whole = run(false, false, 0);
        const Distances distances = CompareRoutes(whole, run, variant.dimension == 3 && variant.sampling == 1.0);
        const double    fieldDifference = distances.field, lossDifference = distances.loss;
        const double    moved = MaxDifference(whole->GetOutput(), start, fixed->GetLargestPossibleRegion());
        std::cout << "NCC and OrganDice, " << variant.label << (masked ? ", a moving mask" : "")
                  << ", by regions against whole: fields within " << fieldDifference << " mm, losses within "
                  << lossDifference << " of theirs, for a field moved by " << moved << " mm" << std::endl;
        if (!(fieldDifference < 1e-5) || !(lossDifference < 1e-5) || !(moved > 1e-3))
        {
          std::cerr << "With NCC and OrganDice, the runs by regions differ from the whole-image run." << std::endl;
          return EXIT_FAILURE;
        }
      }
    }
  }

  // 15. PCA in Static mode: each layer's basis fitted on the fixed features of every voxel by a pass over the boxes,
  // each image's maps centred by its own mean and projected on it. One component of each layer, with and without a
  // moving mask, with the moving maps refreshed every two iterations (their new mean taken by a pass), and on a pair of
  // odd sizes, whose voxels past the last cells the last boxes take. Whole against by regions on the resident maps, by
  // bricks of one box from mapped files and with every box drawn at every iteration: the fields, and the losses at
  // every iteration; the components move the field off the run without PCA.
  if (argc >= 4)
  {
    const auto                movingMask = CutMask(moving);
    const ImageType::SizeType odd = { { 49, 41, 33 } };
    ImageType::Pointer        oddFixed = Texture(odd, 0.0, 0.0, 0.0);
    ImageType::Pointer        oddMoving = Texture(odd, 1.5, -1.0, 0.5);
    const FieldType::Pointer  oddStart = StartingField(oddFixed);
    struct Variant
    {
      const char * label;
      bool         masked;
      int          interval;
      bool         odd;
    };
    for (const Variant & variant : { Variant{ "", false, -1, false },
                                     Variant{ ", a moving mask", true, -1, false },
                                     Variant{ ", the moving maps refreshed every two iterations", false, 2, false },
                                     Variant{ ", odd sizes", false, -1, true } })
    {
      const ImageType * pairFixed = variant.odd ? oddFixed.GetPointer() : fixed.GetPointer();
      auto              run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration, bool pca = true) {
        auto fine = FineType::New();
        fine->SetFixedImage(pairFixed);
        fine->SetMovingImage(variant.odd ? oddMoving.GetPointer() : moving.GetPointer());
        fine->SetInitialDisplacementField(variant.odd ? oddStart : start);
        if (variant.masked)
        {
          fine->SetMovingMask(movingMask);
        }
        AddModel(fine, argv[3]);
        if (pca)
        {
          fine->SetPCA({ 1, 1 });
        }
        fine->SetFeatureMapUpdateInterval(variant.interval);
        Configure(fine, 6);
        if (byRegions)
        {
          ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
        }
        fine->Update();
        return fine;
      };
      const auto      whole = run(false, false, 0);
      const Distances distances = CompareRoutes(whole, run);
      const double    fieldDifference = distances.field, lossDifference = distances.loss;
      const double    reduces = MaxDifference(
        whole->GetOutput(), run(false, false, 0, false)->GetOutput(), pairFixed->GetLargestPossibleRegion());
      std::cout << "PCA" << variant.label << ", by regions against whole: fields within " << fieldDifference
                << " mm, losses within " << lossDifference << " of theirs; the components move the field by " << reduces
                << " mm" << std::endl;
      if (!(fieldDifference < 1e-5) || !(lossDifference < 1e-5) || !(reduces > 1e-5))
      {
        std::cerr << "With PCA, the runs by regions differ from the whole-image run." << std::endl;
        return EXIT_FAILURE;
      }
    }
  }

  // 16. A model that resamples the image to its voxel size, of 0.75 and of 1.5 voxels (finer and coarser than the
  // image, finer than the cells): each box's samples of its grid resampled from the image's region they lie in, its
  // layers pooled over that grid's windows. In Static mode and in the Jacobian mode, with and without a moving mask.
  // Whole against by regions on the resident maps, by bricks of one box from mapped files and with every box drawn at
  // every iteration: the fields, and the losses at every iteration.
  if (argc >= 4)
  {
    const auto movingMask = CutMask(moving);
    for (const bool jacobian : { false, true })
    {
      for (const auto & setting :
           { std::make_pair(0.75f, false), std::make_pair(1.5f, false), std::make_pair(1.5f, true) })
      {
        const float voxel = setting.first;
        const bool  masked = setting.second;
        auto        run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
          auto fine = FineType::New();
          fine->SetFixedImage(fixed);
          fine->SetMovingImage(moving);
          fine->SetInitialDisplacementField(start);
          if (masked)
          {
            fine->SetMovingMask(movingMask);
          }
          AddModel(fine, argv[3], 3, { "L2", "L2" }, 0, voxel);
          if (jacobian)
          {
            fine->SetMode("Jacobian");
          }
          Configure(fine, 6);
          if (byRegions)
          {
            ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
          }
          fine->Update();
          return fine;
        };
        const auto      whole = run(false, false, 0);
        const Distances distances = CompareRoutes(whole, run);
        const double    fieldDifference = distances.field, lossDifference = distances.loss;
        const double    moved = MaxDifference(whole->GetOutput(), start, fixed->GetLargestPossibleRegion());
        std::cout << "a voxel size of " << voxel << (jacobian ? ", Jacobian mode" : ", Static mode")
                  << (masked ? ", a moving mask" : "") << ", by regions against whole: fields within "
                  << fieldDifference << " mm, losses within " << lossDifference << " of theirs, for a field moved by "
                  << moved << " mm" << std::endl;
        if (!(fieldDifference < 1e-5) || !(lossDifference < 1e-5) || !(moved > 1e-3))
        {
          std::cerr << "With a voxel size, the runs by regions differ from the whole-image run." << std::endl;
          return EXIT_FAILURE;
        }
      }
    }
  }

  // 17. A model of one dimension fewer in Static mode: each box run slice by slice along the axis closest to head-feet,
  // its maps pooled to the cells along every axis. With and without a moving mask, with PCA (fitted and centred on the
  // slices PcaSlices reads), on images whose head-feet axis is their first, which the boxes then sweep, and with a
  // voxel size of 1.5 the boxes are resampled to. Whole against by regions on the resident maps, by bricks of one box
  // from mapped files and with every box drawn at every iteration: the fields, and the losses at every iteration.
  if (argc >= 5)
  {
    const auto               movingMask = CutMask(moving);
    ImageType::Pointer       turnedFixed = Texture(size, 0.0, 0.0, 0.0);
    ImageType::Pointer       turnedMoving = Texture(size, 1.5, -1.0, 0.5);
    ImageType::DirectionType turned; // the head-feet axis is the first: the third row is (-1, 0, 0)
    turned.Fill(0.0);
    turned[0][2] = 1.0;
    turned[1][1] = 1.0;
    turned[2][0] = -1.0;
    turnedFixed->SetDirection(turned);
    turnedMoving->SetDirection(turned);
    const FieldType::Pointer turnedStart = StartingField(turnedFixed);
    turnedStart->SetDirection(turned);
    struct Variant
    {
      const char * label;
      bool         masked;
      bool         pca;
      bool         turned;
      float        voxel;
    };
    for (const Variant & variant : { Variant{ "", false, false, false, 0.f },
                                     Variant{ ", a moving mask", true, false, false, 0.f },
                                     Variant{ ", PCA", false, true, false, 0.f },
                                     Variant{ ", the head-feet axis first", false, false, true, 0.f },
                                     Variant{ ", a voxel size of 1.5", false, false, false, 1.5f } })
    {
      auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
        auto fine = FineType::New();
        fine->SetFixedImage(variant.turned ? turnedFixed.GetPointer() : fixed.GetPointer());
        fine->SetMovingImage(variant.turned ? turnedMoving.GetPointer() : moving.GetPointer());
        fine->SetInitialDisplacementField(variant.turned ? turnedStart : start);
        if (variant.masked)
        {
          fine->SetMovingMask(movingMask);
        }
        AddModel(fine, argv[4], 2, { "L2", "L2" }, 0, variant.voxel);
        if (variant.pca)
        {
          fine->SetPCA({ 1, 1 });
        }
        Configure(fine, 6);
        if (byRegions)
        {
          ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
        }
        fine->Update();
        return fine;
      };
      const auto      whole = run(false, false, 0);
      const Distances distances = CompareRoutes(whole, run);
      const double    fieldDifference = distances.field, lossDifference = distances.loss;
      const double    moved = MaxDifference(whole->GetOutput(),
                                         variant.turned ? turnedStart.GetPointer() : start.GetPointer(),
                                         fixed->GetLargestPossibleRegion());
      std::cout << "a 2D model in Static mode" << variant.label << ", by regions against whole: fields within "
                << fieldDifference << " mm, losses within " << lossDifference << " of theirs, for a field moved by "
                << moved << " mm" << std::endl;
      if (!(fieldDifference < 1e-5) || !(lossDifference < 1e-5) || !(moved > 1e-3))
      {
        std::cerr << "With a 2D model in Static mode, the runs by regions differ from the whole-image run."
                  << std::endl;
        return EXIT_FAILURE;
      }
    }
  }

  // 18. PCA in the Jacobian mode: the dense mode's fitted as Static mode's, the moving features centred by their mean
  // over every voxel at every iteration; a swept model's basis fitted on the slices PcaSlices reads of each axis it
  // sweeps, the moving features centred by their own slices' mean at every iteration; on the patches around a fifth of
  // the voxels, the basis fitted on the points of every iteration and each side centred by its mean over them. One
  // component of each layer, with and without a moving mask. Whole against by regions on the resident maps and by
  // bricks of one box from mapped files: the fields, and the losses at every iteration; the components move the field
  // off the run without.
  if (argc >= 5)
  {
    const auto movingMask = CutMask(moving);
    struct Variant
    {
      const char * label;
      const char * model;
      unsigned int dimension;
      double       sampling;
    };
    for (const Variant & variant : { Variant{ "dense", argv[3], 3, 1.0 },
                                     Variant{ "swept 2D", argv[4], 2, 1.0 },
                                     Variant{ "sampled", argv[3], 3, 0.2 } })
    {
      for (const bool masked : { false, true })
      {
        auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration, bool pca = true) {
          auto fine = FineType::New();
          fine->SetFixedImage(fixed);
          fine->SetMovingImage(moving);
          fine->SetInitialDisplacementField(start);
          if (masked)
          {
            fine->SetMovingMask(movingMask);
          }
          // On the patch of three voxels a side around each sampled point.
          AddModel(fine, variant.model, variant.dimension, { "L2", "L2" }, variant.sampling < 1.0 ? 3 : 0);
          fine->SetMode("Jacobian");
          fine->SetSamplingPercentage(variant.sampling);
          if (pca)
          {
            fine->SetPCA({ 1, 1 });
          }
          Configure(fine, 6);
          if (byRegions)
          {
            ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
          }
          fine->Update();
          return fine;
        };
        const auto      whole = run(false, false, 0);
        const Distances distances = CompareRoutes(whole, run, false);
        const double    fieldDifference = distances.field, lossDifference = distances.loss;
        const double    reduces = MaxDifference(
          whole->GetOutput(), run(false, false, 0, false)->GetOutput(), fixed->GetLargestPossibleRegion());
        std::cout << "PCA, Jacobian mode, " << variant.label << (masked ? ", a moving mask" : "")
                  << ", by regions against whole: fields within " << fieldDifference << " mm, losses within "
                  << lossDifference << " of theirs; the components move the field by " << reduces << " mm" << std::endl;
        if (!(fieldDifference < 1e-5) || !(lossDifference < 1e-5) || !(reduces > 1e-5))
        {
          std::cerr << "With PCA in the Jacobian mode, the runs by regions differ from the whole-image run."
                    << std::endl;
          return EXIT_FAILURE;
        }
      }
    }
  }

  // 19. A model that normalises by its input's statistics (two instance normalisations, at the image's resolution and
  // at half of it) in Static mode: the statistics over the whole image of each, gathered by a pass over the boxes a
  // normalisation, handed to every box. With and without a moving mask, with PCA, and with the moving maps refreshed
  // every two iterations (their statistics gathered again on the image the field warps). Whole against by regions on
  // the resident maps, by bricks of one box from mapped files and with every box drawn at every iteration: the
  // fields, and the losses at every iteration.
  if (argc >= 6)
  {
    const auto movingMask = CutMask(moving);
    struct Variant
    {
      const char * label;
      bool         masked;
      bool         pca;
      int          interval;
    };
    for (const Variant & variant : { Variant{ "", false, false, -1 },
                                     Variant{ ", a moving mask", true, false, -1 },
                                     Variant{ ", PCA", false, true, -1 },
                                     Variant{ ", the moving maps refreshed every two iterations", false, false, 2 } })
    {
      auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
        auto fine = FineType::New();
        fine->SetFixedImage(fixed);
        fine->SetMovingImage(moving);
        fine->SetInitialDisplacementField(start);
        if (variant.masked)
        {
          fine->SetMovingMask(movingMask);
        }
        AddModel(fine, argv[5]);
        if (variant.pca)
        {
          fine->SetPCA({ 1, 1 });
        }
        fine->SetFeatureMapUpdateInterval(variant.interval);
        Configure(fine, 6);
        if (byRegions)
        {
          ByRegions(fine, 3, regionsPerIteration, mapped, scratch);
        }
        fine->Update();
        return fine;
      };
      const auto      whole = run(false, false, 0);
      const Distances distances = CompareRoutes(whole, run);
      const double    fieldDifference = distances.field, lossDifference = distances.loss;
      const double    moved = MaxDifference(whole->GetOutput(), start, fixed->GetLargestPossibleRegion());
      std::cout << "a model with instance normalisations" << variant.label
                << ", by regions against whole: fields within " << fieldDifference << " mm, losses within "
                << lossDifference << " of theirs, for a field moved by " << moved << " mm" << std::endl;
      if (!(fieldDifference < 1e-5) || !(lossDifference < 1e-5) || !(moved > 1e-3))
      {
        std::cerr << "With a model that normalises by its input's statistics, the runs by regions differ from the "
                     "whole-image run."
                  << std::endl;
        return EXIT_FAILURE;
      }
    }
  }

  // 20. SamplingPercentage < 1 in Static mode by regions: each cell drawn with that chance at every iteration by a hash
  // of its number and the iteration, so that every unit and every pass draw the same cells. A point-wise distance, and
  // NCC with OrganDice (statistics over the points drawn), with and without a moving mask: the dense iterations on the
  // resident maps, the bricks of one box from mapped files and every box drawn at every iteration take the same field,
  // and the same losses; the draws move it off the run on every cell.
  if (argc >= 4)
  {
    const auto movingMask = CutMask(moving);
    struct Variant
    {
      const char *             label;
      std::vector<std::string> distance;
      bool                     masked;
    };
    for (const Variant & variant : { Variant{ "L2", { "L2", "L2" }, false },
                                     Variant{ "NCC and OrganDice", { "NCC", "OrganDice" }, false },
                                     Variant{ "NCC and OrganDice, a moving mask", { "NCC", "OrganDice" }, true } })
    {
      // Always by regions: the dense iterations on the resident maps are the reference.
      auto run = [&](bool, bool mapped, unsigned int regionsPerIteration, double sampling = 0.3) {
        auto fine = FineType::New();
        fine->SetFixedImage(fixed);
        fine->SetMovingImage(moving);
        fine->SetInitialDisplacementField(start);
        if (variant.masked)
        {
          fine->SetMovingMask(movingMask);
        }
        AddModel(fine, argv[3], 3, variant.distance);
        fine->SetSamplingPercentage(sampling);
        Configure(fine, 6);
        ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
        fine->Update();
        return fine;
      };
      const auto      dense = run(true, false, 0);
      const Distances distances = CompareRoutes(dense, run);
      const double    fieldDifference = distances.field, lossDifference = distances.loss;
      const double    draws =
        MaxDifference(dense->GetOutput(), run(true, false, 0, 1.0)->GetOutput(), fixed->GetLargestPossibleRegion());
      std::cout << "a share of 0.3 of the cells, " << variant.label
                << ", by bricks and with every box drawn against the dense iterations: fields within "
                << fieldDifference << " mm, losses within " << lossDifference
                << " of theirs; the draws move the field by " << draws << " mm" << std::endl;
      if (!(fieldDifference < 1e-5) || !(lossDifference < 1e-5) || !(draws > 1e-4))
      {
        std::cerr << "With SamplingPercentage < 1, the runs by regions draw different cells." << std::endl;
        return EXIT_FAILURE;
      }
    }
  }

  // 21. Masks on grids of their own, voxels twice as wide, which each region brings onto the fixed grid by nearest
  // neighbour, as the whole-image run brings them whole. In Static mode and in the Jacobian mode, a 3x3x3 convolution:
  // whole against by regions on the resident maps, by bricks of one box from mapped files and with every box drawn at
  // every iteration: the fields, and the losses at every iteration.
  if (argc >= 4)
  {
    const auto fixedMask = CoarseCutMask(fixed);
    const auto movingMask = CoarseCutMask(moving);
    for (const bool jacobian : { false, true })
    {
      auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
        auto fine = FineType::New();
        fine->SetFixedImage(fixed);
        fine->SetMovingImage(moving);
        fine->SetInitialDisplacementField(start);
        fine->SetFixedMask(fixedMask);
        fine->SetMovingMask(movingMask);
        AddModel(fine, argv[3]);
        if (jacobian)
        {
          fine->SetMode("Jacobian");
        }
        Configure(fine, 6);
        if (byRegions)
        {
          ByRegions(fine, 1, regionsPerIteration, mapped, scratch);
        }
        fine->Update();
        return fine;
      };
      const auto      whole = run(false, false, 0);
      const Distances distances = CompareRoutes(whole, run);
      const double    fieldDifference = distances.field, lossDifference = distances.loss;
      const double    moved = MaxDifference(whole->GetOutput(), start, fixed->GetLargestPossibleRegion());
      std::cout << "masks on grids of their own" << (jacobian ? ", Jacobian mode" : ", Static mode")
                << ", by regions against whole: fields within " << fieldDifference << " mm, losses within "
                << lossDifference << " of theirs, for a field moved by " << moved << " mm" << std::endl;
      if (!(fieldDifference < 1e-5) || !(lossDifference < 1e-5) || !(moved > 1e-3))
      {
        std::cerr << "With masks on grids of their own, the runs by regions differ from the whole-image run."
                  << std::endl;
        return EXIT_FAILURE;
      }
    }
  }

  // 22. A model whose layers lie on lattices of 3 and 6 voxels (a strided convolution, its last sample partial, and an
  // average pooling), on a pair of odd sizes and cells of 8 voxels: each region starts on a multiple of 6 voxels, and
  // its cells pool the whole layers' samples as the whole-image run pools them. Whole against by regions on the
  // resident maps, by bricks of one box from mapped files and with every box drawn at every iteration: the fields,
  // and the losses at every iteration. On cells of 2 voxels, coarser than the first layer, which the whole-image run
  // then compares at its own resolution, the run by regions is refused.
  if (argc >= 7)
  {
    const ImageType::SizeType odd = { { 49, 41, 33 } };
    ImageType::Pointer        oddFixed = Texture(odd, 0.0, 0.0, 0.0);
    ImageType::Pointer        oddMoving = Texture(odd, 1.5, -1.0, 0.5);
    const FieldType::Pointer  oddStart = StartingField(oddFixed);
    auto make = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration, unsigned int shrink) {
      auto fine = FineType::New();
      fine->SetFixedImage(oddFixed);
      fine->SetMovingImage(oddMoving);
      fine->SetInitialDisplacementField(oddStart);
      fine->AddModelConfiguration(itk::ImpactModelConfiguration(
        argv[6], 3, 1, { 0, 0, 0 }, { 0.f, 0.f, 0.f }, { 0, 0, 0 }, { true, true, false }, false));
      fine->SetDistance({ "L2", "L2" });
      fine->SetLayersWeight({ 1.f, 1.f });
      Configure(fine, 6);
      fine->SetGridShrinkFactor(shrink);
      if (byRegions)
      {
        ByRegions(fine, 2, regionsPerIteration, mapped, scratch);
      }
      return fine;
    };
    auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration) {
      auto fine = make(byRegions, mapped, regionsPerIteration, 8);
      fine->Update();
      return fine;
    };
    const auto      whole = run(false, false, 0);
    const Distances distances = CompareRoutes(whole, run);
    const double    moved = MaxDifference(whole->GetOutput(), oddStart, oddFixed->GetLargestPossibleRegion());
    std::cout << "layers of strides 3 and 6, by regions against whole: fields within " << distances.field
              << " mm, losses within " << distances.loss << " of theirs, for a field moved by " << moved << " mm"
              << std::endl;
    if (!(distances.field < 1e-5) || !(distances.loss < 1e-5) || !(moved > 1e-3))
    {
      std::cerr << "With layers of strides 3 and 6, the runs by regions differ from the whole-image run." << std::endl;
      return EXIT_FAILURE;
    }
    const auto coarser = make(true, false, 0, 2);
    ITK_TRY_EXPECT_EXCEPTION(coarser->Update());
  }

  // 23. Checks of their own, each printing what it compares.
  if (MovingMaskThroughAField(fixed, moving, start, temporary) != EXIT_SUCCESS ||
      MovingOnItsOwnGrid(fixed, start) != EXIT_SUCCESS)
  {
    return EXIT_FAILURE;
  }
  if (argc >= 4 && (SubsetOfComponentsOnPatches(fixed, moving, start, argv[3], scratch) != EXIT_SUCCESS ||
                    PatchesPastTheImage(fixed, moving, argv[3], scratch) != EXIT_SUCCESS ||
                    LnccNextToBoxesLeftOut(fixed, moving, start, argv[3], scratch) != EXIT_SUCCESS ||
                    (argc >= 5 && ThinFixedMask(fixed, moving, start, argv[3], argv[4], scratch) != EXIT_SUCCESS)))
  {
    return EXIT_FAILURE;
  }

  // 23. BSplineGrid: the field a B-spline over the cells, whose nodes a window of cells reads three more of along every
  // axis. By regions, on the resident maps, by bricks of one box from mapped files and with every box drawn at every
  // iteration, the whole-image run's field and losses, on the intensities and with the 3x3x3 convolution in Static mode
  // and in the Jacobian mode, dense, swept 2D and sampled, and with cells of 3 voxels, which do not tile the image (a
  // cell then wider than the voxels it pools, whose centre reads the node before its own); and the dense output by
  // regions is its BSplineTransform's map.
  {
    struct Variant
    {
      const char * label;
      const char * model;
      unsigned int dimension;
      bool         jacobian;
      double       sampling;
      unsigned int shrink = 2;
    };
    std::vector<Variant> variants{ Variant{ "the intensities", nullptr, 3, false, 1.0 },
                                   Variant{ "the intensities, cells of 3 voxels", nullptr, 3, false, 1.0, 3 } };
    if (argc >= 5)
    {
      variants.push_back(Variant{ "a 3x3x3 convolution", argv[3], 3, false, 1.0 });
      variants.push_back(Variant{ "the Jacobian mode, dense", argv[3], 3, true, 1.0 });
      variants.push_back(Variant{ "the Jacobian mode, swept 2D", argv[4], 2, true, 1.0 });
      variants.push_back(Variant{ "the Jacobian mode, sampled", argv[3], 3, true, 0.2 });
    }
    for (const Variant & variant : variants)
    {
      auto run = [&](bool byRegions, bool mapped, unsigned int regionsPerIteration, unsigned int iterations = 6) {
        auto fine = FineType::New();
        fine->SetFixedImage(fixed);
        fine->SetMovingImage(moving);
        fine->SetInitialDisplacementField(start);
        if (variant.model != nullptr)
        {
          AddModel(fine, variant.model, variant.dimension, { "L2", "L2" }, variant.sampling < 1.0 ? 3 : 0);
        }
        if (variant.jacobian)
        {
          fine->SetMode("Jacobian");
        }
        fine->SetSamplingPercentage(variant.sampling);
        Configure(fine, iterations);
        fine->SetGridShrinkFactor(variant.shrink);
        fine->SetControlGridSmoothingIterations(0);
        fine->BSplineGridOn();
        if (byRegions)
        {
          ByRegions(fine, variant.model != nullptr ? 1 : 0, regionsPerIteration, mapped, scratch);
        }
        fine->Update();
        return fine;
      };
      // Every box drawn at every iteration: boxes of 16 voxels over the cells of the 48 x 40 x 32 image.
      const auto   perBox = static_cast<unsigned int>(std::lround(16.0 / variant.shrink));
      unsigned int boxes = 1;
      for (const unsigned int extent : { 48u, 40u, 32u })
      {
        boxes *= (extent / variant.shrink + perBox - 1) / perBox;
      }
      const auto      whole = run(false, false, 0);
      const Distances distances = CompareRoutes(whole, run, variant.dimension == 3 && variant.sampling == 1.0, boxes);
      // How far the iterations move the B-spline from where it starts, the initial field at its nodes.
      const double moved =
        MaxDifference(whole->GetOutput(), run(false, false, 0, 0)->GetOutput(), fixed->GetLargestPossibleRegion());
      const auto                                        regions = run(true, false, 0);
      double                                            gap = 0.0;
      itk::ImageRegionConstIteratorWithIndex<FieldType> it(regions->GetOutput(), fixed->GetLargestPossibleRegion());
      for (it.GoToBegin(); !it.IsAtEnd(); ++it)
      {
        ImageType::PointType point;
        fixed->TransformIndexToPhysicalPoint(it.GetIndex(), point);
        const auto mapped = regions->GetBSplineTransform()->TransformPoint(point);
        for (unsigned int c = 0; c < 3; ++c)
        {
          const double difference = std::abs(mapped[c] - point[c] - it.Get()[c]);
          gap = std::isfinite(difference) ? std::max(gap, difference) : std::numeric_limits<double>::infinity();
        }
      }
      std::cout << "BSplineGrid, " << variant.label
                << ", by regions against whole: max |difference| = " << distances.field << " mm, losses within "
                << distances.loss << " of theirs, for a field moved by " << moved
                << " mm; the output off its BSplineTransform by " << gap << " mm" << std::endl;
      if (!(distances.field < 1e-5) || !(distances.loss < 1e-5) || !(moved > 1e-4) || !(gap < 1e-5))
      {
        std::cerr << "With BSplineGrid, " << variant.label << ", the runs by regions differ from the whole-image run."
                  << std::endl;
        return EXIT_FAILURE;
      }
    }
  }

  // Every run from mapped files is gone, and its control grid with it: so are the files.
  if (!std::filesystem::is_empty(scratch))
  {
    std::cerr << "The runs from mapped files left files in the scratch directory." << std::endl;
    return EXIT_FAILURE;
  }

  std::cout << "Test finished." << std::endl;
  return EXIT_SUCCESS;
}
