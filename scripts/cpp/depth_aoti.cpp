// Run a compiled MoGe-3 depth package from C++ and diff it against a snapshot.
//
//     depth_aoti <moge_depth.pt2> <snapshot.pt2> [--precision fp32|tf32|default|fp16]
//                [--iters N] [--save results.pt]
//
// The C++ counterpart of scripts/evaluate_depth_aoti.py, and the reference for a C++
// consumer: it loads the package with torch::inductor::AOTIModelPackageLoader, reads the
// input tensors and the eager reference out of a snapshot written by
// scripts/export_dataset.py with torch::pickle_load, and reports the same figures in the
// same format. No Python and no model code is involved.
//
//     depth, mask = package(image, fov_x)
//
//     image  [1, 3, H, W]  float32, RGB, 0..1, contiguous NCHW
//     fov_x  [1]           float32, horizontal field of view in degrees
//     depth  [1, H, W]     float32, metres, +inf where mask is False
//     mask   [1, H, W]     bool
//
// --precision sets the float32 mode of this process (moge/export/precision.py); it has
// to match the mode the snapshot's reference was produced under. For a package that was
// exported under fp16 pass fp16: float16 is compiled in, the flag then only covers what
// autocast left in float32.
//
// --save writes {name: {"depth": ..., "mask": ...}} with torch::pickle_save, to compare
// this process's output with the Python loader's bit for bit. Read it with
// torch.load(path, weights_only=False): a typed C++ dict is pickled with a jit type tag,
// which the weights-only unpickler does not accept.
//
// Build with scripts/cpp/build.sh.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

namespace {

void set_precision(const std::string& mode) {
  auto& context = at::globalContext();
  if (mode == "fp32") {
    context.setFloat32MatmulPrecision("highest");
    context.setAllowTF32CuBLAS(false);
    context.setAllowTF32CuDNN(false);
  } else if (mode == "tf32" || mode == "fp16") {
    context.setFloat32MatmulPrecision("high");
    context.setAllowTF32CuBLAS(true);
    context.setAllowTF32CuDNN(true);
  } else if (mode != "default") {
    throw std::invalid_argument("--precision must be fp32, tf32, default or fp16, got " + mode);
  }
}

std::vector<char> read_file(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open " + path);
  }
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

// Running totals of scripts/depth_export_common.py: diff_sums().
struct Sums {
  double pixels = 0, valid = 0, abs_error = 0, sq_error = 0, rel_error = 0;
  double max_abs = 0, max_rel = 0, mask_diff = 0;
  bool bitexact = true;

  void merge(const Sums& other) {
    pixels += other.pixels;
    valid += other.valid;
    abs_error += other.abs_error;
    sq_error += other.sq_error;
    rel_error += other.rel_error;
    mask_diff += other.mask_diff;
    max_abs = std::max(max_abs, other.max_abs);
    max_rel = std::max(max_rel, other.max_rel);
    bitexact = bitexact && other.bitexact;
  }

  std::string format() const {
    const double count = std::max(valid, 1.0);
    char line[512];
    std::snprintf(line, sizeof line,
                  "depth mean|d|=%.3e m max|d|=%.3e m rmse=%.3e m meanrel=%.3e maxrel=%.3e | "
                  "mask differs on %lld of %lld px | bitexact=%s",
                  abs_error / count, max_abs, std::sqrt(sq_error / count), rel_error / count,
                  max_rel, static_cast<long long>(mask_diff), static_cast<long long>(pixels),
                  bitexact ? "True" : "False");
    return line;
  }
};

Sums diff_sums(const torch::Tensor& depth, const torch::Tensor& mask_in,
               const torch::Tensor& depth_ref, const torch::Tensor& mask_ref_in) {
  if (depth.sizes() != depth_ref.sizes() || mask_in.sizes() != mask_ref_in.sizes()) {
    throw std::runtime_error("output shape does not match the reference's");
  }
  const auto mask = mask_in.to(torch::kBool);
  const auto mask_ref = mask_ref_in.to(torch::kBool);
  const auto both = mask & mask_ref;
  if (!torch::isfinite(depth.masked_select(mask)).all().item<bool>()) {
    throw std::runtime_error("depth is not finite inside its own mask");
  }

  const auto got = depth.masked_select(both).to(torch::kFloat64);
  const auto want = depth_ref.masked_select(both).to(torch::kFloat64);
  const auto error = (got - want).abs();
  const auto relative = error / want.abs().clamp_min(1e-6);

  Sums sums;
  sums.pixels = static_cast<double>(mask.numel());
  sums.valid = static_cast<double>(error.numel());
  sums.abs_error = error.sum().item<double>();
  sums.sq_error = error.square().sum().item<double>();
  sums.rel_error = relative.sum().item<double>();
  if (error.numel() > 0) {
    sums.max_abs = error.max().item<double>();
    sums.max_rel = relative.max().item<double>();
  }
  sums.mask_diff = static_cast<double>((mask != mask_ref).sum().item<int64_t>());
  sums.bitexact = depth.equal(depth_ref) && mask.equal(mask_ref);
  return sums;
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0] << " <moge_depth.pt2> <snapshot.pt2> "
              << "[--precision fp32|tf32|default|fp16] [--iters N] [--save results.pt]\n";
    return 2;
  }
  const std::string package_path = argv[1];
  const std::string snapshot_path = argv[2];
  std::string precision = "fp32";
  std::string save_path;
  int iters = 8;
  for (int i = 3; i < argc; ++i) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) {
      throw std::invalid_argument(flag + " needs a value");
    }
    const std::string value = argv[++i];
    if (flag == "--precision") {
      precision = value;
    } else if (flag == "--iters") {
      iters = std::stoi(value);
    } else if (flag == "--save") {
      save_path = value;
    } else {
      throw std::invalid_argument("unknown argument " + flag);
    }
  }

  set_precision(precision);
  std::cout << "precision: " << precision << "\n";
  if (!torch::cuda::is_available()) {
    throw std::runtime_error("no CUDA device; the packages are compiled for cuda");
  }
  const torch::Device device(torch::kCUDA);
  torch::NoGradGuard no_grad;

  // The snapshot: one IValue, a dict of tensors, str and int only.
  const auto payload = torch::pickle_load(read_file(snapshot_path)).toGenericDict();
  const auto eager = payload.at("eager").toGenericDict();
  const auto model = payload.at("model").toGenericDict();
  const std::string reference_precision = eager.at("precision").toStringRef();
  std::cout << "snapshot: " << model.at("checkpoint").toStringRef() << ", "
            << model.at("refine_steps").toInt() << " refinement steps, "
            << model.at("num_tokens").toInt() << " tokens; eager reference from torch "
            << eager.at("torch").toStringRef() << " under " << reference_precision << "\n";
  if (reference_precision != precision) {
    std::cout << "  *** MISMATCH: the snapshot's eager reference was produced under "
              << reference_precision << ", this process runs under " << precision << " ***\n";
  }

  std::cout << "loading " << package_path << " ...\n";
  torch::inductor::AOTIModelPackageLoader loader(package_path);

  c10::Dict<std::string, c10::Dict<std::string, torch::Tensor>> saved;
  Sums total;
  int count = 0;
  for (const auto& entry : payload.at("frames").toList()) {
    const auto row = static_cast<c10::IValue>(entry).toGenericDict();
    const std::string name = row.at("name").toStringRef();
    const std::vector<torch::Tensor> inputs = {
        row.at("image").toTensor().to(device).contiguous(),
        row.at("fov_x").toTensor().to(device),
    };
    const auto depth_ref = row.at("depth_eager").toTensor().to(device);
    const auto mask_ref = row.at("mask_eager").toTensor().to(device);

    const auto outputs = loader.run(inputs);
    if (outputs.size() != 2) {
      throw std::runtime_error("expected two outputs (depth, mask)");
    }
    const auto& depth = outputs[0];
    const auto& mask = outputs[1];
    if (depth.scalar_type() != torch::kFloat32 || mask.scalar_type() != torch::kBool) {
      throw std::runtime_error("expected a float32 depth and a bool mask");
    }

    const Sums sums = diff_sums(depth, mask, depth_ref, mask_ref);
    total.merge(sums);
    ++count;
    std::cout << "[" << name << "] " << sums.format() << "\n";

    if (iters > 0) {
      for (int i = 0; i < 2; ++i) {
        loader.run(inputs);
      }
      torch::cuda::synchronize();
      const auto started = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) {
        loader.run(inputs);
      }
      torch::cuda::synchronize();
      const double per_call =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count() / iters;
      std::printf("  %.1f ms/call over %d iters (%.2f calls/s)\n", per_call, iters, 1000.0 / per_call);
    }

    if (!save_path.empty()) {
      c10::Dict<std::string, torch::Tensor> result;
      result.insert("depth", depth.cpu());
      result.insert("mask", mask.cpu());
      saved.insert(name, result);
    }
  }
  if (count == 0) {
    throw std::runtime_error("the snapshot contains no images");
  }

  std::cout << "\noverall (" << count << " image(s), " << static_cast<long long>(total.valid)
            << " valid pixels)\n" << total.format() << "\n";

  if (!save_path.empty()) {
    const auto bytes = torch::pickle_save(saved);
    std::ofstream(save_path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    std::cout << "saved the outputs to " << save_path << "\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
