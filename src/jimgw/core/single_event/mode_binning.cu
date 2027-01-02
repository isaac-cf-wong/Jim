// Mode-by-mode binned log likelihood of IMRPhenomXPHM on a GPU, for a batch of points.
// Four stages: what does not depend on the frequency, the slow functions of the precession angles at the nodes of
// the panels, the modes at each edge of the bins, and the sums over the bins.
// mode_binning_wave.inc is generated from the waveform and the detectors, as for the CPU kernel (see angle_panels.h
// of ripple). Here all panels have one size. A panel that fails its check gets exact values at every edge.
#include <cuda_runtime.h>

#include <algorithm>
#include <string>

#include "lanes_cuda.h"
#include "xla/ffi/api/ffi.h"

// Inside the namespace, so that the names of lanes_cuda.h come before those of the system's math functions.
#define LANES_TOGETHER 32
namespace lanes {
#include "mode_binning_wave.inc"
}  // namespace lanes

namespace {
using lanes::Full;
using lanes::Modes;
using lanes::Rebuild;
using lanes::Slow;

constexpr int modes = 5, pairs = 15, detectors = Full::outputs / (2 * modes), width = 128;
constexpr int per_edge = 2 * detectors * modes, per_bin = 2 * detectors * (2 * modes + 3 * pairs);
constexpr int terms = 2 * (modes + pairs);
__device__ __forceinline__ int order(int k) { return k == 0 ? 1 : k < 3 ? 2 : k; }

struct C {
  double re, im;
};
__device__ __forceinline__ C times(C a, const double* b) { return {a.re * b[0] - a.im * b[1], a.re * b[1] + a.im * b[0]}; }
__device__ __forceinline__ C plus(C a, C b) { return {a.re + b.re, a.im + b.im}; }
__device__ __forceinline__ void add_conj(double* sum, C a, C b) {
  sum[0] += a.re * b.re + a.im * b.im;
  sum[1] += a.re * b.im - a.im * b.re;
}

constexpr int panels = MODE_BINNING_PANELS, nodes = 6, checks = 3, rows = nodes + checks, functions = Rebuild::inputs;
constexpr int per_panel = 1 + rows + checks * nodes, per_mode = 1 + nodes, tabled = panels * nodes * functions;
// The constants of a point, in the order of the structures in the generated code.
constexpr int kept_rebuild = Slow::size, kept_full = kept_rebuild + Rebuild::size, kept_modes = kept_full + Full::size;
constexpr int kept_size = kept_modes + Modes::size;
enum { C_ROOT = 6, D_ROOT = 7, SIDE = functions, CUTOFF = functions + 4, OMEGAZ5 = functions + 5 };

// One block has 32 points, and a warp for each worker.
__global__ __launch_bounds__(lanes::setup_workers * LANES_TOGETHER) void setup(const double* points, int count, double* held, double* kept) {
  const int lane = threadIdx.x % LANES_TOGETHER, worker = threadIdx.x / LANES_TOGETHER;
  const int n = blockIdx.x * LANES_TOGETHER + lane;
  double* mine = held + size_t(blockIdx.x) * lanes::setup_held * LANES_TOGETHER + lane;
  for (int phase = 0; phase < lanes::setup_phases; ++phase) {
    if (n < count) lanes::setup_part(phase, worker, points + n * Full::parameters, mine, kept + size_t(n) * kept_size);
    __syncthreads();
  }
}

// One block has one point, and one thread has one node or check point of a panel.
__global__ void angles(const double* kept, const double* grid, double* table, int* bad, double* refused) {
  __shared__ double value[panels * rows][Slow::outputs], sign[panels * rows][2];
  const int n = blockIdx.x, t = threadIdx.x, p = t / rows, i = t % rows;
  const double *slow = kept + size_t(n) * kept_size, *panel = grid + p * per_panel;
  const double g = panel[1 + i];
  double own[Slow::outputs];
  Slow::step(g, slow, own);
  for (int k = 0; k < Slow::outputs; ++k) value[t][k] = own[k];
  if (t < panels) bad[n * panels + t] = 0;
  if (t == 0) refused[n] = own[OMEGAZ5] > 1;
  __syncthreads();
  if (i < nodes) {
    // The two square roots change sign where their argument touches zero.
    double turn[2] = {1, 1};
    for (int k = t - i + 1; k <= t; ++k)
      for (int r = 0; r < 2; ++r) {
        const double *x = value[k] + SIDE + 2 * r, *y = value[k - 1] + SIDE + 2 * r;
        if ((x[0] < 0) != (y[0] < 0) && x[1] + y[1] < 0) turn[r] = -turn[r];
      }
    own[C_ROOT] *= turn[0];
    own[D_ROOT] *= turn[1];
    double* out = table + size_t(n) * tabled + (p * nodes + i) * functions;
    for (int k = 0; k < functions; ++k) out[k] = own[k];
    sign[t][0] = turn[0];
    sign[t][1] = turn[1];
  }
  __syncthreads();
  if (i >= nodes && own[CUTOFF] >= panel[0]) {
    const double* weight = panel + 1 + rows + (i - nodes) * nodes;
    double near[functions], one[3], two[3];
    for (int k = 0; k < functions; ++k) {
      near[k] = 0;
      for (int m = 0; m < nodes; ++m) {
        const int at = t - i + m;
        near[k] += weight[m] * value[at][k] * (k == C_ROOT ? sign[at][0] : k == D_ROOT ? sign[at][1] : 1.0);
      }
    }
    Rebuild::step(g, slow + Slow::size, own, one);
    Rebuild::step(g, slow + Slow::size, near, two);
    for (int k = 0; k < 3; ++k)
      if (!(::fabs(one[k] - two[k]) < 1e-5)) bad[n * panels + p] = 1;
  }
}

__device__ __noinline__ void exact(double g, const double* slow, double* out) {
  double value[Slow::outputs];
  Slow::step(g, slow, value);
  for (int k = 0; k < functions; ++k) out[k] = value[k];
}

// The modes without precession.
__global__ void carry(const double* f, int edges, const double* kept, double* mode) {
  const int n = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= edges) return;
  double wave[Modes::outputs];
  Modes::step(f[e], kept + size_t(n) * kept_size + kept_modes, wave);
  for (int i = 0; i < 2 * modes; ++i) mode[(size_t(n) * 2 * modes + i) * edges + e] = wave[i];
}

// The precession and the detectors.
__global__ void step(const double* f, int edges, const double* kept, const double* grid, const double* table,
                     const int* bad, const double* inverse, const double* mode, double* ratio) {
  // The threads of a block have the same point, so they read the same constants.
  const int n = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= edges) return;
  const double* mine = kept + size_t(n) * kept_size;
  double wave[Full::outputs], input[4 * functions];
  for (int m = 0; m < 4; ++m) {
    const double* from_grid = grid + panels * per_panel + (4 * e + m) * per_mode;
    const int p = int(from_grid[0]);
    if (bad[n * panels + p]) {
      exact(2 * f[e] / (m + 1), mine, input + m * functions);
    } else {
      const double* from = table + size_t(n) * tabled + p * nodes * functions;
      for (int k = 0; k < functions; ++k) {
        double sum = 0;
        for (int i = 0; i < nodes; ++i) sum += from_grid[1 + i] * from[i * functions + k];
        input[m * functions + k] = sum;
      }
    }
  }
  Full::step(f[e], mine + kept_full, input, wave);
  for (int i = 0; i < detectors * modes; ++i) {
    const double* own = mode + (size_t(n) * 2 * modes + 2 * (i % modes)) * edges + e;
    const double factor[2] = {own[0], own[edges]};
    const C x = times(times(C{wave[2 * i], wave[2 * i + 1]}, factor), inverse + e * per_edge + 2 * i);
    ratio[(size_t(n) * per_edge + 2 * i) * edges + e] = x.re;
    ratio[(size_t(n) * per_edge + 2 * i + 1) * edges + e] = x.im;
  }
}

__global__ void reduce(int edges, const double* ratio, const double* sums, const double* turn, int phases,
                       const double* refused, double* out) {
  __shared__ double part[terms][width], total[5][2];
  const int n = blockIdx.x, t = threadIdx.x;
  double sum[terms] = {};
  const double* mine = ratio + size_t(n) * per_edge * edges;
  for (int b = t; b < edges - 1; b += width)
    for (int d = 0; d < detectors; ++d) {
      const double* table = sums + size_t(b) * per_bin + d * (per_bin / detectors);
      C left[modes], slope[modes];
      for (int k = 0; k < modes; ++k) {
        const double* x = mine + size_t(2 * (d * modes + k)) * edges + b;
        left[k] = {x[0], x[edges]};
        slope[k] = {x[1] - x[0], x[edges + 1] - x[edges]};
        const C z = plus(times(left[k], table), times(slope[k], table + 2));
        sum[2 * k] += z.re;
        sum[2 * k + 1] += z.im;
        table += 4;
      }
      for (int k = 0, pair = 0; k < modes; ++k)
        for (int l = k; l < modes; ++l, ++pair, table += 6) {
          double* s = sum + 2 * (modes + pair);
          add_conj(s, left[k], plus(times(left[l], table), times(slope[l], table + 2)));
          add_conj(s, slope[k], plus(times(left[l], table + 2), times(slope[l], table + 4)));
        }
    }
  for (int i = 0; i < terms; ++i) part[i][t] = sum[i];
  __syncthreads();
  // Each thread adds up one term.
  if (t < terms) {
    double x = 0;
    for (int i = 0; i < width; ++i) x += part[t][i];
    part[t][0] = x;
  }
  __syncthreads();
  if (t == 0) {
    double h[5][2] = {};
    for (int k = 0; k < modes; ++k)
      for (int c = 0; c < 2; ++c) h[order(k)][c] += part[2 * k + c][0];
    for (int k = 0, pair = 0; k < modes; ++k)
      for (int l = k; l < modes; ++l, ++pair) {
        const int apart = order(l) - order(k);
        if (apart) for (int c = 0; c < 2; ++c) h[apart][c] -= part[2 * (modes + pair) + c][0];
        else h[0][0] -= (k == l ? 0.5 : 1.0) * part[2 * (modes + pair)][0];
      }
    for (int m = 0; m < 5; ++m) for (int c = 0; c < 2; ++c) total[m][c] = h[m][c];
  }
  __syncthreads();
  // The log likelihood at a phase is a sum of the harmonics 0 to 4 of that phase.
  const auto at = [&](int i) {
    double x = total[0][0];
    for (int m = 1; m < 5; ++m) x += total[m][0] * turn[8 * i + 2 * m - 2] - total[m][1] * turn[8 * i + 2 * m - 1];
    return x;
  };
  double top = -INFINITY;
  for (int i = t; i < phases; i += width) top = ::fmax(top, at(i));
  part[0][t] = top;
  __syncthreads();
  top = -INFINITY;
  for (int i = 0; i < width; ++i) top = ::fmax(top, part[0][i]);
  double weight = 0;
  for (int i = t; i < phases; i += width) weight += ::exp(at(i) - top);
  __syncthreads();
  part[1][t] = weight;
  __syncthreads();
  if (t == 0) {
    double x = 0, check = total[0][0];
    for (int i = 0; i < width; ++i) x += part[1][i];
    for (int m = 1; m < 5; ++m) check += total[m][0] + total[m][1];
    out[n] = refused[n] != 0 ? -INFINITY : ::fabs(check) < INFINITY ? top + ::log(x / phases) : NAN;
  }
}
}  // namespace

namespace ffi = xla::ffi;
using Doubles = ffi::Buffer<ffi::F64>;

static ffi::Error call(cudaStream_t stream, ffi::ScratchAllocator scratch, Doubles points, Doubles f, Doubles inverse,
                       Doubles sums, Doubles turn, Doubles grid, ffi::ResultBuffer<ffi::F64> out) {
  const size_t all = out->element_count(), edges = f.element_count(), phases = turn.element_count() / 8;
  if (points.element_count() != all * Full::parameters || inverse.element_count() != edges * per_edge ||
      sums.element_count() != (edges - 1) * per_bin || grid.element_count() != panels * per_panel + 4 * edges * per_mode)
    return ffi::Error::InvalidArgument("Inconsistent sizes of the binned likelihood");
  // A large batch is evaluated in parts, which bounds the memory and the number of blocks.
  const size_t one = 8 * (kept_size + 2 + tabled + panels + (per_edge + 2 * modes) * edges + lanes::setup_held);
  const size_t part = std::min<size_t>(all, std::max<size_t>(1, std::min<size_t>(1024, (size_t(4) << 30) / one / LANES_TOGETHER)) * LANES_TOGETHER);
  const size_t blocks = (part + LANES_TOGETHER - 1) / LANES_TOGETHER;
  const size_t bytes = one * blocks * LANES_TOGETHER;
  const auto memory = scratch.Allocate(bytes);
  if (!memory) return ffi::Error(ffi::ErrorCode::kResourceExhausted, "No memory for the binned likelihood: " + std::to_string(bytes) + " bytes");
  double* ratio = static_cast<double*>(*memory);
  double* mode = ratio + part * per_edge * edges;
  double* held = mode + part * 2 * modes * edges;
  double* kept = held + blocks * LANES_TOGETHER * lanes::setup_held;
  double* table = kept + part * kept_size;
  double* refused = table + part * tabled;
  int* bad = reinterpret_cast<int*>(refused + part);
  for (size_t first = 0; first < all; first += part) {
    const int count = std::min(part, all - first), groups = (edges + 31) / 32;
    const double* some = points.typed_data() + first * Full::parameters;
    setup<<<(count + LANES_TOGETHER - 1) / LANES_TOGETHER, lanes::setup_workers * LANES_TOGETHER, 0, stream>>>(some, count, held, kept);
    angles<<<count, panels * rows, 0, stream>>>(kept, grid.typed_data(), table, bad, refused);
    carry<<<dim3(groups, count), 32, 0, stream>>>(f.typed_data(), edges, kept, mode);
    step<<<dim3(groups, count), 32, 0, stream>>>(f.typed_data(), edges, kept, grid.typed_data(), table, bad,
                                                 inverse.typed_data(), mode, ratio);
    reduce<<<count, width, 0, stream>>>(edges, ratio, sums.typed_data(), turn.typed_data(), phases, refused,
                                        out->typed_data() + first);
  }
  const cudaError_t error = cudaPeekAtLastError();
  return error == cudaSuccess ? ffi::Error::Success() : ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(error));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(mode_binning_call, call,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<ffi::ScratchAllocator>()
                                  .Arg<Doubles>()
                                  .Arg<Doubles>()
                                  .Arg<Doubles>()
                                  .Arg<Doubles>()
                                  .Arg<Doubles>()
                                  .Arg<Doubles>()
                                  .Ret<Doubles>());
