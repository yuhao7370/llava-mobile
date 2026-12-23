#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor_ptr.h>
#include <executorch/extension/threadpool/threadpool.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/runtime/core/hierarchical_allocator.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#define LLAVA_API extern "C" __declspec(dllexport)
#else
#define LLAVA_API extern "C" __attribute__((visibility("default")))
#endif

using executorch::extension::Module;
using executorch::runtime::EValue;
using executorch::runtime::Error;
using executorch::aten::ScalarType;
static thread_local std::string last_error;
static std::once_flag initialized;

struct PlannedMemory {
  std::vector<std::vector<uint8_t>> buffers;
  std::vector<executorch::runtime::Span<uint8_t>> spans;
  std::unique_ptr<executorch::runtime::HierarchicalAllocator> allocator;
  size_t state_bytes = 0;
};
using Workspace = std::shared_ptr<PlannedMemory>;
struct LoadedModule {
  // The module must die before its externally owned planned-memory allocator.
  Workspace memory;
  std::unique_ptr<Module> module;
};

static Workspace make_workspace(const std::vector<size_t>& sizes) {
  auto memory = std::make_shared<PlannedMemory>();
  memory->buffers.reserve(sizes.size()); memory->spans.reserve(sizes.size());
  for (size_t size : sizes) {
    if (size > 1024ULL * 1024 * 1024 - memory->state_bytes) throw std::runtime_error("workspace exceeds 1 GiB");
    memory->buffers.emplace_back(size, 0);
    auto& buffer = memory->buffers.back();
    memory->spans.emplace_back(buffer.data(), buffer.size());
    memory->state_bytes += size;
  }
  memory->allocator = std::make_unique<executorch::runtime::HierarchicalAllocator>(
      executorch::runtime::Span(memory->spans.data(), memory->spans.size()));
  return memory;
}

LLAVA_API const char* llava_engine_version() { return "executorch-1.5.1/3b60683923245cf472b7323426920e15623ba361"; }
LLAVA_API const char* llava_engine_error() { return last_error.c_str(); }
static void* load_module(const char* path, bool expose_state, Workspace shared = {}) {
  try {
    last_error.clear();
    if (!path || !*path) { last_error = "missing model path"; return nullptr; }
    std::call_once(initialized, [] {
      executorch::runtime::runtime_init();
      // This runtime is private to the application and is initialized before
      // any module/worker executes. Rust permits only one inference at a time.
      executorch::extension::threadpool::get_threadpool()->_unsafe_reset_threadpool(4);
    });
    auto loaded = std::make_unique<LoadedModule>();
    loaded->module = std::make_unique<Module>(path, Module::LoadMode::Mmap);
    if (expose_state) {
      auto meta = loaded->module->method_meta("forward");
      if (!meta.ok()) { last_error = "method_meta error"; return nullptr; }
      const size_t count = meta->num_memory_planned_buffers();
      std::vector<size_t> sizes;
      sizes.reserve(count);
      size_t total = 0;
      for (size_t i = 0; i < count; ++i) {
        auto size = meta->memory_planned_buffer_size(i);
        auto device = meta->memory_planned_buffer_device(i);
        if (!size.ok() || !device.ok() || !device->is_cpu() || size.get() < 0 ||
            static_cast<uint64_t>(size.get()) > 1024ULL * 1024 * 1024 - total) {
          last_error = "invalid or unsupported planned-memory state"; return nullptr;
        }
        sizes.push_back(static_cast<size_t>(size.get())); total += sizes.back();
      }
      if (shared) {
        if (shared->buffers.size() < count) { last_error = "workspace has too few buffers"; return nullptr; }
        for (size_t i = 0; i < count; ++i) if (shared->buffers[i].size() < sizes[i]) {
          last_error = "workspace buffer too small"; return nullptr;
        }
        loaded->memory = std::move(shared);
      } else loaded->memory = make_workspace(sizes);
    }
    const auto error = loaded->module->load_method("forward", loaded->memory ? loaded->memory->allocator.get() : nullptr);
    if (error != Error::Ok) { last_error = "load_method error " + std::to_string(static_cast<int>(error)); return nullptr; }
    return loaded.release();
  } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
  catch (...) { last_error = "native load exception"; return nullptr; }
}
LLAVA_API void* llava_module_load(const char* path) { return load_module(path, false); }
// Experimental same-process state snapshots: caller binds bytes to one exact
// verified PTE and runtime. Not a portable checkpoint or a serialization format.
LLAVA_API void* llava_module_load_stream(const char* path) { return load_module(path, true); }
// Shared workspaces may only be used by sequential executions. Module handles
// retain shared ownership, so destroying the workspace handle cannot dangle them.
LLAVA_API void* llava_workspace_create(const size_t* sizes, size_t count) {
  try {
    last_error.clear();
    if (!sizes || count == 0 || count > 64) { last_error = "invalid workspace sizes"; return nullptr; }
    return new Workspace(make_workspace(std::vector<size_t>(sizes, sizes + count)));
  } catch (const std::exception& e) { last_error = e.what(); return nullptr; }
  catch (...) { last_error = "workspace allocation failed"; return nullptr; }
}
LLAVA_API void llava_workspace_destroy(void* handle) { delete static_cast<Workspace*>(handle); }
LLAVA_API void* llava_module_load_shared(const char* path, void* workspace) {
  if (!workspace) { last_error = "missing workspace"; return nullptr; }
  return load_module(path, true, *static_cast<Workspace*>(workspace));
}
LLAVA_API void llava_module_destroy(void* handle) { delete static_cast<LoadedModule*>(handle); }
LLAVA_API size_t llava_module_state_size(void* handle) {
  auto* loaded = static_cast<LoadedModule*>(handle);
  return loaded && loaded->memory ? loaded->memory->state_bytes : 0;
}
LLAVA_API int llava_module_state_copy(void* handle, void* data, size_t bytes, int restore) {
  auto* loaded = static_cast<LoadedModule*>(handle);
  if (!loaded || !loaded->memory || !data || bytes != loaded->memory->state_bytes || (restore != 0 && restore != 1)) {
    last_error = "invalid state buffer"; return 1;
  }
  auto* cursor = static_cast<uint8_t*>(data);
  for (auto& buffer : loaded->memory->buffers) {
    if (!buffer.empty()) {
      if (restore) std::memcpy(buffer.data(), cursor, buffer.size());
      else std::memcpy(cursor, buffer.data(), buffer.size());
      cursor += buffer.size();
    }
  }
  return 0;
}

// Regions are [buffer_id, byte_offset, byte_length] triples generated from the
// exact PTE's initialized mutable tensors. Validate the complete request before
// any copy so an invalid region cannot partially mutate a live KV cache.
LLAVA_API int llava_module_state_copy_regions(void* handle, const uint64_t* regions,
    size_t count, void* data, size_t bytes, int restore) {
  last_error.clear();
  auto* loaded = static_cast<LoadedModule*>(handle);
  if (!loaded || !loaded->memory || !regions || count == 0 || count > 64 || !data || (restore != 0 && restore != 1)) {
    last_error = "invalid state regions"; return 1;
  }
  size_t total = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto id = regions[i * 3], offset = regions[i * 3 + 1], length = regions[i * 3 + 2];
    if (id >= loaded->memory->buffers.size() || length == 0 || offset > loaded->memory->buffers[id].size() ||
        length > loaded->memory->buffers[id].size() - offset || length > bytes - total) {
      last_error = "state region outside workspace"; return 1;
    }
    for (size_t j = 0; j < i; ++j) {
      if (id == regions[j * 3] && offset < regions[j * 3 + 1] + regions[j * 3 + 2] && regions[j * 3 + 1] < offset + length) {
        last_error = "overlapping state regions"; return 1;
      }
    }
    total += static_cast<size_t>(length);
  }
  if (total != bytes) { last_error = "state payload size mismatch"; return 1; }
  auto* cursor = static_cast<uint8_t*>(data);
  for (size_t i = 0; i < count; ++i) {
    auto* buffer = loaded->memory->buffers[regions[i * 3]].data() + regions[i * 3 + 1];
    const size_t length = static_cast<size_t>(regions[i * 3 + 2]);
    if (restore) std::memcpy(buffer, cursor, length); else std::memcpy(cursor, buffer, length);
    cursor += length;
  }
  return 0;
}

// Synchronous, caller-owned input/output storage. kind=0 means int64 tokens,
// kind=1 float32 hidden/image values; position<0 means no position argument.
LLAVA_API int llava_module_forward_positions(void* handle, int kind, const void* input,
    size_t input_items, const int64_t* shape, size_t rank, const int64_t* positions, size_t position_count,
    float* output, size_t output_items) {
  try {
    last_error.clear();
    if (!handle || !input || !shape || !output || rank < 1 || rank > 4 || (kind != 0 && kind != 1)) {
      last_error = "invalid native arguments"; return 1;
    }
    size_t count = 1;
    std::vector<executorch::aten::SizesType> sizes;
    for (size_t i = 0; i < rank; ++i) {
      if (shape[i] <= 0 || shape[i] > std::numeric_limits<int32_t>::max() || count > input_items / static_cast<size_t>(shape[i])) {
        last_error = "invalid input shape"; return 1;
      }
      count *= static_cast<size_t>(shape[i]); sizes.push_back(static_cast<executorch::aten::SizesType>(shape[i]));
    }
    if (count != input_items) { last_error = "input size mismatch"; return 1; }
    auto tensor = executorch::extension::make_tensor_ptr(sizes, const_cast<void*>(input), kind == 0 ? ScalarType::Long : ScalarType::Float);
    std::vector<EValue> arguments{EValue(*tensor)};
    if (position_count > 4 || (position_count && !positions)) { last_error = "invalid positions"; return 1; }
    for (size_t i = 0; i < position_count; ++i) if (positions[i] < 0 || positions[i] >= 1024) {
      last_error = "position outside supported context"; return 1;
    }
    auto pos = executorch::extension::make_tensor_ptr(
        {static_cast<int32_t>(position_count ? position_count : 1)}, const_cast<int64_t*>(positions), ScalarType::Long);
    if (position_count) arguments.emplace_back(*pos);
    auto values = static_cast<LoadedModule*>(handle)->module->forward(arguments);
    if (!values.ok()) { last_error = "forward error " + std::to_string(static_cast<int>(values.error())); return 1; }
    if (values->size() != 1 || !values->at(0).isTensor()) { last_error = "unexpected native output"; return 1; }
    auto result = values->at(0).toTensor();
    if (result.scalar_type() != ScalarType::Float || static_cast<size_t>(result.numel()) != output_items) {
      last_error = "output dtype or shape mismatch"; return 1;
    }
    size_t stride = 1;
    for (int i = result.dim() - 1; i >= 0; --i) {
      if (result.size(i) > 1 && static_cast<size_t>(result.strides()[i]) != stride) { last_error = "noncontiguous output"; return 1; }
      stride *= result.size(i);
    }
    const auto* data = result.const_data_ptr<float>();
    for (size_t i = 0; i < output_items; ++i) if (!std::isfinite(data[i])) { last_error = "nonfinite native output"; return 1; }
    std::memcpy(output, data, output_items * sizeof(float));
    return 0;
  } catch (const std::exception& e) { last_error = e.what(); return 1; }
  catch (...) { last_error = "native execution exception"; return 1; }
}

// Preserve the original scalar-position ABI for existing LLaVA clients.
LLAVA_API int llava_module_forward(void* handle, int kind, const void* input,
    size_t items, const int64_t* shape, size_t rank, int64_t position,
    float* output, size_t output_items) {
  return llava_module_forward_positions(handle, kind, input, items, shape, rank,
      &position, position < 0 ? 0 : 1, output, output_items);
}

// Exact checkpoint BF16 weights are shared by token lookup and the tied head.
// The caller owns a verified read-only mapping for the duration of this call.
// A small per-row FP32 accumulator avoids a second 1 GB decoded weight copy.
LLAVA_API int llava_bf16_head(const uint16_t* weights, size_t weight_items,
    const float* hidden, const float* norm, size_t width, float* logits, size_t rows) {
  try {
    last_error.clear();
    if (!weights || !hidden || !norm || !logits || width == 0 || width > 16384 ||
        width % 8 || rows == 0 || rows > 300000 || weight_items / width != rows || weight_items % width) {
      last_error = "invalid tied head shape"; return 1;
    }
    float sum = 0;
    for (size_t j = 0; j < width; ++j) sum += hidden[j] * hidden[j];
    const float scale = 1.0f / std::sqrt(sum / width + 1e-6f);
    std::vector<float> x(width);
    for (size_t j = 0; j < width; ++j) x[j] = hidden[j] * scale * (1.0f + norm[j]);
    executorch::extension::threadpool::get_threadpool()->run([&](size_t task) {
      const size_t end = std::min(rows, (task + 1) * 256);
      for (size_t i = task * 256; i < end; ++i) {
        float acc[8] = {};
        for (size_t j = 0; j < width; j += 8) {
          for (size_t k = 0; k < 8; ++k) {
            uint32_t bits = static_cast<uint32_t>(weights[i * width + j + k]) << 16;
            float w; std::memcpy(&w, &bits, sizeof(w));
            acc[k] += w * x[j + k];
          }
        }
        logits[i] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
      }
    }, (rows + 255) / 256);
    for (size_t i = 0; i < rows; ++i) if (!std::isfinite(logits[i])) { last_error = "nonfinite tied head"; return 1; }
    return 0;
  } catch (const std::exception& e) { last_error = e.what(); return 1; }
  catch (...) { last_error = "tied head exception"; return 1; }
}
