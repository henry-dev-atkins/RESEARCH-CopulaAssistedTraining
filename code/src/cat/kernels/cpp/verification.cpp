#include <torch/library.h>

#ifdef CAT_VERIFY_CUDA_API

#include <cupti.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cat::verification {

constexpr std::size_t kNameBytes = 96;
constexpr std::size_t kSectionBytes = 64;

struct ApiRecord {
  int64_t domain = 0;
  int64_t cbid = 0;
  int64_t enter = 0;
  int64_t correlation_id = 0;
  int64_t thread_id = 0;
  int64_t step = -1;
  int64_t byte_count = 0;
  std::array<char, kNameBytes> name{};
  std::array<char, kSectionBytes> section{};
};

struct State {
  bool active = false;
  bool overflow = false;
  CUpti_SubscriberHandle subscriber = nullptr;
  std::vector<ApiRecord> records;
};

State& state() {
  static State value;
  return value;
}

std::mutex& state_mutex() {
  static std::mutex value;
  return value;
}

thread_local int64_t current_step = -1;
thread_local std::array<char, kSectionBytes> current_section{};

void require_cupti(CUptiResult result, const char* action) {
  if (result == CUPTI_SUCCESS) {
    return;
  }
  const char* message = nullptr;
  cuptiGetResultString(result, &message);
  std::string detail = message == nullptr ? "unknown CUPTI error" : message;
  throw std::runtime_error(std::string("CUPTI ") + action + " failed: " + detail);
}

bool contains(const char* value, const char* token) {
  return value != nullptr && std::strstr(value, token) != nullptr;
}

bool is_interesting_api(const char* name) {
  return contains(name, "Malloc") || contains(name, "Alloc") ||
         contains(name, "Free") || contains(name, "Memset") ||
         contains(name, "Memcpy") || contains(name, "Synchronize") ||
         contains(name, "Sync");
}

void copy_cstr(char* target, std::size_t capacity, const char* source) {
  if (capacity == 0) {
    return;
  }
  target[0] = '\0';
  if (source == nullptr) {
    return;
  }
  std::strncpy(target, source, capacity - 1);
  target[capacity - 1] = '\0';
}

int64_t current_thread_id() {
  return static_cast<int64_t>(
      std::hash<std::thread::id>{}(std::this_thread::get_id()));
}

int64_t byte_count_from_size(std::size_t value) {
  return static_cast<int64_t>(value);
}

int64_t runtime_api_byte_count(CUpti_CallbackId cbid, const void* params) {
  if (params == nullptr) {
    return 0;
  }
  switch (cbid) {
    case CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020:
      return byte_count_from_size(
          static_cast<const cudaMalloc_v3020_params*>(params)->size);
    case CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_ptsz_v11020:
      return byte_count_from_size(
          static_cast<const cudaMallocAsync_v11020_params*>(params)->size);
    case CUPTI_RUNTIME_TRACE_CBID_cudaMemset_v3020:
      return byte_count_from_size(
          static_cast<const cudaMemset_v3020_params*>(params)->count);
    case CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_v3020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaMemsetAsync_ptsz_v7000:
      return byte_count_from_size(
          static_cast<const cudaMemsetAsync_v3020_params*>(params)->count);
    case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020:
      return byte_count_from_size(
          static_cast<const cudaMemcpy_v3020_params*>(params)->count);
    case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_ptds_v7000:
      return byte_count_from_size(
          static_cast<const cudaMemcpy_ptds_v7000_params*>(params)->count);
    case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020:
    case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_ptsz_v7000:
      return byte_count_from_size(
          static_cast<const cudaMemcpyAsync_v3020_params*>(params)->count);
    default:
      return 0;
  }
}

int64_t callback_byte_count(
    CUpti_CallbackDomain domain,
    CUpti_CallbackId cbid,
    const CUpti_CallbackData* data) {
  if (domain != CUPTI_CB_DOMAIN_RUNTIME_API || data == nullptr ||
      data->callbackSite != CUPTI_API_ENTER) {
    return 0;
  }
  return runtime_api_byte_count(cbid, data->functionParams);
}

void CUPTIAPI callback(
    void*,
    CUpti_CallbackDomain domain,
    CUpti_CallbackId cbid,
    const void* cbdata) {
  const CUpti_CallbackData* data =
      static_cast<const CUpti_CallbackData*>(cbdata);
  const char* function_name =
      data == nullptr || data->functionName == nullptr ? "" : data->functionName;
  if (!is_interesting_api(function_name)) {
    return;
  }
  std::lock_guard<std::mutex> lock(state_mutex());
  State& value = state();
  if (!value.active) {
    return;
  }
  if (value.records.size() >= value.records.capacity()) {
    value.overflow = true;
    return;
  }
  ApiRecord record;
  record.domain = static_cast<int64_t>(domain);
  record.cbid = static_cast<int64_t>(cbid);
  record.enter =
      data != nullptr && data->callbackSite == CUPTI_API_ENTER ? 1 : 0;
  record.correlation_id =
      data == nullptr ? 0 : static_cast<int64_t>(data->correlationId);
  record.thread_id = current_thread_id();
  record.step = current_step;
  record.byte_count = callback_byte_count(domain, cbid, data);
  copy_cstr(record.name.data(), record.name.size(), function_name);
  copy_cstr(record.section.data(), record.section.size(), current_section.data());
  value.records.push_back(record);
}

void start(int64_t capacity) {
  if (capacity <= 0) {
    throw std::invalid_argument("verification callback capacity must be positive");
  }
  std::lock_guard<std::mutex> lock(state_mutex());
  State& value = state();
  if (value.subscriber != nullptr) {
    require_cupti(cuptiUnsubscribe(value.subscriber), "unsubscribe");
    value.subscriber = nullptr;
  }
  value.records.clear();
  value.records.reserve(static_cast<std::size_t>(capacity));
  value.overflow = false;
  require_cupti(cuptiSubscribe(&value.subscriber, callback, nullptr), "subscribe");
  require_cupti(
      cuptiEnableDomain(1, value.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API),
      "enable runtime callback domain");
  require_cupti(
      cuptiEnableDomain(1, value.subscriber, CUPTI_CB_DOMAIN_DRIVER_API),
      "enable driver callback domain");
  value.active = true;
}

void stop() {
  std::lock_guard<std::mutex> lock(state_mutex());
  State& value = state();
  value.active = false;
  if (value.subscriber != nullptr) {
    require_cupti(cuptiEnableDomain(0, value.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API), "disable runtime callback domain");
    require_cupti(cuptiEnableDomain(0, value.subscriber, CUPTI_CB_DOMAIN_DRIVER_API), "disable driver callback domain");
    require_cupti(cuptiUnsubscribe(value.subscriber), "unsubscribe");
    value.subscriber = nullptr;
  }
  current_step = -1;
  current_section[0] = '\0';
}

void set_section(int64_t step, const std::string& section) {
  if (step < 0) {
    throw std::invalid_argument("verification step must be nonnegative");
  }
  if (section.empty()) {
    throw std::invalid_argument("verification section must be non-empty");
  }
  current_step = step;
  copy_cstr(current_section.data(), current_section.size(), section.c_str());
}

void clear_section() {
  current_step = -1;
  current_section[0] = '\0';
}

std::string escape_json(const char* value) {
  std::ostringstream output;
  for (const char* ptr = value; ptr != nullptr && *ptr != '\0'; ++ptr) {
    if (*ptr == '"' || *ptr == '\\') {
      output << '\\';
    }
    output << *ptr;
  }
  return output.str();
}

std::vector<std::string> records() {
  std::lock_guard<std::mutex> lock(state_mutex());
  std::vector<std::string> output;
  output.reserve(state().records.size());
  for (const ApiRecord& record : state().records) {
    std::ostringstream line;
    line << "{\"kind\":\"" << escape_json(record.name.data()) << "\""
         << ",\"name\":\"" << escape_json(record.name.data()) << "\""
         << ",\"domain\":" << record.domain
         << ",\"cbid\":" << record.cbid
         << ",\"enter\":" << record.enter
         << ",\"correlation_id\":" << record.correlation_id
         << ",\"thread_id\":" << record.thread_id
         << ",\"step\":" << record.step
         << ",\"section\":\"" << escape_json(record.section.data()) << "\""
         << ",\"byte_count\":" << record.byte_count << "}";
    output.push_back(line.str());
  }
  return output;
}

bool had_overflow() {
  std::lock_guard<std::mutex> lock(state_mutex());
  return state().overflow;
}

int64_t record_count() {
  std::lock_guard<std::mutex> lock(state_mutex());
  return static_cast<int64_t>(state().records.size());
}

}  // namespace cat::verification

#endif
