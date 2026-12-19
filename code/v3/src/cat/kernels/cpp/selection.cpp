// Allocation-free selector and selected-energy dispatcher glue.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <initializer_list>
#include <utility>
#include <torch/extension.h>
#include <cstdint>
#include <iterator>
#include <limits>
#include "native_validation.h"

namespace cat::native_validation {
void require_mutable_disjoint(
    std::initializer_list<std::pair<const at::Tensor*, const char*>> mutable_operands,
    std::initializer_list<std::pair<const at::Tensor*, const char*>> read_operands);
}

namespace cat::selection {

void launch_publish_full_active_out(
    at::Tensor trainable, at::Tensor full_descriptors, at::Tensor runtime_status, at::Tensor estimator_status,
    at::Tensor active, at::Tensor active_count, at::Tensor dormant_count,
    at::Tensor active_parameter, at::Tensor dormant_parameter, at::Tensor active_owner, at::Tensor dormant_owner,
    at::Tensor active_gradient, at::Tensor dormant_gradient, at::Tensor active_pack, at::Tensor dormant_pack,
    c10::optional<at::Tensor> mask, c10::optional<at::Tensor> operation_counts,
    c10::optional<at::Tensor> requested_mass, c10::optional<at::Tensor> selected_mass,
    c10::optional<at::Tensor> overshoot, int64_t unit_count, int64_t candidate_count, cudaStream_t stream);

void launch_probe_cuda(at::Tensor device_token, cudaStream_t stream);
void launch_vision_closure_membership_out(
    at::Tensor indices, at::Tensor count, at::Tensor owners, at::Tensor mask,
    at::Tensor channels, at::Tensor sizes, int64_t forced, at::Tensor result,
    cudaStream_t stream);
void launch_active_set_digest_out(at::Tensor indices, at::Tensor count,
                                  at::Tensor runtime_status, at::Tensor estimator_status,
                                  at::Tensor digest, cudaStream_t stream);

void launch_selector_select_out(
    at::Tensor trainable, at::Tensor forced, at::Tensor candidates,
    at::Tensor candidate_unit_ids, at::Tensor unit_offsets,
    at::Tensor unit_indices, at::Tensor unit_costs, at::Tensor unit_strata,
    at::Tensor parameter_starts, at::Tensor parameter_stops, at::Tensor variance,
    int64_t selector_mode, int64_t stratum_count, int64_t minimum_per_stratum,
    int64_t candidate_budget, int64_t selector_seed, int64_t cyclic_step,
    at::Tensor fatal_status, at::Tensor fatal_estimator_status,
    at::Tensor active_out, at::Tensor dormant_out,
    at::Tensor active_count, at::Tensor dormant_count, at::Tensor unit_scores,
    at::Tensor unit_keys, at::Tensor unit_order, at::Tensor selected_unit_mask,
    at::Tensor operation_counts, at::Tensor requested_variance_mass,
    at::Tensor selected_variance_mass, at::Tensor whole_unit_overshoot,
    at::Tensor active_parameter_descriptors,
    at::Tensor dormant_parameter_descriptors, at::Tensor active_owner_descriptors,
    at::Tensor dormant_owner_descriptors,
    at::Tensor active_forced_gradient_descriptors,
    at::Tensor dormant_forced_gradient_descriptors,
    at::Tensor active_exact_pack_descriptors,
    at::Tensor dormant_exact_pack_descriptors,
    at::Tensor active_schedule_digest_state,
    at::Tensor scan_block_sums,
    at::Tensor scan_block_offsets,
    cudaStream_t stream);

void launch_selected_mean_energy_fraction_out(
    at::Tensor active_indices, at::Tensor active_count, at::Tensor exact_values,
    at::Tensor candidate_indices,
    at::Tensor dormant_means, at::Tensor dormant_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor fraction_out, at::Tensor applicable_out,
    cudaStream_t stream);

using cat::native_validation::require_cuda_contiguous;
using cat::native_validation::require_same_device;
using cat::native_validation::require_scalar;
using cat::native_validation::require_no_overlap;

void vision_closure_membership_out(
    at::Tensor indices, at::Tensor count, at::Tensor owners, at::Tensor mask,
    at::Tensor channels, at::Tensor sizes, int64_t forced, at::Tensor result) {
  require_cuda_contiguous(indices, at::kLong, 1, "indices");
  require_cuda_contiguous(count, at::kLong, 0, "count");
  require_cuda_contiguous(owners, at::kLong, 1, "owners");
  require_cuda_contiguous(mask, at::kFloat, 1, "mask");
  require_cuda_contiguous(channels, at::kLong, 1, "channels");
  require_cuda_contiguous(sizes, at::kLong, 1, "sizes");
  require_cuda_contiguous(result, at::kLong, 1, "result");
  require_scalar(count, "count");
  TORCH_CHECK(mask.numel() == sizes.numel() && mask.numel() > 0, "closure unit sizes mismatch");
  TORCH_CHECK(result.numel() == 2 && forced >= 0 && forced <= owners.numel(),
              "closure result or forced count is invalid");
  for (const auto& operand : {count, owners, mask, channels, sizes, result})
    require_same_device(indices, operand, "closure operand");
  cat::native_validation::require_mutable_disjoint(
      {{&result, "result"}}, {{&indices, "indices"}, {&count, "count"},
      {&owners, "owners"}, {&mask, "mask"}, {&channels, "channels"}, {&sizes, "sizes"}});
  const c10::cuda::CUDAGuard guard(indices.device());
  launch_vision_closure_membership_out(indices, count, owners, mask, channels, sizes,
                                        forced, result, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void publish_full_active_out(
    at::Tensor trainable, at::Tensor full_descriptors, at::Tensor runtime_status, at::Tensor estimator_status,
    at::Tensor active, at::Tensor active_count, at::Tensor dormant_count,
    at::Tensor active_parameter, at::Tensor dormant_parameter, at::Tensor active_owner, at::Tensor dormant_owner,
    at::Tensor active_gradient, at::Tensor dormant_gradient, at::Tensor active_pack, at::Tensor dormant_pack,
    c10::optional<at::Tensor> mask, c10::optional<at::Tensor> operation_counts,
    c10::optional<at::Tensor> requested_mass, c10::optional<at::Tensor> selected_mass,
    c10::optional<at::Tensor> overshoot, int64_t unit_count, int64_t candidate_count) {
  require_cuda_contiguous(trainable, at::kLong, 1, "trainable");
  require_cuda_contiguous(full_descriptors, at::kLong, 2, "full_descriptors");
  TORCH_CHECK(full_descriptors.size(1) == 2, "full_descriptors must have two columns");
  TORCH_CHECK(unit_count >= 0 && candidate_count >= 0 && candidate_count <= trainable.numel(),
              "invalid full-active counts");
  const int64_t max_work = static_cast<int64_t>(std::numeric_limits<int>::max()) * 256;
  TORCH_CHECK(unit_count <= max_work && trainable.numel() <= max_work &&
                  full_descriptors.numel() <= max_work,
              "full-active launch size exceeds supported range");
  require_cuda_contiguous(runtime_status, at::kInt, 0, "runtime_status");
  require_cuda_contiguous(estimator_status, at::kInt, 0, "estimator_status");
  require_scalar(runtime_status, "runtime_status");
  require_scalar(estimator_status, "estimator_status");
  require_cuda_contiguous(active, at::kLong, 1, "active");
  TORCH_CHECK(active.numel() >= trainable.numel(), "active has insufficient capacity");
  require_cuda_contiguous(active_count, at::kLong, 0, "active_count");
  require_cuda_contiguous(dormant_count, at::kLong, 0, "dormant_count");
  require_scalar(active_count, "active_count");
  require_scalar(dormant_count, "dormant_count");
  const at::Tensor* descriptors[] = {&active_parameter, &dormant_parameter, &active_owner, &dormant_owner,
      &active_gradient, &dormant_gradient, &active_pack, &dormant_pack};
  for (const auto* tensor : descriptors) {
    require_cuda_contiguous(*tensor, at::kLong, 2, "descriptor output");
    TORCH_CHECK(tensor->sizes() == full_descriptors.sizes(), "descriptor output has incorrect shape");
  }
  if (mask) {
    require_cuda_contiguous(*mask, at::kFloat, 1, "mask");
    TORCH_CHECK(mask->numel() >= unit_count, "mask has insufficient capacity");
    TORCH_CHECK(mask->numel() <= max_work, "full-active mask launch size exceeds supported range");
  }
  if (operation_counts) {
    require_cuda_contiguous(*operation_counts, at::kLong, 1, "operation_counts");
    TORCH_CHECK(operation_counts->numel() >= 8, "operation_counts has insufficient capacity");
  }
  for (const auto* tensor : {requested_mass ? &*requested_mass : nullptr, selected_mass ? &*selected_mass : nullptr}) {
    if (tensor) { require_cuda_contiguous(*tensor, at::kDouble, 0, "variance mass"); require_scalar(*tensor, "variance mass"); }
  }
  if (overshoot) { require_cuda_contiguous(*overshoot, at::kLong, 0, "overshoot"); require_scalar(*overshoot, "overshoot"); }
  const at::Tensor* writes[] = {&active, &active_count, &dormant_count,
      &active_parameter, &dormant_parameter, &active_owner, &dormant_owner,
      &active_gradient, &dormant_gradient, &active_pack, &dormant_pack,
      mask ? &*mask : nullptr, operation_counts ? &*operation_counts : nullptr,
      requested_mass ? &*requested_mass : nullptr, selected_mass ? &*selected_mass : nullptr,
      overshoot ? &*overshoot : nullptr};
  const char* write_names[] = {"active", "active_count", "dormant_count",
      "active_parameter", "dormant_parameter", "active_owner", "dormant_owner",
      "active_gradient", "dormant_gradient", "active_pack", "dormant_pack",
      "mask", "operation_counts", "requested_mass", "selected_mass", "overshoot"};
  const at::Tensor* reads[] = {&trainable, &full_descriptors, &runtime_status, &estimator_status};
  const char* read_names[] = {"trainable", "full_descriptors", "runtime_status", "estimator_status"};
  for (const auto* tensor : reads) {
    require_same_device(trainable, *tensor, "full-active input");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(tensor->data_ptr()) % tensor->element_size() == 0,
                "full-active input is misaligned");
  }
  for (size_t i = 0; i < std::size(writes); ++i) {
    const auto* tensor = writes[i];
    if (!tensor) continue;
    require_same_device(trainable, *tensor, "full-active output");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(tensor->data_ptr()) % tensor->element_size() == 0,
                "full-active output is misaligned");
    for (size_t j = 0; j < std::size(reads); ++j) {
      const bool same_active = i == 0 && j == 0 && tensor->data_ptr() == reads[j]->data_ptr();
      const bool same_descriptor = i >= 3 && i <= 10 && i % 2 == 1 && j == 1 &&
          tensor->data_ptr() == reads[j]->data_ptr();
      if (!same_active && !same_descriptor) require_no_overlap(*tensor, *reads[j], write_names[i], read_names[j]);
    }
    for (size_t j = 0; j < i; ++j) {
      if (!writes[j]) continue;
      const bool same_descriptor = i >= 3 && i <= 10 && j >= 3 && j <= 10 &&
          i % 2 == j % 2 && tensor->data_ptr() == writes[j]->data_ptr();
      const bool same_mass = i == 14 && j == 13 && tensor->data_ptr() == writes[j]->data_ptr();
      if (!same_descriptor && !same_mass) require_no_overlap(*tensor, *writes[j], write_names[i], write_names[j]);
    }
  }
  const c10::cuda::CUDAGuard guard(trainable.device());
  launch_publish_full_active_out(trainable, full_descriptors, runtime_status, estimator_status,
      active, active_count, dormant_count, active_parameter, dormant_parameter, active_owner, dormant_owner,
      active_gradient, dormant_gradient, active_pack, dormant_pack, mask, operation_counts,
      requested_mass, selected_mass, overshoot, unit_count, candidate_count, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void active_set_digest_out(at::Tensor indices, at::Tensor count,
                           at::Tensor runtime_status, at::Tensor estimator_status,
                           at::Tensor digest) {
  require_cuda_contiguous(indices, at::kLong, 1, "indices");
  require_cuda_contiguous(count, at::kLong, 0, "count");
  require_cuda_contiguous(runtime_status, at::kInt, 0, "runtime_status");
  require_cuda_contiguous(estimator_status, at::kInt, 0, "estimator_status");
  require_cuda_contiguous(digest, at::kByte, 1, "digest");
  TORCH_CHECK(digest.numel() == 32, "digest must contain 32 bytes");
  for (const auto& operand : {indices, count, runtime_status, estimator_status})
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(operand.data_ptr()) % operand.element_size() == 0,
                "active-set digest operand is misaligned");
  for (const auto& operand : {count, runtime_status, estimator_status, digest})
    require_same_device(indices, operand, "active-set digest operand");
  cat::native_validation::require_mutable_disjoint(
      {{&runtime_status, "runtime_status"}, {&digest, "digest"}},
      {{&indices, "indices"}, {&count, "count"}, {&estimator_status, "estimator_status"}});
  const c10::cuda::CUDAGuard guard(indices.device());
  launch_active_set_digest_out(indices, count, runtime_status, estimator_status,
                               digest, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void probe_cuda(at::Tensor device_token) {
  require_cuda_contiguous(device_token, at::kByte, 1, "device_token");
  TORCH_CHECK(device_token.numel() == 1, "device_token must contain exactly one element");
  const c10::cuda::CUDAGuard guard(device_token.device());
  launch_probe_cuda(device_token, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void selector_select_out(
    at::Tensor trainable, at::Tensor forced, at::Tensor candidates,
    at::Tensor candidate_unit_ids, at::Tensor unit_offsets,
    at::Tensor unit_indices, at::Tensor unit_costs, at::Tensor unit_strata,
    at::Tensor parameter_starts, at::Tensor parameter_stops, at::Tensor variance,
    int64_t selector_mode, int64_t stratum_count, int64_t minimum_per_stratum,
    int64_t candidate_budget, int64_t selector_seed, int64_t cyclic_step,
    at::Tensor fatal_status, at::Tensor fatal_estimator_status,
    at::Tensor active_out, at::Tensor dormant_out,
    at::Tensor active_count, at::Tensor dormant_count, at::Tensor unit_scores,
    at::Tensor unit_keys, at::Tensor unit_order, at::Tensor selected_unit_mask,
    at::Tensor operation_counts, at::Tensor requested_variance_mass,
    at::Tensor selected_variance_mass, at::Tensor whole_unit_overshoot,
    at::Tensor active_parameter_descriptors,
    at::Tensor dormant_parameter_descriptors, at::Tensor active_owner_descriptors,
    at::Tensor dormant_owner_descriptors,
    at::Tensor active_forced_gradient_descriptors,
    at::Tensor dormant_forced_gradient_descriptors,
    at::Tensor active_exact_pack_descriptors,
    at::Tensor dormant_exact_pack_descriptors,
    at::Tensor active_schedule_digest_state,
    at::Tensor scan_block_sums,
    at::Tensor scan_block_offsets) {
  require_cuda_contiguous(trainable, at::kLong, 1, "trainable");
  require_cuda_contiguous(forced, at::kLong, 1, "forced");
  require_cuda_contiguous(candidates, at::kLong, 1, "candidates");
  require_cuda_contiguous(candidate_unit_ids, at::kLong, 1, "candidate_unit_ids");
  require_cuda_contiguous(unit_offsets, at::kLong, 1, "unit_offsets");
  require_cuda_contiguous(unit_indices, at::kLong, 1, "unit_indices");
  require_cuda_contiguous(unit_costs, at::kLong, 1, "unit_costs");
  require_cuda_contiguous(unit_strata, at::kLong, 1, "unit_strata");
  require_cuda_contiguous(parameter_starts, at::kLong, 1, "parameter_starts");
  require_cuda_contiguous(parameter_stops, at::kLong, 1, "parameter_stops");
  require_cuda_contiguous(variance, at::kFloat, 1, "variance");
  require_cuda_contiguous(fatal_status, at::kInt, -1, "fatal_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, 0, "fatal_estimator_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_same_device(trainable, fatal_estimator_status, "fatal_estimator_status");
  require_cuda_contiguous(active_out, at::kLong, 1, "active_out");
  require_cuda_contiguous(dormant_out, at::kLong, 1, "dormant_out");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(dormant_count, at::kLong, -1, "dormant_count");
  require_cuda_contiguous(unit_scores, at::kDouble, 1, "unit_scores");
  require_cuda_contiguous(unit_keys, at::kLong, 1, "unit_keys");
  require_cuda_contiguous(unit_order, at::kLong, 1, "unit_order");
  require_cuda_contiguous(selected_unit_mask, at::kFloat, 1, "selected_unit_mask");
  require_cuda_contiguous(operation_counts, at::kLong, 1, "operation_counts");
  require_cuda_contiguous(requested_variance_mass, at::kDouble, -1,
                          "requested_variance_mass");
  require_cuda_contiguous(selected_variance_mass, at::kDouble, -1,
                          "selected_variance_mass");
  require_cuda_contiguous(whole_unit_overshoot, at::kLong, -1,
                          "whole_unit_overshoot");
  require_cuda_contiguous(active_parameter_descriptors, at::kLong, 2,
                          "active_parameter_descriptors");
  require_cuda_contiguous(dormant_parameter_descriptors, at::kLong, 2,
                          "dormant_parameter_descriptors");
  require_cuda_contiguous(active_owner_descriptors, at::kLong, 2,
                          "active_owner_descriptors");
  require_cuda_contiguous(dormant_owner_descriptors, at::kLong, 2,
                          "dormant_owner_descriptors");
  require_cuda_contiguous(active_forced_gradient_descriptors, at::kLong, 2,
                          "active_forced_gradient_descriptors");
  require_cuda_contiguous(dormant_forced_gradient_descriptors, at::kLong, 2,
                          "dormant_forced_gradient_descriptors");
  require_cuda_contiguous(active_exact_pack_descriptors, at::kLong, 2,
                          "active_exact_pack_descriptors");
  require_cuda_contiguous(dormant_exact_pack_descriptors, at::kLong, 2,
                          "dormant_exact_pack_descriptors");
  require_cuda_contiguous(active_schedule_digest_state, at::kLong, 1,
                          "active_schedule_digest_state");
  require_cuda_contiguous(scan_block_sums, at::kLong, 1, "scan_block_sums");
  require_cuda_contiguous(scan_block_offsets, at::kLong, 1, "scan_block_offsets");
  TORCH_CHECK(selector_mode >= 0 && selector_mode <= 5,
              "selector_mode must be in [0, 5]");
  TORCH_CHECK(stratum_count >= 0 && minimum_per_stratum >= 0,
              "selector quota fields must be nonnegative");
  TORCH_CHECK((stratum_count == 0) == (minimum_per_stratum == 0),
              "selector quota fields must be both zero or both positive");
  TORCH_CHECK(stratum_count == 0 || selector_mode == 0 || selector_mode == 2,
              "quota-constrained selection requires full or architectural-random mode");
  TORCH_CHECK(candidate_budget >= 1 && candidate_budget <= candidates.numel(),
              "candidate_budget is outside the candidate domain");
  TORCH_CHECK(selector_seed >= 0,
              "selector_seed must be nonnegative");
  TORCH_CHECK(cyclic_step >= 0,
              "selector cyclic_step must be nonnegative");
  TORCH_CHECK(unit_costs.numel() > 0 && unit_offsets.numel() == unit_costs.numel() + 1 &&
                  unit_strata.numel() == unit_costs.numel(),
              "selector unit descriptors have invalid cardinality");
  TORCH_CHECK(candidate_unit_ids.numel() == candidates.numel(),
              "selector candidate unit lookup has invalid cardinality");
  TORCH_CHECK(unit_scores.numel() == unit_costs.numel() &&
                  unit_keys.numel() == unit_costs.numel() &&
                  unit_order.numel() == unit_costs.numel() &&
                  selected_unit_mask.numel() == unit_costs.numel(),
              "selector unit workspaces have invalid capacity");
  TORCH_CHECK(active_out.numel() >= trainable.numel() &&
                  dormant_out.numel() >= trainable.numel(),
              "selector index outputs have insufficient capacity");
  require_scalar(active_count, "active_count");
  require_scalar(dormant_count, "dormant_count");
  require_scalar(fatal_status, "fatal_status");
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(fatal_status.data_ptr<int>()) % alignof(int) == 0,
              "fatal_status must be aligned for atomic int access");
  require_scalar(requested_variance_mass, "requested_variance_mass");
  require_scalar(selected_variance_mass, "selected_variance_mass");
  require_scalar(whole_unit_overshoot, "whole_unit_overshoot");
  TORCH_CHECK(operation_counts.numel() >= 8,
              "operation_counts must contain eight counters");
  TORCH_CHECK(active_schedule_digest_state.numel() == 4,
              "active_schedule_digest_state must contain four values");
  const auto required_scan_blocks = (candidates.numel() + 255) / 256;
  TORCH_CHECK(scan_block_sums.numel() >= required_scan_blocks &&
                  scan_block_offsets.numel() >= required_scan_blocks,
              "selector scan workspaces have insufficient capacity");
  TORCH_CHECK(parameter_starts.numel() == parameter_stops.numel(),
              "selector parameter descriptor bounds have invalid cardinality");
  TORCH_CHECK(active_parameter_descriptors.size(0) == parameter_starts.numel() &&
                  dormant_parameter_descriptors.size(0) == parameter_starts.numel() &&
                  active_owner_descriptors.size(0) == parameter_starts.numel() &&
                  dormant_owner_descriptors.size(0) == parameter_starts.numel() &&
                  active_forced_gradient_descriptors.size(0) == parameter_starts.numel() &&
                  dormant_forced_gradient_descriptors.size(0) == parameter_starts.numel() &&
                  active_exact_pack_descriptors.size(0) == parameter_starts.numel() &&
                  dormant_exact_pack_descriptors.size(0) == parameter_starts.numel(),
              "selector descriptor rows must match parameter bounds");
  TORCH_CHECK(active_parameter_descriptors.size(1) == 2 &&
                  dormant_parameter_descriptors.size(1) == 2 &&
                  active_owner_descriptors.size(1) == 2 &&
                  dormant_owner_descriptors.size(1) == 2 &&
                  active_forced_gradient_descriptors.size(1) == 2 &&
                  dormant_forced_gradient_descriptors.size(1) == 2 &&
                  active_exact_pack_descriptors.size(1) == 2 &&
                  dormant_exact_pack_descriptors.size(1) == 2,
              "selector descriptor tensors must have shape [parameter_count, 2]");
  TORCH_CHECK(variance.numel() >= trainable.numel(),
              "variance capacity must cover the trainable domain");
  for (const auto& tensor : {forced, candidates, candidate_unit_ids, unit_offsets,
                             unit_indices, unit_costs, unit_strata, parameter_starts,
                             parameter_stops, variance,
                             fatal_status, fatal_estimator_status, active_out, dormant_out, active_count,
                             dormant_count, unit_scores, unit_keys, unit_order,
                             selected_unit_mask, operation_counts,
                             requested_variance_mass, selected_variance_mass,
                             whole_unit_overshoot, active_parameter_descriptors,
                             dormant_parameter_descriptors, active_owner_descriptors,
                             dormant_owner_descriptors,
                             active_forced_gradient_descriptors,
                             dormant_forced_gradient_descriptors,
                             active_exact_pack_descriptors,
                             dormant_exact_pack_descriptors,
                             active_schedule_digest_state, scan_block_sums,
                             scan_block_offsets}) {
    require_same_device(trainable, tensor, "selector tensor");
  }
  const at::Tensor read_tensors[] = {
      trainable, forced, candidates, candidate_unit_ids, unit_offsets, unit_indices,
      unit_costs, unit_strata, parameter_starts, parameter_stops, variance};
  const char* read_names[] = {
      "trainable", "forced", "candidates", "candidate_unit_ids", "unit_offsets",
      "unit_indices", "unit_costs", "unit_strata", "parameter_starts",
      "parameter_stops", "variance"};
  const at::Tensor mutable_tensors[] = {
      fatal_status, active_out, dormant_out, active_count, dormant_count, unit_scores,
      unit_keys, unit_order, selected_unit_mask, operation_counts,
      requested_variance_mass, selected_variance_mass, whole_unit_overshoot,
      active_parameter_descriptors, dormant_parameter_descriptors,
      active_owner_descriptors, dormant_owner_descriptors,
      active_forced_gradient_descriptors, dormant_forced_gradient_descriptors,
      active_exact_pack_descriptors, dormant_exact_pack_descriptors,
      active_schedule_digest_state, scan_block_sums, scan_block_offsets};
  const char* mutable_names[] = {
      "fatal_status", "active_out", "dormant_out", "active_count", "dormant_count",
      "unit_scores", "unit_keys", "unit_order", "selected_unit_mask",
      "operation_counts", "requested_variance_mass", "selected_variance_mass",
      "whole_unit_overshoot", "active_parameter_descriptors",
      "dormant_parameter_descriptors", "active_owner_descriptors",
      "dormant_owner_descriptors", "active_forced_gradient_descriptors",
      "dormant_forced_gradient_descriptors", "active_exact_pack_descriptors",
      "dormant_exact_pack_descriptors", "active_schedule_digest_state",
      "scan_block_sums", "scan_block_offsets"};
  for (size_t i = 0; i < std::size(mutable_tensors); ++i) {
    require_no_overlap(mutable_tensors[i], fatal_estimator_status,
                       mutable_names[i], "fatal_estimator_status");
    for (size_t j = 0; j < std::size(read_tensors); ++j) {
      require_no_overlap(mutable_tensors[i], read_tensors[j], mutable_names[i], read_names[j]);
    }
    for (size_t j = i + 1; j < std::size(mutable_tensors); ++j) {
      require_no_overlap(mutable_tensors[i], mutable_tensors[j],
                         mutable_names[i], mutable_names[j]);
    }
  }
  const c10::cuda::CUDAGuard guard(trainable.device());
  launch_selector_select_out(
      trainable, forced, candidates, candidate_unit_ids, unit_offsets,
      unit_indices, unit_costs, unit_strata, parameter_starts, parameter_stops,
      variance, selector_mode,
      stratum_count, minimum_per_stratum, candidate_budget, selector_seed, cyclic_step,
      fatal_status, fatal_estimator_status, active_out, dormant_out, active_count,
      dormant_count, unit_scores, unit_keys, unit_order, selected_unit_mask,
      operation_counts, requested_variance_mass, selected_variance_mass,
      whole_unit_overshoot, active_parameter_descriptors,
      dormant_parameter_descriptors, active_owner_descriptors,
      dormant_owner_descriptors, active_forced_gradient_descriptors,
      dormant_forced_gradient_descriptors, active_exact_pack_descriptors,
      dormant_exact_pack_descriptors,
      active_schedule_digest_state,
      scan_block_sums,
      scan_block_offsets,
      at::cuda::getCurrentCUDAStream());
}


void launch_publish_counted_partition_out(
    at::Tensor input_indices,
    at::Tensor input_count,
    at::Tensor trainable,
    at::Tensor forced,
    at::Tensor parameter_starts,
    at::Tensor parameter_stops,
    at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status,
    at::Tensor validation_scratch,
    at::Tensor active_out,
    at::Tensor dormant_out,
    at::Tensor active_count,
    at::Tensor dormant_count,
    at::Tensor active_parameter_descriptors,
    at::Tensor dormant_parameter_descriptors,
    at::Tensor active_owner_descriptors,
    at::Tensor dormant_owner_descriptors,
    at::Tensor active_forced_gradient_descriptors,
    at::Tensor dormant_forced_gradient_descriptors,
    at::Tensor active_exact_pack_descriptors,
    at::Tensor dormant_exact_pack_descriptors, bool validate, cudaStream_t stream);

void publish_counted_partition_out(
    at::Tensor input_indices,
    at::Tensor input_count,
    at::Tensor trainable,
    at::Tensor forced,
    at::Tensor parameter_starts,
    at::Tensor parameter_stops,
    at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status,
    at::Tensor validation_scratch,
    at::Tensor active_out,
    at::Tensor dormant_out,
    at::Tensor active_count,
    at::Tensor dormant_count,
    at::Tensor active_parameter_descriptors,
    at::Tensor dormant_parameter_descriptors,
    at::Tensor active_owner_descriptors,
    at::Tensor dormant_owner_descriptors,
    at::Tensor active_forced_gradient_descriptors,
    at::Tensor dormant_forced_gradient_descriptors,
    at::Tensor active_exact_pack_descriptors,
    at::Tensor dormant_exact_pack_descriptors) {
  const at::Tensor reads[] = {input_indices, input_count, trainable, forced,
                             parameter_starts, parameter_stops, fatal_estimator_status};
  const char* read_names[] = {"input_indices", "input_count", "trainable", "forced",
                              "parameter_starts", "parameter_stops", "fatal_estimator_status"};
  const at::Tensor outputs[] = {active_out, dormant_out, active_count, dormant_count, active_parameter_descriptors, dormant_parameter_descriptors, active_owner_descriptors, dormant_owner_descriptors, active_forced_gradient_descriptors, dormant_forced_gradient_descriptors, active_exact_pack_descriptors, dormant_exact_pack_descriptors, fatal_selector_status, validation_scratch};
  const char* output_names[] = {"active_out", "dormant_out", "active_count", "dormant_count", "active_parameter_descriptors", "dormant_parameter_descriptors", "active_owner_descriptors", "dormant_owner_descriptors", "active_forced_gradient_descriptors", "dormant_forced_gradient_descriptors", "active_exact_pack_descriptors", "dormant_exact_pack_descriptors", "fatal_selector_status", "validation_scratch"};
  for (size_t i = 0; i < std::size(reads); ++i) {
    const bool scalar = i == 1 || i == 6;
    require_cuda_contiguous(reads[i], i == 6 ? at::kInt : at::kLong,
                            scalar ? 0 : 1, read_names[i]);
    require_same_device(trainable, reads[i], read_names[i]);
    if (scalar) require_scalar(reads[i], read_names[i]);
  }
  for (size_t i = 0; i < std::size(outputs); ++i) {
    const bool status = i == 12;
    const int rank = status || i == 2 || i == 3 || i == 13 ? 0 : (i >= 4 ? 2 : 1);
    require_cuda_contiguous(outputs[i], status ? at::kInt : at::kLong, rank, output_names[i]);
    require_same_device(trainable, outputs[i], output_names[i]);
    if (rank == 0) require_scalar(outputs[i], output_names[i]);
    if (rank == 2) TORCH_CHECK(outputs[i].size(0) == parameter_starts.numel() &&
                               outputs[i].size(1) == 2, output_names[i], " must have shape [parameters,2]");
    for (size_t j = 0; j < std::size(reads); ++j) {
      const bool exact_alias = (i == 0 && j == 0) || (i == 2 && j == 1);
      if (exact_alias && outputs[i].data_ptr() == reads[j].data_ptr() &&
          outputs[i].sizes() == reads[j].sizes()) continue;
      require_no_overlap(outputs[i], reads[j], output_names[i], read_names[j]);
    }
    for (size_t j = i + 1; j < std::size(outputs); ++j)
      require_no_overlap(outputs[i], outputs[j], output_names[i], output_names[j]);
  }
  TORCH_CHECK(parameter_starts.numel() == parameter_stops.numel(), "parameter bounds differ");
  TORCH_CHECK(active_out.numel() >= trainable.numel() && dormant_out.numel() >= trainable.numel(),
              "partition output capacity is too small");
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(validation_scratch.data_ptr()) % alignof(unsigned long long) == 0,
              "validation_scratch must be aligned for 64-bit atomic operations");
  const c10::cuda::CUDAGuard guard(trainable.device());
  launch_publish_counted_partition_out(
      input_indices, input_count, trainable, forced, parameter_starts, parameter_stops, fatal_selector_status, fatal_estimator_status, validation_scratch, active_out, dormant_out, active_count, dormant_count, active_parameter_descriptors, dormant_parameter_descriptors, active_owner_descriptors, dormant_owner_descriptors, active_forced_gradient_descriptors, dormant_forced_gradient_descriptors, active_exact_pack_descriptors, dormant_exact_pack_descriptors, true, at::cuda::getCurrentCUDAStream());
}

void publish_counted_partition_trusted_out(
    at::Tensor input_indices, at::Tensor input_count, at::Tensor trainable,
    at::Tensor forced, at::Tensor parameter_starts, at::Tensor parameter_stops,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor validation_scratch, at::Tensor active_out, at::Tensor dormant_out,
    at::Tensor active_count, at::Tensor dormant_count,
    at::Tensor active_parameter_descriptors, at::Tensor dormant_parameter_descriptors,
    at::Tensor active_owner_descriptors, at::Tensor dormant_owner_descriptors,
    at::Tensor active_forced_gradient_descriptors, at::Tensor dormant_forced_gradient_descriptors,
    at::Tensor active_exact_pack_descriptors, at::Tensor dormant_exact_pack_descriptors) {
  active_count.copy_(input_count);
  dormant_count.fill_(trainable.numel());
  dormant_count.sub_(active_count);
  const c10::cuda::CUDAGuard guard(trainable.device());
  launch_publish_counted_partition_out(
      input_indices, input_count, trainable, forced, parameter_starts, parameter_stops,
      fatal_selector_status, fatal_estimator_status, validation_scratch, active_out,
      dormant_out, active_count, dormant_count, active_parameter_descriptors,
      dormant_parameter_descriptors, active_owner_descriptors, dormant_owner_descriptors,
      active_forced_gradient_descriptors, dormant_forced_gradient_descriptors,
      active_exact_pack_descriptors, dormant_exact_pack_descriptors, false,
      at::cuda::getCurrentCUDAStream());
}

void selected_mean_energy_fraction_out(
    at::Tensor active_indices, at::Tensor active_count, at::Tensor exact_values,
    at::Tensor candidate_indices,
    at::Tensor dormant_means, at::Tensor dormant_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor fraction_out, at::Tensor applicable_out) {
  require_cuda_contiguous(active_indices, at::kLong, 1, "active_indices");
  require_cuda_contiguous(active_count, at::kLong, -1, "active_count");
  require_cuda_contiguous(exact_values, at::kFloat, 1, "exact_values");
  require_cuda_contiguous(candidate_indices, at::kLong, 1, "candidate_indices");
  require_cuda_contiguous(dormant_means, at::kFloat, 1, "dormant_means");
  require_cuda_contiguous(dormant_count, at::kLong, -1, "dormant_count");
  require_cuda_contiguous(fatal_selector_status, at::kInt, -1, "fatal_selector_status");
  require_cuda_contiguous(fatal_estimator_status, at::kInt, -1, "fatal_estimator_status");
  require_cuda_contiguous(fraction_out, at::kDouble, -1, "fraction_out");
  require_cuda_contiguous(applicable_out, at::kBool, -1, "applicable_out");
  require_scalar(active_count, "active_count");
  require_scalar(dormant_count, "dormant_count");
  require_scalar(fatal_selector_status, "fatal_selector_status");
  require_scalar(fatal_estimator_status, "fatal_estimator_status");
  require_scalar(fraction_out, "fraction_out");
  require_scalar(applicable_out, "applicable_out");
  TORCH_CHECK(exact_values.numel() >= active_indices.numel(), "exact_values capacity is smaller than active indices");
  require_same_device(active_indices, active_count, "active_count");
  require_same_device(active_indices, exact_values, "exact_values");
  require_same_device(active_indices, candidate_indices, "candidate_indices");
  require_same_device(active_indices, dormant_means, "dormant_means");
  require_same_device(active_indices, dormant_count, "dormant_count");
  require_same_device(active_indices, fatal_selector_status, "fatal_selector_status");
  require_same_device(active_indices, fatal_estimator_status, "fatal_estimator_status");
  require_same_device(active_indices, fraction_out, "fraction_out");
  require_same_device(active_indices, applicable_out, "applicable_out");
  require_no_overlap(exact_values, fraction_out, "exact_values", "fraction_out");
  require_no_overlap(exact_values, applicable_out, "exact_values", "applicable_out");
  require_no_overlap(dormant_means, fraction_out, "dormant_means", "fraction_out");
  require_no_overlap(dormant_means, applicable_out, "dormant_means", "applicable_out");
  require_no_overlap(active_count, fraction_out, "active_count", "fraction_out");
  require_no_overlap(active_count, applicable_out, "active_count", "applicable_out");
  require_no_overlap(dormant_count, fraction_out, "dormant_count", "fraction_out");
  require_no_overlap(dormant_count, applicable_out, "dormant_count", "applicable_out");
  require_no_overlap(fatal_selector_status, fraction_out,
                     "fatal_selector_status", "fraction_out");
  require_no_overlap(fatal_estimator_status, fraction_out,
                     "fatal_estimator_status", "fraction_out");
  require_no_overlap(fraction_out, applicable_out, "fraction_out", "applicable_out");
  cat::native_validation::require_mutable_disjoint(
      {{&fraction_out, "fraction_out"}, {&applicable_out, "applicable_out"},
       {&fatal_estimator_status, "fatal_estimator_status"},
       {&fatal_selector_status, "fatal_selector_status"}},
      {{&active_indices, "active_indices"}, {&active_count, "active_count"}, {&exact_values, "exact_values"}, {&candidate_indices, "candidate_indices"},
       {&dormant_means, "dormant_means"}, {&dormant_count, "dormant_count"}});
  const c10::cuda::CUDAGuard guard(active_indices.device());
  launch_selected_mean_energy_fraction_out(
      active_indices, active_count, exact_values, candidate_indices, dormant_means, dormant_count,
      fatal_selector_status, fatal_estimator_status, fraction_out,
      applicable_out, at::cuda::getCurrentCUDAStream());
}

}  // namespace cat::selection
