// Sole PyTorch dispatcher registration site for CAT native operations.
#include <Python.h>
#include <torch/library.h>

#include <string>
#include <vector>

namespace cat::lowrank {

std::vector<int64_t> lowrank_observe_workspace_sizes(int64_t d, int64_t r_max, int64_t device_index);

void lowrank_query_checked_add_probe(
    at::Tensor flops_out, at::Tensor measurement_error, int64_t field,
    int64_t remaining, int64_t addend);

void lowrank_state_token_out(
    at::Tensor state_token, at::Tensor previous_token, at::Tensor mu, at::Tensor D,
    at::Tensor U_storage, at::Tensor token_partials, at::Tensor observation_count,
    at::Tensor factor_width, at::Tensor observe_i64, at::Tensor observe_f64,
    at::Tensor active_count, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, int64_t global_step, bool commit);

void compact_indexed_values_copy_out(
    at::Tensor source, at::Tensor indices, at::Tensor count, at::Tensor domain_size,
    at::Tensor values_out, at::Tensor device_status, at::Tensor first_failed_step,
    int64_t global_step);

void lowrank_observe_active_compact_out(
    at::Tensor mu, at::Tensor D, at::Tensor U_storage, at::Tensor factor_width,
    at::Tensor observation_count, at::Tensor observe_i64, at::Tensor observe_f64,
    at::Tensor history_count, at::Tensor history_pending_index, at::Tensor history_epoch,
    at::Tensor history_sequence_base, at::Tensor history_sequence,
    at::Tensor history_negative_rows,
    at::Tensor rank_projection_block_fidelity, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor A, at::Tensor active_count,
    at::Tensor g_A, at::Tensor expected_warmup_observations, int64_t r_max, double d_max,
    double eig_tol, double eig_abs_tol, double residual_abs_tol, double residual_rel_tol,
    at::Tensor operation_facts, at::Tensor flops_out, at::Tensor measurement_error,
    at::Tensor first_failed_step, int64_t global_step, at::Tensor algorithm_workspace,
    at::Tensor solver_workspace);

void lowrank_observation_history_reset(
    at::Tensor history_count, at::Tensor history_pending_index, at::Tensor history_epoch,
    at::Tensor history_sequence_base, at::Tensor history_sequence,
    at::Tensor history_negative_rows, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status);

void lowrank_posterior_compact_values_out(
    at::Tensor D, at::Tensor U_storage, at::Tensor mu, at::Tensor factor_width,
    at::Tensor A, at::Tensor active_count, at::Tensor S, at::Tensor dormant_count,
    at::Tensor g_A, double projection_ridge, double d_min, double d_max,
    double symmetry_atol, double reference_rtol, int64_t solve_failure_policy,
    double jitter_initial, double jitter_multiplier, double jitter_max,
    double condition_warn, double condition_fail, double solve_clamp_fraction_warn,
    double solve_clamp_fraction_fail, double cond_var_abs_tol, double cond_var_rel_tol,
    bool project_small_matrices, bool write_mean, bool write_conditional_variance,
    bool write_unconditional_variance, bool write_conditional_trace,
    bool write_unconditional_trace, bool write_rb_gain, at::Tensor mean_out,
    at::Tensor conditional_out, at::Tensor unconditional_out, at::Tensor query_i64,
    at::Tensor query_f64, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor operation_facts, at::Tensor flops_out,
    at::Tensor measurement_error, at::Tensor first_failed_step, int64_t global_step,
    at::Tensor algorithm_workspace, at::Tensor solver_workspace);

}  // namespace cat::lowrank

namespace cat::variance {

void lowrank_variance_out(
    at::Tensor diagonal, at::Tensor factor, at::Tensor factor_width,
    at::Tensor fatal_estimator_status, at::Tensor fatal_selector_status, at::Tensor variance_out);

}  // namespace cat::variance


namespace cat::linear {

void linear_all_active_backward_values(
    at::Tensor input, at::Tensor grad_output, int64_t coordinate_count,
    int64_t weight_start, int64_t bias_start, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out);

void linear_selected_row_backward_values(
    at::Tensor input_flat, at::Tensor logits, at::Tensor target,
    at::Tensor residual_workspace,
    at::Tensor active_indices, at::Tensor active_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out);

void warmup_range_update_out(at::Tensor values, at::Tensor minimum, at::Tensor maximum, at::Tensor selector_status, at::Tensor estimator_status);
void warmup_range_check_out(at::Tensor minimum, at::Tensor maximum, at::Tensor selector_status, at::Tensor estimator_status);

void host_estimator_count_gate_out(
    at::Tensor active, at::Tensor dormant, int64_t dimension, at::Tensor selector_status,
    at::Tensor estimator_status, at::Tensor gated_active, at::Tensor gated_dormant);

void validate_exact_values_out(
    at::Tensor exact_values, at::Tensor active_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status);

void prepare_exact_output_out(
    at::Tensor exact_values, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status);

void linear_full_row_backward_values(
    at::Tensor input_flat, at::Tensor logits, at::Tensor target,
    at::Tensor residual_workspace, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor values_out);

void linear_selected_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out);

void linear_selected_input_adjoint_out(
    at::Tensor grad_output, at::Tensor weight_full, at::Tensor selected_channel_ordinals,
    at::Tensor selected_channel_count, int64_t input_features, int64_t output_features,
    at::Tensor fatal_selector_status, at::Tensor output_compact);

}  // namespace cat::linear

namespace cat::convolution {

void conv2d_all_active_selected_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out);
void conv2d_all_active_cudnn_filter_gradient_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias, int64_t algorithm,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out, at::Tensor workspace);
void conv2d_selected_cudnn_filter_gradient_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, bool has_bias, int64_t algorithm,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out, at::Tensor workspace);
int64_t conv2d_all_active_cudnn_filter_workspace_bytes(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, int64_t device_index);
int64_t conv2d_all_active_cudnn_filter_algorithm(
    int64_t batch, int64_t input_channels, int64_t input_h, int64_t input_w,
    int64_t output_channels, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    int64_t dilation_h, int64_t dilation_w, int64_t groups, int64_t device_index);

void conv2d_selected_output_channel_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_channels, int64_t kernel_h, int64_t kernel_w, int64_t stride_h,
    int64_t stride_w, int64_t padding_h, int64_t padding_w, int64_t dilation_h,
    int64_t dilation_w, int64_t groups, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out);

void conv2d_input_adjoint_out(
    at::Tensor grad_output, at::Tensor weight, int64_t output_n,
    int64_t output_c, int64_t output_h, int64_t output_w, int64_t stride_h,
    int64_t stride_w, int64_t padding_h, int64_t padding_w, int64_t dilation_h,
    int64_t dilation_w, int64_t groups, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor output);
void conv2d_selected_input_adjoint_out(
    at::Tensor grad_output_selected, at::Tensor weight_selected,
    at::Tensor selected_channels, int64_t output_n, int64_t output_c,
    int64_t output_h, int64_t output_w, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t dilation_h, int64_t dilation_w,
    int64_t groups, int64_t out_channels, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor output);

void conv_out_channel_ordinals_from_parameter_map_out(
    at::Tensor active_indices, at::Tensor active_count, at::Tensor conv2_weight_starts,
    at::Tensor conv2_weight_stops, at::Tensor conv2_bias_starts, at::Tensor conv2_bias_stops,
    at::Tensor classifier_segment_starts, at::Tensor classifier_segment_stops,
    at::Tensor forced_span_starts, at::Tensor forced_span_stops, at::Tensor total_coordinate_bound,
    at::Tensor selected_channel_ordinals, at::Tensor selected_channel_count,
    at::Tensor fatal_selector_status);

}  // namespace cat::convolution

namespace cat::pooling {

void maxpool2d_adjoint_out(
    at::Tensor grad_output, at::Tensor indices, int64_t output_n,
    int64_t output_c, int64_t output_h, int64_t output_w, int64_t kernel_h,
    int64_t kernel_w, int64_t stride_h, int64_t stride_w, int64_t padding_h,
    int64_t padding_w, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output);

void maxpool2d_selected_adjoint_out(
    at::Tensor grad_output_selected, at::Tensor indices_selected,
    at::Tensor selected_channels, int64_t output_n, int64_t output_c,
    int64_t output_h, int64_t output_w, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor output);

}  // namespace cat::pooling

namespace cat::batchnorm {

void batchnorm2d_input_adjoint_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight, at::Tensor mean,
    at::Tensor invstd, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor output);

at::Tensor batchnorm2d_all_active_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor weight,
    at::Tensor save_mean, at::Tensor save_invstd, at::Tensor reserve,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t channels, double epsilon, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status,
    at::Tensor values_out);

void batchnorm2d_selected_affine_backward_values(
    at::Tensor input, at::Tensor grad_output, at::Tensor mean, at::Tensor invstd,
    at::Tensor active_indices, at::Tensor active_count, int64_t coordinate_count, int64_t weight_start,
    int64_t bias_start, int64_t channels, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor values_out);

}  // namespace cat::batchnorm

namespace cat::residual {

void residual_block_forward_out(
    at::Tensor input, at::Tensor active_mask, int64_t site_ordinal,
    at::Tensor element_count, at::Tensor conv1_weight, at::Tensor bn1_weight,
    at::Tensor bn1_bias, at::Tensor bn1_running_mean, at::Tensor bn1_running_var,
    at::Tensor conv2_weight, at::Tensor bn2_weight, at::Tensor bn2_bias,
    at::Tensor bn2_running_mean, at::Tensor bn2_running_var, double bn_eps,
    double bn_momentum, at::Tensor output, at::Tensor conv1_state,
    at::Tensor bn1_state, at::Tensor relu1_state, at::Tensor conv2_state,
    at::Tensor bn2_state, at::Tensor add_state, at::Tensor bn1_batch_stats,
    at::Tensor bn2_batch_stats, at::Tensor fatal_status);

void residual_block_forward_active_out(
    at::Tensor input, at::Tensor active_mask, int64_t site_ordinal,
    at::Tensor element_count, at::Tensor conv1_weight, at::Tensor bn1_weight,
    at::Tensor bn1_bias, at::Tensor bn1_running_mean, at::Tensor bn1_running_var,
    at::Tensor conv2_weight, at::Tensor bn2_weight, at::Tensor bn2_bias,
    at::Tensor bn2_running_mean, at::Tensor bn2_running_var, double bn_eps,
    double bn_momentum, at::Tensor output, at::Tensor conv1_state,
    at::Tensor bn1_state, at::Tensor relu1_state, at::Tensor conv2_state,
    at::Tensor bn2_state, at::Tensor add_state, at::Tensor bn1_batch_stats,
    at::Tensor bn2_batch_stats, at::Tensor fatal_status);

void residual_block_backward_values_out(
    at::Tensor grad_output, at::Tensor input, at::Tensor active_mask,
    int64_t site_ordinal, at::Tensor element_count, at::Tensor conv1_weight,
    at::Tensor conv2_weight, at::Tensor bn1_weight, at::Tensor bn2_weight,
    at::Tensor conv1_state, at::Tensor bn1_state, at::Tensor relu1_state,
    at::Tensor conv2_state, at::Tensor bn2_state, at::Tensor add_state,
    at::Tensor bn1_batch_stats, at::Tensor bn2_batch_stats,
    at::Tensor active_indices, at::Tensor active_count, int64_t coordinate_count, int64_t conv1_weight_start,
    int64_t conv2_weight_start, int64_t bn1_weight_start, int64_t bn1_bias_start,
    int64_t bn2_weight_start, int64_t bn2_bias_start, at::Tensor backward_workspace,
    at::Tensor reduction_workspace, at::Tensor input_grad,
    at::Tensor values_out, at::Tensor fatal_status, at::Tensor fatal_estimator_status);

}  // namespace cat::residual

namespace cat::attention {

void attention_head_backward_values_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out);

void ffn_block_backward_values_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out);

}  // namespace cat::attention

namespace cat::moe {

void moe_guarded_scratch_zero_out(at::Tensor source, at::Tensor weights, at::Tensor router,
                                  at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status);

void moe_merge_route_status_out(at::Tensor route_status, at::Tensor update_guard);

void moe_route_activity_out(at::Tensor pre_indices, at::Tensor post_indices,
                            at::Tensor activity_out, at::Tensor fatal_selector_status);

void moe_route_pack_out(
    at::Tensor top_indices, at::Tensor positions_out, at::Tensor ranks_out,
    at::Tensor counts_out, at::Tensor fatal_selector_status);

void moe_expert_dispatch_out(
    at::Tensor input, at::Tensor positions, at::Tensor ranks,
    at::Tensor route_count, at::Tensor route_weights,
    at::Tensor linear1_weight, at::Tensor linear1_bias,
    at::Tensor linear2_weight, at::Tensor linear2_bias,
    double dropout_probability, int64_t seed, at::Tensor fatal_status,
    at::Tensor input_out, at::Tensor pre_gelu_out, at::Tensor mask_out, at::Tensor dropped_out,
    at::Tensor values_out, at::Tensor mixed_out);

void moe_expert_backward_out(
    at::Tensor input, at::Tensor pre_gelu, at::Tensor mask, at::Tensor dropped,
    at::Tensor values, at::Tensor residual_adjoint,
    at::Tensor positions, at::Tensor ranks, at::Tensor route_count,
    at::Tensor route_weights, at::Tensor linear1_weight, at::Tensor linear2_weight,
    double dropout_probability, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor source_adjoint_out, at::Tensor route_weight_adjoint_out,
    at::Tensor pre_adjoint_out, at::Tensor output_adjoint_out);

void moe_active_expert_backward_values_from_state_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor active_indices,
    at::Tensor active_count, at::Tensor route_count, int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status, at::Tensor values_out);

void moe_all_active_expert_backward_values_from_state_out(
    at::Tensor input, at::Tensor grad_output, at::Tensor route_count,
    int64_t coordinate_count, int64_t weight_start, int64_t bias_start,
    int64_t out_features, int64_t in_features, bool has_bias,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out);

}  // namespace cat::moe

namespace cat::embedding {

void embedding_selected_backward_values_out(
    at::Tensor row_ids, at::Tensor grad_output, at::Tensor selected_tiles,
    at::Tensor active_indices,
    at::Tensor active_count, int64_t weight_start, int64_t row_count,
    int64_t embedding_dim, at::Tensor fatal_status, at::Tensor values_out);

void tied_embedding_backward_values_out(
    at::Tensor logits_adjoint, at::Tensor final_norm, at::Tensor hidden_adjoint,
    at::Tensor token_ids, at::Tensor active_indices, at::Tensor active_count,
    int64_t coordinate_count, int64_t weight_start, int64_t row_count,
    int64_t embedding_dim, at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor values_out);

}  // namespace cat::embedding

namespace cat::dropout {

void seeded_dropout_out(at::Tensor input, double probability, int64_t seed,
                             at::Tensor element_count, at::Tensor fatal_status,
                             at::Tensor mask_out, at::Tensor output_out);

void seeded_dropout_backward_out(at::Tensor grad_output, at::Tensor mask,
                                      double probability, at::Tensor element_count,
                                      at::Tensor fatal_status, at::Tensor grad_input_out);

}  // namespace cat::dropout

namespace cat::temporal {

void last_exact_query_compact_out(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t);
void cumulative_mean_query_compact_out(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t);
void ema_query_compact_out(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t);
void max_lookback_mean_query_compact_out(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t);

void last_exact_observe_compact_out(
    at::Tensor last_value, at::Tensor observed, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step);
void cumulative_mean_observe_compact_out(
    at::Tensor mean, at::Tensor count, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step);
void ema_observe_compact_out(
    at::Tensor ema, at::Tensor observed, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, double decay, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step);
void loss_sampler_sequential_ema_update_out(
    at::Tensor ema, at::Tensor sorted_ids, at::Tensor sorted_values,
    at::Tensor update_count, double decay);
void cifar_augmentation_plan_out(
    at::Tensor source_ids, int64_t root_low, int64_t root_high,
    int64_t epoch_low, int64_t epoch_high, at::Tensor top, at::Tensor left, at::Tensor flip);
void max_lookback_mean_observe_compact_out(
    at::Tensor history, at::Tensor running_sum, at::Tensor write_position,
    at::Tensor valid_count, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    int64_t lookback, at::Tensor selector_status, at::Tensor estimator_status,
    at::Tensor first_failed_step, int64_t global_step);
void warmup_mean_observe_compact_out(
    at::Tensor mean, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    int64_t next_count);
void history_svd_observe_compact_out(
    at::Tensor row, at::Tensor mask, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A);
void history_svd_active_projection_out(
    at::Tensor B, at::Tensor mean, at::Tensor A, at::Tensor n_A,
    at::Tensor g_A, at::Tensor active_factor, at::Tensor active_residual);
void history_svd_conditional_variance_out(
    at::Tensor B, at::Tensor scaled_active_system_inverse, at::Tensor S,
    at::Tensor n_S, at::Tensor conditional_out);
void known_law_conditional_prepare_out(
    at::Tensor covariance, at::Tensor A, at::Tensor n_A, at::Tensor g_A,
    at::Tensor system_matrix, at::Tensor mean_rhs, at::Tensor covariance_rhs);
void known_law_conditional_finalize_out(
    at::Tensor covariance, at::Tensor A, at::Tensor n_A, at::Tensor S,
    at::Tensor n_S, at::Tensor mean_solution, at::Tensor covariance_solution,
    at::Tensor estimate_out, at::Tensor conditional_out, bool write_conditional);

}  // namespace cat::temporal

namespace cat::selection {
void vision_closure_membership_out(
    at::Tensor indices, at::Tensor count, at::Tensor owners, at::Tensor mask,
    at::Tensor channels, at::Tensor sizes, int64_t forced, at::Tensor result);
void publish_full_active_out(
    at::Tensor trainable, at::Tensor full_descriptors, at::Tensor runtime_status, at::Tensor estimator_status,
    at::Tensor active, at::Tensor active_count, at::Tensor dormant_count,
    at::Tensor active_parameter, at::Tensor dormant_parameter, at::Tensor active_owner, at::Tensor dormant_owner,
    at::Tensor active_gradient, at::Tensor dormant_gradient, at::Tensor active_pack, at::Tensor dormant_pack,
    c10::optional<at::Tensor> mask, c10::optional<at::Tensor> operation_counts,
    c10::optional<at::Tensor> requested_mass, c10::optional<at::Tensor> selected_mass,
    c10::optional<at::Tensor> overshoot, int64_t unit_count, int64_t candidate_count);
void active_set_digest_out(at::Tensor indices, at::Tensor count,
                           at::Tensor runtime_status, at::Tensor estimator_status,
                           at::Tensor digest);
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
    at::Tensor dormant_exact_pack_descriptors);
void publish_counted_partition_trusted_out(
    at::Tensor input_indices, at::Tensor input_count, at::Tensor trainable,
    at::Tensor forced, at::Tensor parameter_starts, at::Tensor parameter_stops,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor validation_scratch, at::Tensor active_out, at::Tensor dormant_out,
    at::Tensor active_count, at::Tensor dormant_count,
    at::Tensor active_parameter_descriptors, at::Tensor dormant_parameter_descriptors,
    at::Tensor active_owner_descriptors, at::Tensor dormant_owner_descriptors,
    at::Tensor active_forced_gradient_descriptors, at::Tensor dormant_forced_gradient_descriptors,
    at::Tensor active_exact_pack_descriptors, at::Tensor dormant_exact_pack_descriptors);

void probe_cuda(at::Tensor device_token);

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
    at::Tensor scan_block_offsets);

void selected_mean_energy_fraction_out(
    at::Tensor active_indices, at::Tensor active_count, at::Tensor exact_values,
    at::Tensor candidate_indices,
    at::Tensor dormant_means, at::Tensor dormant_count,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor fraction_out, at::Tensor applicable_out);

}  // namespace cat::selection

namespace cat::optimiser {
void commit_cat_step_out(at::Tensor runtime_status, at::Tensor estimator_status,
                        at::Tensor completed, at::Tensor first_failed, int64_t step);

void adam_prepare_step_(
    at::Tensor step, at::Tensor group_membership, int64_t group_count, double beta1, double beta2,
    at::Tensor denominators, int64_t expected_step, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status);

void sparse_segment_descriptor_out(
    at::Tensor indices, at::Tensor count, at::Tensor parameter_starts,
    at::Tensor parameter_stops, at::Tensor fatal_selector_status,
    at::Tensor segment_descriptor);

at::Tensor compact_indexed_sgd_update_trusted_(
    at::Tensor param, at::Tensor global_indices, at::Tensor update,
    int64_t param_start, int64_t param_end, double lr, double weight_decay,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero);

at::Tensor compact_indexed_momentum_update_trusted_(
    at::Tensor param, at::Tensor momentum_buf, at::Tensor global_indices,
    at::Tensor update, int64_t param_start, int64_t param_end, double lr,
    double momentum, double weight_decay, at::Tensor clip_scale,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor segment_descriptor, int64_t segment_id, bool logical_zero);

at::Tensor compact_indexed_adamw_update_trusted_(
    at::Tensor param, at::Tensor exp_avg, at::Tensor exp_avg_sq,
    at::Tensor step, at::Tensor denominators, at::Tensor global_indices, at::Tensor update,
    int64_t param_start, int64_t param_end, double lr, double weight_decay,
    double beta1, double beta2, double eps,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero);

at::Tensor compact_indexed_adamw_update_with_second_moment_trusted_(
    at::Tensor param, at::Tensor exp_avg, at::Tensor exp_avg_sq,
    at::Tensor step, at::Tensor denominators, at::Tensor global_indices, at::Tensor update,
    at::Tensor conditional_variance, int64_t param_start, int64_t param_end,
    double lr, double weight_decay, double beta1, double beta2, double eps,
    at::Tensor clip_scale, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor segment_descriptor,
    int64_t segment_id, bool logical_zero);

void logical_stream_clip_begin_out(
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor clip_partial_sums, at::Tensor clip_scale_active,
    at::Tensor clip_scale_dormant, at::Tensor physical_norm_flops);

void logical_segment_clip_sumsq_out(
    at::Tensor parameter, at::Tensor global_indices, at::Tensor values,
    int64_t param_start, int64_t param_end, double coupled_weight_decay,
    bool logical_zero, at::Tensor segment_descriptor, int64_t segment_id,
    int64_t partial_slot, at::Tensor fatal_selector_status,
    at::Tensor fatal_estimator_status, at::Tensor clip_partial_sums,
    at::Tensor workspace, at::Tensor physical_norm_flops);

void logical_stream_clip_finalize_out(
    double grad_clip_norm, int64_t grad_clip_scope,
    at::Tensor fatal_selector_status, at::Tensor fatal_estimator_status,
    at::Tensor clip_partial_sums, at::Tensor clip_scale_active,
    at::Tensor clip_scale_dormant, at::Tensor workspace, at::Tensor physical_norm_flops);

}  // namespace cat::optimiser

#ifdef CAT_VERIFY_CUDA_API
namespace cat::verification {

void start(int64_t capacity);
void stop();
void set_section(int64_t step, const std::string& section);
void clear_section();
std::vector<std::string> records();
bool had_overflow();
int64_t record_count();

}  // namespace cat::verification
#endif

TORCH_LIBRARY(CAT, module) {
  module.def("vision_closure_membership_out(Tensor indices, Tensor count, Tensor owners, Tensor mask, "
             "Tensor channels, Tensor sizes, int forced, Tensor(a!) result) -> ()");
  module.def("lowrank_observe_workspace_sizes(int d, int r_max, int device_index) -> int[]",
             &cat::lowrank::lowrank_observe_workspace_sizes);
module.def(
      "probe_cuda(Tensor(a!) device_token) -> ()");
module.def(
      "compact_indexed_values_copy_out(Tensor source, Tensor indices, Tensor count, Tensor domain_size, "
      "Tensor(a!) values_out, Tensor(b!) device_status, Tensor(c!) first_failed_step, int global_step) -> "
      "()");
  module.def("last_exact_query_compact_out(Tensor values, Tensor observed, Tensor active_count, Tensor indices, Tensor dormant_count, Tensor(a!) values_out, Tensor fatal_selector_status, Tensor(b!) fatal_estimator_status, Tensor(c!) first_failed_step, int global_step) -> ()");
  module.def("cumulative_mean_query_compact_out(Tensor values, Tensor active_count, Tensor indices, Tensor dormant_count, Tensor(a!) values_out, Tensor fatal_selector_status, Tensor(b!) fatal_estimator_status, Tensor(c!) first_failed_step, int global_step) -> ()");
  module.def("ema_query_compact_out(Tensor values, Tensor observed, Tensor active_count, Tensor indices, Tensor dormant_count, Tensor(a!) values_out, Tensor fatal_selector_status, Tensor(b!) fatal_estimator_status, Tensor(c!) first_failed_step, int global_step) -> ()");
  module.def("max_lookback_mean_query_compact_out(Tensor values, Tensor valid_count, Tensor active_count, Tensor indices, Tensor dormant_count, Tensor(a!) values_out, Tensor fatal_selector_status, Tensor(b!) fatal_estimator_status, Tensor(c!) first_failed_step, int global_step) -> ()");
  module.def(
      "last_exact_observe_compact_out(Tensor(a!) last_value, Tensor(b!) observed, "
      "Tensor A, Tensor active_count, Tensor g_A, Tensor fatal_selector_status, Tensor(c!) fatal_estimator_status, Tensor(d!) first_failed_step, int global_step) -> ()");
  module.def(
      "cumulative_mean_observe_compact_out(Tensor(a!) mean, Tensor(b!) count, "
      "Tensor A, Tensor active_count, Tensor g_A, Tensor fatal_selector_status, Tensor(c!) fatal_estimator_status, Tensor(d!) first_failed_step, int global_step) -> ()");
  module.def(
      "ema_observe_compact_out(Tensor(a!) ema, Tensor(b!) observed, Tensor A, "
      "Tensor active_count, Tensor g_A, float decay, Tensor fatal_selector_status, Tensor(c!) fatal_estimator_status, Tensor(d!) first_failed_step, int global_step) -> ()");
  module.def(
      "loss_sampler_sequential_ema_update_out(Tensor(a!) ema, Tensor sorted_ids, "
      "Tensor sorted_values, Tensor update_count, float decay) -> ()");
  module.def(
      "cifar_augmentation_plan_out(Tensor source_ids, int root_low, int root_high, "
      "int epoch_low, int epoch_high, Tensor(a!) top, Tensor(b!) left, Tensor(c!) flip) -> ()");
  module.def(
      "max_lookback_mean_observe_compact_out(Tensor(a!) history, Tensor(b!) running_sum, "
      "Tensor(c!) write_position, Tensor(d!) valid_count, Tensor A, Tensor active_count, "
      "Tensor g_A, int lookback, Tensor fatal_selector_status, Tensor(e!) fatal_estimator_status, Tensor(f!) first_failed_step, int global_step) -> ()");
  module.def(
      "warmup_mean_observe_compact_out(Tensor(a!) mean, Tensor A, Tensor active_count, "
      "Tensor g_A, int next_count) -> ()");
  module.def(
      "history_svd_observe_compact_out(Tensor(a!) row, Tensor(b!) mask, "
      "Tensor A, Tensor active_count, Tensor g_A) -> ()");
  module.def(
      "history_svd_active_projection_out(Tensor B, Tensor mean, Tensor A, "
      "Tensor active_count, Tensor g_A, Tensor(a!) active_factor, "
      "Tensor(b!) active_residual) -> ()");
  module.def(
      "history_svd_conditional_variance_out(Tensor B, Tensor scaled_active_system_inverse, "
      "Tensor S, Tensor dormant_count, Tensor(a!) conditional_out) -> ()");
  module.def(
      "known_law_conditional_prepare_out(Tensor covariance, Tensor A, "
      "Tensor active_count, Tensor g_A, Tensor(a!) system_matrix, "
      "Tensor(b!) mean_rhs, Tensor(c!) covariance_rhs) -> ()");
  module.def(
      "known_law_conditional_finalize_out(Tensor covariance, Tensor A, "
      "Tensor active_count, Tensor S, Tensor dormant_count, Tensor mean_solution, "
      "Tensor covariance_solution, Tensor(a!) estimate_out, "
      "Tensor(b!) conditional_out, bool write_conditional) -> ()");
  module.def(
      "lowrank_query_checked_add_probe(Tensor(a!) flops_out, Tensor(b!) measurement_error, "
      "int field, int remaining, int addend) -> ()");
  module.def(
      "lowrank_state_token_out(Tensor(a!) state_token, Tensor(b!) previous_token, "
      "Tensor mu, Tensor D, Tensor U_storage, Tensor token_partials, Tensor observation_count, Tensor factor_width, "
      "Tensor observe_i64, Tensor observe_f64, "
      "Tensor active_count, Tensor fatal_selector_status, Tensor fatal_estimator_status, "
      "int global_step, bool commit) -> ()");
module.def(
      "lowrank_observe_active_compact_out(Tensor(a!) mu, Tensor(b!) D, Tensor(c!) U_storage, Tensor(d!) "
      "factor_width, Tensor(e!) observation_count, Tensor(f!) observe_i64, Tensor(g!) observe_f64, "
      "Tensor(h!) history_count, Tensor(i!) history_pending_index, Tensor history_epoch, Tensor(k!) "
      "history_sequence_base, Tensor(l!) history_sequence, Tensor(m!) history_negative_rows, Tensor(n!) "
      "rank_projection_block_fidelity, Tensor fatal_selector_status, Tensor(o!) fatal_estimator_status, "
      "Tensor A, Tensor active_count, Tensor g_A, Tensor expected_warmup_observations, int r_max, float "
      "d_max, float eig_tol, float eig_abs_tol, float residual_abs_tol, float residual_rel_tol, Tensor(p!) "
      "operation_facts, Tensor(q!) flops_out, Tensor(r!) measurement_error, Tensor(s!) first_failed_step, "
      "int global_step, Tensor(t!) algorithm_workspace, Tensor(u!) solver_workspace) -> ()");
module.def(
      "lowrank_observation_history_reset(Tensor(a!) history_count, Tensor(b!) history_pending_index, "
      "Tensor(c!) history_epoch, Tensor(d!) history_sequence_base, Tensor history_sequence, Tensor "
      "history_negative_rows, Tensor fatal_selector_status, Tensor(g!) fatal_estimator_status) -> ()");
  module.def(
      "lowrank_posterior_compact_values_out(Tensor D, Tensor U_storage, Tensor mu, Tensor factor_width, "
      "Tensor A, Tensor active_count, Tensor S, Tensor dormant_count, Tensor g_A, "
      "float projection_ridge, float d_min, float d_max, float symmetry_atol, "
      "float reference_rtol, int solve_failure_policy, float jitter_initial, "
      "float jitter_multiplier, float jitter_max, float condition_warn, float condition_fail, "
      "float solve_clamp_fraction_warn, float solve_clamp_fraction_fail, "
      "float cond_var_abs_tol, float cond_var_rel_tol, bool project_small_matrices, "
      "bool write_mean, bool write_conditional_variance, bool write_unconditional_variance, "
      "bool write_conditional_trace, bool write_unconditional_trace, bool write_rb_gain, "
      "Tensor(a!) mean_out, Tensor(b!) conditional_out, Tensor(c!) unconditional_out, "
      "Tensor(d!) query_i64, Tensor(e!) query_f64, Tensor fatal_selector_status, "
      "Tensor(f!) fatal_estimator_status, Tensor(g!) operation_facts, Tensor(h!) flops_out, "
      "Tensor(i!) measurement_error, Tensor(j!) first_failed_step, int global_step, "
      "Tensor(k!) algorithm_workspace, Tensor(l!) solver_workspace) -> ()");
module.def(
      "lowrank_variance_out(Tensor diagonal, Tensor factor, Tensor factor_width, Tensor(b!) "
      "fatal_estimator_status, Tensor fatal_selector_status, Tensor(a!) variance_out) -> ()");
  module.def(
      "linear_all_active_backward_values(Tensor input, Tensor grad_output, int coordinate_count, "
      "int weight_start, int bias_start, bool has_bias, Tensor(b!) fatal_selector_status, "
      "Tensor fatal_estimator_status, Tensor(a!) values_out) "
      "-> ()");
  module.def(
      "linear_selected_row_backward_values(Tensor input_flat, Tensor logits, Tensor target, Tensor(a!) "
      "residual_workspace, Tensor active_indices, Tensor active_count, Tensor(c!) fatal_selector_status, "
      "Tensor fatal_estimator_status, Tensor(b!) values_out) -> ()");
module.def(
      "linear_full_row_backward_values(Tensor input_flat, Tensor logits, Tensor target, Tensor(a!) "
      "residual_workspace, Tensor(c!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(b!) values_out) -> ()");
module.def(
      "linear_selected_backward_values(Tensor input, Tensor grad_output, Tensor active_indices, Tensor "
      "active_count, int coordinate_count, int weight_start, int bias_start, int out_features, int in_features, bool has_bias, "
      "Tensor(b!) fatal_selector_status, Tensor(c!) fatal_estimator_status, Tensor(a!) values_out) -> ()");
module.def(
      "linear_selected_input_adjoint_out(Tensor grad_output, Tensor weight_full, Tensor "
      "selected_channel_ordinals, Tensor selected_channel_count, int input_features, int output_features, "
      "Tensor(b!) fatal_selector_status, Tensor(a!) output_compact) -> ()");
module.def(
      "conv2d_all_active_selected_backward_values(Tensor input, Tensor grad_output, Tensor weight, "
      "int coordinate_count, int weight_start, int bias_start, int stride_h, int stride_w, "
      "int padding_h, int padding_w, int dilation_h, int dilation_w, int groups, bool has_bias, "
      "Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()");
  module.def(
      "conv2d_all_active_cudnn_filter_gradient_values(Tensor input, Tensor grad_output, Tensor weight, "
      "int coordinate_count, int weight_start, int bias_start, int stride_h, int stride_w, "
      "int padding_h, int padding_w, int dilation_h, int dilation_w, int groups, bool has_bias, "
      "int algorithm, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, "
      "Tensor(a!) values_out, Tensor workspace) -> ()");
  module.def(
      "conv2d_selected_cudnn_filter_gradient_values(Tensor input, Tensor grad_output, Tensor weight, "
      "Tensor active_indices, Tensor active_count, int coordinate_count, int weight_start, int bias_start, "
      "int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int groups, "
      "bool has_bias, int algorithm, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, "
      "Tensor(a!) values_out, Tensor workspace) -> ()",
      &cat::convolution::conv2d_selected_cudnn_filter_gradient_values);
  module.def(
      "conv2d_all_active_cudnn_filter_workspace_bytes(int batch, int input_channels, int input_h, int input_w, "
      "int output_channels, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, "
      "int dilation_h, int dilation_w, int groups, int device_index) -> int",
      &cat::convolution::conv2d_all_active_cudnn_filter_workspace_bytes);
  module.def(
      "conv2d_all_active_cudnn_filter_algorithm(int batch, int input_channels, int input_h, int input_w, "
      "int output_channels, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, "
      "int dilation_h, int dilation_w, int groups, int device_index) -> int",
      &cat::convolution::conv2d_all_active_cudnn_filter_algorithm);
module.def(
      "conv2d_selected_output_channel_backward_values(Tensor input, Tensor grad_output, Tensor "
      "active_indices, Tensor active_count, int coordinate_count, int weight_start, int bias_start, int out_channels, int "
      "kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, "
      "int dilation_w, int groups, bool has_bias, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) "
      "-> ()");
module.def(
      "conv2d_input_adjoint_out(Tensor grad_output, Tensor weight, int output_n, int output_c, int "
      "output_h, int output_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, "
      "int dilation_w, int groups, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) output) -> ()");
module.def(
      "conv2d_selected_input_adjoint_out(Tensor grad_output_selected, Tensor weight_selected, Tensor "
      "selected_channels, int input_n, int input_c, int input_h, int input_w, int stride_h, int stride_w, "
      "int padding_h, int padding_w, int dilation_h, int dilation_w, int groups, int out_channels, "
      "Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) output) -> ()");
  module.def(
      "conv_out_channel_ordinals_from_parameter_map_out(Tensor active_indices, Tensor active_count, "
      "Tensor conv2_weight_starts, Tensor conv2_weight_stops, Tensor conv2_bias_starts, "
      "Tensor conv2_bias_stops, Tensor classifier_segment_starts, Tensor classifier_segment_stops, "
      "Tensor forced_span_starts, Tensor forced_span_stops, Tensor total_coordinate_bound, "
      "Tensor(a!) selected_channel_ordinals, Tensor(b!) selected_channel_count, "
      "Tensor(c!) fatal_selector_status) -> ()");
module.def(
      "maxpool2d_adjoint_out(Tensor grad_output, Tensor indices, int output_n, int output_c, int output_h, "
      "int output_w, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, "
      "Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) output) -> ()");
module.def(
      "maxpool2d_selected_adjoint_out(Tensor grad_output_selected, Tensor indices_selected, Tensor "
      "selected_channels, int input_n, int input_c, int input_h, int input_w, int kernel_h, int kernel_w, "
      "int stride_h, int stride_w, int padding_h, int padding_w, Tensor(b!) fatal_selector_status, "
      "Tensor fatal_estimator_status, Tensor(a!) output) -> ()");
  module.def(
      "batchnorm2d_all_active_backward_values(Tensor input, Tensor grad_output, Tensor weight, "
      "Tensor save_mean, Tensor save_invstd, Tensor reserve, int coordinate_count, int weight_start, "
      "int bias_start, int channels, float epsilon, Tensor(b!) fatal_selector_status, "
      "Tensor fatal_estimator_status, "
      "Tensor(a!) values_out) "
      "-> Tensor");
  module.def(
      "batchnorm2d_input_adjoint_out(Tensor input, Tensor grad_output, Tensor weight, Tensor mean, Tensor invstd, "
      "Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) output) -> ()");
  module.def(
      "batchnorm2d_selected_affine_backward_values(Tensor input, Tensor grad_output, Tensor mean, Tensor invstd, Tensor "
      "active_indices, Tensor active_count, int coordinate_count, int weight_start, int bias_start, int channels, Tensor(b!) "
      "fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()");
  module.def(
      "residual_block_forward_out(Tensor input, Tensor active_mask, int site_ordinal, "
      "Tensor element_count, Tensor conv1_weight, Tensor bn1_weight, Tensor bn1_bias, "
      "Tensor(a!) bn1_running_mean, Tensor(b!) bn1_running_var, Tensor conv2_weight, "
      "Tensor bn2_weight, Tensor bn2_bias, Tensor(c!) bn2_running_mean, "
      "Tensor(d!) bn2_running_var, float bn_eps, float bn_momentum, Tensor(e!) output, "
      "Tensor(f!) conv1_state, Tensor(g!) bn1_state, Tensor(h!) relu1_state, "
      "Tensor(i!) conv2_state, Tensor(j!) bn2_state, Tensor(k!) add_state, "
      "Tensor(l!) bn1_batch_stats, Tensor(m!) bn2_batch_stats, Tensor(n!) fatal_status) -> ()");
  module.def(
      "residual_block_forward_active_out(Tensor input, Tensor active_mask, int site_ordinal, "
      "Tensor element_count, Tensor conv1_weight, Tensor bn1_weight, Tensor bn1_bias, "
      "Tensor(a!) bn1_running_mean, Tensor(b!) bn1_running_var, Tensor conv2_weight, "
      "Tensor bn2_weight, Tensor bn2_bias, Tensor(c!) bn2_running_mean, "
      "Tensor(d!) bn2_running_var, float bn_eps, float bn_momentum, Tensor(e!) output, "
      "Tensor(f!) conv1_state, Tensor(g!) bn1_state, Tensor(h!) relu1_state, "
      "Tensor(i!) conv2_state, Tensor(j!) bn2_state, Tensor(k!) add_state, "
      "Tensor(l!) bn1_batch_stats, Tensor(m!) bn2_batch_stats, Tensor(n!) fatal_status) -> ()");
  module.def(
      "residual_block_backward_values_out(Tensor grad_output, Tensor input, "
      "Tensor active_mask, int site_ordinal, Tensor element_count, Tensor conv1_weight, "
      "Tensor conv2_weight, Tensor bn1_weight, Tensor bn2_weight, Tensor conv1_state, "
      "Tensor bn1_state, Tensor relu1_state, Tensor conv2_state, Tensor bn2_state, "
      "Tensor add_state, Tensor bn1_batch_stats, Tensor bn2_batch_stats, "
      "Tensor active_indices, Tensor active_count, int coordinate_count, int conv1_weight_start, "
      "int conv2_weight_start, int bn1_weight_start, int bn1_bias_start, "
      "int bn2_weight_start, int bn2_bias_start, Tensor(d!) backward_workspace, "
      "Tensor(e!) reduction_workspace, Tensor(a!) input_grad, "
      "Tensor(b!) values_out, Tensor(c!) fatal_selector_status, Tensor fatal_estimator_status) -> ()");
module.def(
      "attention_head_backward_values_out(Tensor input, Tensor grad_output, Tensor active_indices, Tensor "
      "active_count, int coordinate_count, int weight_start, int bias_start, int out_features, int in_features, bool has_bias, "
      "Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()");
module.def(
      "ffn_block_backward_values_out(Tensor input, Tensor grad_output, Tensor active_indices, Tensor "
      "active_count, int coordinate_count, int weight_start, int bias_start, int out_features, int in_features, bool has_bias, "
      "Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()");
  module.def(
      "moe_guarded_scratch_zero_out(Tensor(a!) source, Tensor(b!) weights, Tensor(c!) router, "
      "Tensor fatal_selector_status, Tensor fatal_estimator_status) -> ()");
  module.def(
      "moe_merge_route_status_out(Tensor route_status, Tensor(a!) update_guard) -> ()");
  module.def(
      "moe_route_activity_out(Tensor pre_indices, Tensor post_indices, "
      "Tensor(a!) activity_out, Tensor(b!) fatal_selector_status) -> ()");
  module.def(
      "moe_route_pack_out(Tensor top_indices, Tensor(a!) positions_out, Tensor(b!) ranks_out, "
      "Tensor(c!) counts_out, Tensor(d!) fatal_selector_status) -> ()");
  module.def(
      "moe_expert_dispatch_out(Tensor input, Tensor positions, Tensor ranks, Tensor route_count, "
      "Tensor route_weights, Tensor linear1_weight, Tensor linear1_bias, Tensor linear2_weight, "
      "Tensor linear2_bias, float dropout_probability, int seed, Tensor fatal_status, "
      "Tensor(a!) input_out, Tensor(b!) pre_gelu_out, Tensor(c!) mask_out, "
      "Tensor(d!) dropped_out, Tensor(e!) values_out, Tensor(f!) mixed_out) -> ()");
  module.def(
      "moe_expert_backward_out(Tensor input, Tensor pre_gelu, Tensor mask, Tensor dropped, "
      "Tensor values, Tensor residual_adjoint, Tensor positions, Tensor ranks, Tensor route_count, "
      "Tensor route_weights, Tensor linear1_weight, Tensor linear2_weight, float dropout_probability, "
      "Tensor(c!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) source_adjoint_out, "
      "Tensor(b!) route_weight_adjoint_out, Tensor(d!) pre_adjoint_out, "
      "Tensor(e!) output_adjoint_out) -> ()");
  module.def(
      "moe_active_expert_backward_values_from_state_out(Tensor input, Tensor grad_output, Tensor "
      "active_indices, Tensor active_count, Tensor route_count, int coordinate_count, int weight_start, int bias_start, int out_features, int "
      "in_features, bool has_bias, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(a!) values_out) -> ()");
  module.def(
      "moe_all_active_expert_backward_values_from_state_out(Tensor input, Tensor grad_output, "
      "Tensor route_count, int coordinate_count, int weight_start, int bias_start, int out_features, "
      "int in_features, bool has_bias, Tensor(b!) fatal_selector_status, Tensor fatal_estimator_status, "
      "Tensor(a!) values_out) -> ()");
  module.def(
      "embedding_selected_backward_values_out(Tensor row_ids, Tensor selected_grad_output, "
      "Tensor selected_tiles, Tensor active_indices, Tensor active_count, int weight_start, int row_count, "
      "int embedding_dim, Tensor(a!) fatal_status, Tensor(b!) values_out) -> ()");
  module.def(
      "tied_embedding_backward_values_out(Tensor logits_adjoint, Tensor final_norm, "
      "Tensor hidden_adjoint, Tensor token_ids, Tensor active_indices, Tensor active_count, "
      "int coordinate_count, int weight_start, int row_count, int embedding_dim, "
      "Tensor(a!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(b!) values_out) -> ()");
  module.def(
      "seeded_dropout_out(Tensor input, float probability, int seed, "
      "Tensor element_count, Tensor(a!) fatal_status, Tensor(b!) mask_out, "
      "Tensor(c!) output_out) -> ()");
  module.def(
      "step_seeded_dropout_out(Tensor input, float probability, int seed, "
      "Tensor element_count, Tensor(a!) fatal_status, Tensor(b!) mask_out, "
      "Tensor(c!) output_out) -> ()");
  module.def(
      "seeded_dropout_backward_out(Tensor grad_output, Tensor mask, float probability, "
      "Tensor element_count, Tensor(a!) fatal_status, Tensor(b!) grad_input_out) -> ()");
  module.def(
      "step_seeded_dropout_backward_out(Tensor grad_output, Tensor mask, float probability, "
      "Tensor element_count, Tensor(a!) fatal_status, Tensor(b!) grad_input_out) -> ()");
  module.def(
      "selector_select_out(Tensor trainable, Tensor forced, Tensor candidates, "
      "Tensor candidate_unit_ids, Tensor unit_offsets, Tensor unit_indices, "
      "Tensor unit_costs, Tensor unit_strata, Tensor parameter_starts, "
      "Tensor parameter_stops, Tensor variance, int selector_mode, int stratum_count, "
      "int minimum_per_stratum, int candidate_budget, int selector_seed, "
      "int cyclic_step, "
      "Tensor(a!) fatal_status, Tensor fatal_estimator_status, Tensor(b!) active_out, Tensor(c!) dormant_out, "
      "Tensor(d!) active_count, Tensor(e!) dormant_count, Tensor(f!) unit_scores, "
      "Tensor(g!) unit_keys, Tensor(h!) unit_order, Tensor(i!) selected_unit_mask, "
      "Tensor(j!) operation_counts, Tensor(k!) requested_variance_mass, "
      "Tensor(l!) selected_variance_mass, Tensor(m!) whole_unit_overshoot, "
      "Tensor(n!) active_parameter_descriptors, "
      "Tensor(o!) dormant_parameter_descriptors, Tensor(p!) active_owner_descriptors, "
      "Tensor(q!) dormant_owner_descriptors, "
      "Tensor(r!) active_forced_gradient_descriptors, "
      "Tensor(s!) dormant_forced_gradient_descriptors, "
      "Tensor(t!) active_exact_pack_descriptors, "
      "Tensor(u!) dormant_exact_pack_descriptors, "
      "Tensor(v!) active_schedule_digest_state, Tensor(w!) scan_block_sums, "
      "Tensor(x!) scan_block_offsets) -> ()");
module.def(
      "selected_mean_energy_fraction_out(Tensor active_indices, Tensor active_count, Tensor exact_values, Tensor candidate_indices, "
      "Tensor dormant_means, Tensor dormant_count, Tensor(e!) fatal_selector_status, Tensor(f!) "
      "fatal_estimator_status, Tensor(a!) fraction_out, Tensor(b!) applicable_out) -> ()");
  module.def(
      "logical_stream_clip_begin_out(Tensor fatal_selector_status, "
      "Tensor fatal_estimator_status, Tensor(a!) clip_partial_sums, "
      "Tensor(b!) clip_scale_active, Tensor(c!) clip_scale_dormant, Tensor(d!) physical_norm_flops) -> ()");
module.def(
      "logical_segment_clip_sumsq_out(Tensor parameter, Tensor global_indices, Tensor values, int "
      "param_start, int param_end, float coupled_weight_decay, bool logical_zero, Tensor "
      "segment_descriptor, int segment_id, int partial_slot, Tensor fatal_selector_status, Tensor(d!) "
      "fatal_estimator_status, Tensor(a!) clip_partial_sums, Tensor(b!) workspace, Tensor(c!) "
      "physical_norm_flops) -> ()");
module.def(
      "logical_stream_clip_finalize_out(float grad_clip_norm, int grad_clip_scope, Tensor "
      "fatal_selector_status, Tensor(e!) fatal_estimator_status, Tensor clip_partial_sums, Tensor(a!) "
      "clip_scale_active, Tensor(b!) clip_scale_dormant, Tensor(c!) workspace, Tensor(d!) "
      "physical_norm_flops) -> ()");
module.def("warmup_range_update_out(Tensor values, Tensor(a!) minimum, Tensor(b!) maximum, Tensor selector_status, Tensor estimator_status) -> ()");
module.def("warmup_range_check_out(Tensor minimum, Tensor maximum, Tensor(a!) selector_status, Tensor estimator_status) -> ()");
module.def("host_estimator_count_gate_out(Tensor active, Tensor dormant, int dimension, Tensor(a!) selector_status, Tensor estimator_status, Tensor(b!) gated_active, Tensor(c!) gated_dormant) -> ()");
module.def(
      "validate_exact_values_out(Tensor exact_values, Tensor active_count, Tensor(a!) fatal_selector_status, Tensor fatal_estimator_status) -> ()");
module.def(
      "prepare_exact_output_out(Tensor(a!) exact_values, Tensor fatal_selector_status, Tensor fatal_estimator_status) -> ()");
  module.def("active_set_digest_out(Tensor indices, Tensor count, Tensor(a!) runtime_status, Tensor estimator_status, Tensor(b!) digest) -> ()");
  module.def("publish_full_active_out(Tensor trainable, Tensor full_descriptors, Tensor runtime_status, Tensor estimator_status, Tensor(a!) active, Tensor(b!) active_count, Tensor(c!) dormant_count, Tensor(d!) active_parameter, Tensor(e!) dormant_parameter, Tensor(f!) active_owner, Tensor(g!) dormant_owner, Tensor(h!) active_gradient, Tensor(i!) dormant_gradient, Tensor(j!) active_pack, Tensor(k!) dormant_pack, Tensor(l!)? mask, Tensor(m!)? operation_counts, Tensor(n!)? requested_mass, Tensor(o!)? selected_mass, Tensor(p!)? overshoot, int unit_count, int candidate_count) -> ()");
  module.def("publish_counted_partition_out(Tensor input_indices, Tensor input_count, Tensor trainable, Tensor forced, Tensor parameter_starts, Tensor parameter_stops, Tensor(a!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(n!) validation_scratch, Tensor(b!) active_out, Tensor(c!) dormant_out, Tensor(d!) active_count, Tensor(e!) dormant_count, Tensor(f!) active_parameter_descriptors, Tensor(g!) dormant_parameter_descriptors, Tensor(h!) active_owner_descriptors, Tensor(i!) dormant_owner_descriptors, Tensor(j!) active_forced_gradient_descriptors, Tensor(k!) dormant_forced_gradient_descriptors, Tensor(l!) active_exact_pack_descriptors, Tensor(m!) dormant_exact_pack_descriptors) -> ()");
  module.def("publish_counted_partition_trusted_out(Tensor input_indices, Tensor input_count, Tensor trainable, Tensor forced, Tensor parameter_starts, Tensor parameter_stops, Tensor(a!) fatal_selector_status, Tensor fatal_estimator_status, Tensor(n!) validation_scratch, Tensor(b!) active_out, Tensor(c!) dormant_out, Tensor(d!) active_count, Tensor(e!) dormant_count, Tensor(f!) active_parameter_descriptors, Tensor(g!) dormant_parameter_descriptors, Tensor(h!) active_owner_descriptors, Tensor(i!) dormant_owner_descriptors, Tensor(j!) active_forced_gradient_descriptors, Tensor(k!) dormant_forced_gradient_descriptors, Tensor(l!) active_exact_pack_descriptors, Tensor(m!) dormant_exact_pack_descriptors) -> ()");
  module.def("commit_cat_step_out(Tensor runtime_status, Tensor estimator_status, Tensor(a!) completed, Tensor(b!) first_failed, int step) -> ()");
module.def(
      "sparse_segment_descriptor_out(Tensor indices, Tensor count, Tensor parameter_starts, Tensor "
      "parameter_stops, Tensor(b!) fatal_selector_status, Tensor(a!) segment_descriptor) -> ()");
module.def(
      "compact_indexed_sgd_update_trusted_(Tensor(a!) param, Tensor global_indices, Tensor update, int "
      "param_start, int param_end, float lr, float weight_decay, Tensor clip_scale, Tensor "
      "fatal_selector_status, Tensor(b!) fatal_estimator_status, Tensor segment_descriptor, int segment_id, "
      "bool logical_zero) -> Tensor(a!)");
module.def(
      "compact_indexed_momentum_update_trusted_(Tensor(a!) param, Tensor(b!) momentum_buf, Tensor "
      "global_indices, Tensor update, int param_start, int param_end, float lr, float momentum, float "
      "weight_decay, Tensor clip_scale, Tensor fatal_selector_status, Tensor(c!) fatal_estimator_status, "
      "Tensor segment_descriptor, int segment_id, bool logical_zero) -> Tensor(a!)");
module.def(
      "adam_prepare_step_(Tensor(a!) step, Tensor group_membership, int group_count, float beta1, float beta2, Tensor(b!) "
      "denominators, int expected_step, Tensor fatal_selector_status, Tensor(c!) fatal_estimator_status) -> "
      "()");
module.def(
      "compact_indexed_adamw_update_trusted_(Tensor(a!) param, Tensor(b!) exp_avg, Tensor(c!) exp_avg_sq, "
      "Tensor step, Tensor denominators, Tensor global_indices, Tensor update, int param_start, int "
      "param_end, float lr, float weight_decay, float beta1, float beta2, float eps, Tensor clip_scale, "
      "Tensor fatal_selector_status, Tensor(e!) fatal_estimator_status, Tensor segment_descriptor, int "
      "segment_id, bool logical_zero) -> Tensor(a!)");
module.def(
      "compact_indexed_adamw_update_with_second_moment_trusted_(Tensor(a!) param, Tensor(b!) exp_avg, "
      "Tensor(c!) exp_avg_sq, Tensor step, Tensor denominators, Tensor global_indices, Tensor update, "
      "Tensor conditional_variance, int param_start, int param_end, float lr, float weight_decay, float "
      "beta1, float beta2, float eps, Tensor clip_scale, Tensor fatal_selector_status, Tensor(e!) "
      "fatal_estimator_status, Tensor segment_descriptor, int segment_id, bool logical_zero) -> Tensor(a!)");
#ifdef CAT_VERIFY_CUDA_API
  module.def("verification_start(int capacity) -> ()");
  module.def("verification_stop() -> ()");
  module.def("verification_set_section(int step, str section) -> ()");
  module.def("verification_clear_section() -> ()");
  module.def("verification_records() -> str[]");
  module.def("verification_had_overflow() -> bool");
  module.def("verification_record_count() -> int");
#endif
}

TORCH_LIBRARY_IMPL(CAT, CUDA, module) {
  module.impl("vision_closure_membership_out", &cat::selection::vision_closure_membership_out);
  module.impl("probe_cuda", &cat::selection::probe_cuda);
  module.impl("last_exact_query_compact_out", &cat::temporal::last_exact_query_compact_out);
  module.impl("cumulative_mean_query_compact_out", &cat::temporal::cumulative_mean_query_compact_out);
  module.impl("ema_query_compact_out", &cat::temporal::ema_query_compact_out);
  module.impl("max_lookback_mean_query_compact_out", &cat::temporal::max_lookback_mean_query_compact_out);
  module.impl(
      "compact_indexed_values_copy_out", &cat::lowrank::compact_indexed_values_copy_out);
  module.impl(
      "last_exact_observe_compact_out", &cat::temporal::last_exact_observe_compact_out);
  module.impl(
      "cumulative_mean_observe_compact_out", &cat::temporal::cumulative_mean_observe_compact_out);
  module.impl("ema_observe_compact_out", &cat::temporal::ema_observe_compact_out);
  module.impl(
      "loss_sampler_sequential_ema_update_out",
      &cat::temporal::loss_sampler_sequential_ema_update_out);
  module.impl("cifar_augmentation_plan_out", &cat::temporal::cifar_augmentation_plan_out);
  module.impl(
      "max_lookback_mean_observe_compact_out",
      &cat::temporal::max_lookback_mean_observe_compact_out);
  module.impl(
      "warmup_mean_observe_compact_out", &cat::temporal::warmup_mean_observe_compact_out);
  module.impl(
      "history_svd_observe_compact_out", &cat::temporal::history_svd_observe_compact_out);
  module.impl(
      "history_svd_active_projection_out", &cat::temporal::history_svd_active_projection_out);
  module.impl(
      "history_svd_conditional_variance_out",
      &cat::temporal::history_svd_conditional_variance_out);
  module.impl(
      "known_law_conditional_prepare_out",
      &cat::temporal::known_law_conditional_prepare_out);
  module.impl(
      "known_law_conditional_finalize_out",
      &cat::temporal::known_law_conditional_finalize_out);
  module.impl("lowrank_observe_active_compact_out", &cat::lowrank::lowrank_observe_active_compact_out);
  module.impl("lowrank_query_checked_add_probe", &cat::lowrank::lowrank_query_checked_add_probe);
  module.impl("lowrank_state_token_out", &cat::lowrank::lowrank_state_token_out);
  module.impl("lowrank_observation_history_reset", &cat::lowrank::lowrank_observation_history_reset);
  module.impl("lowrank_posterior_compact_values_out", &cat::lowrank::lowrank_posterior_compact_values_out);
  module.impl("adam_prepare_step_", &cat::optimiser::adam_prepare_step_);
  module.impl("warmup_range_update_out", &cat::linear::warmup_range_update_out);
  module.impl("warmup_range_check_out", &cat::linear::warmup_range_check_out);
  module.impl("host_estimator_count_gate_out", &cat::linear::host_estimator_count_gate_out);
  module.impl("validate_exact_values_out", &cat::linear::validate_exact_values_out);
  module.impl("prepare_exact_output_out", &cat::linear::prepare_exact_output_out);
  module.impl("publish_counted_partition_out", &cat::selection::publish_counted_partition_out);
  module.impl("publish_counted_partition_trusted_out", &cat::selection::publish_counted_partition_trusted_out);
  module.impl("active_set_digest_out", &cat::selection::active_set_digest_out);
  module.impl("publish_full_active_out", &cat::selection::publish_full_active_out);
  module.impl("commit_cat_step_out", &cat::optimiser::commit_cat_step_out);
  module.impl("lowrank_variance_out", &cat::variance::lowrank_variance_out);
  module.impl(
      "linear_all_active_backward_values",
      &cat::linear::linear_all_active_backward_values);
  module.impl(
      "linear_selected_row_backward_values",
      &cat::linear::linear_selected_row_backward_values);
  module.impl(
      "linear_full_row_backward_values",
      &cat::linear::linear_full_row_backward_values);
  module.impl(
      "linear_selected_backward_values",
      &cat::linear::linear_selected_backward_values);
  module.impl(
      "linear_selected_input_adjoint_out",
      &cat::linear::linear_selected_input_adjoint_out);
  module.impl(
      "conv2d_all_active_selected_backward_values",
      &cat::convolution::conv2d_all_active_selected_backward_values);
  module.impl(
      "conv2d_all_active_cudnn_filter_gradient_values",
      &cat::convolution::conv2d_all_active_cudnn_filter_gradient_values);
  module.impl(
      "conv2d_selected_output_channel_backward_values",
      &cat::convolution::conv2d_selected_output_channel_backward_values);
  module.impl(
      "conv2d_input_adjoint_out",
      &cat::convolution::conv2d_input_adjoint_out);
  module.impl(
      "conv2d_selected_input_adjoint_out",
      &cat::convolution::conv2d_selected_input_adjoint_out);
  module.impl(
      "conv_out_channel_ordinals_from_parameter_map_out",
      &cat::convolution::conv_out_channel_ordinals_from_parameter_map_out);
  module.impl(
      "maxpool2d_adjoint_out",
      &cat::pooling::maxpool2d_adjoint_out);
  module.impl(
      "maxpool2d_selected_adjoint_out",
      &cat::pooling::maxpool2d_selected_adjoint_out);
  module.impl(
      "batchnorm2d_all_active_backward_values",
      &cat::batchnorm::batchnorm2d_all_active_backward_values);
  module.impl(
      "batchnorm2d_selected_affine_backward_values",
      &cat::batchnorm::batchnorm2d_selected_affine_backward_values);
  module.impl("batchnorm2d_input_adjoint_out", &cat::batchnorm::batchnorm2d_input_adjoint_out);
  module.impl("residual_block_forward_out", &cat::residual::residual_block_forward_out);
  module.impl("residual_block_forward_active_out", &cat::residual::residual_block_forward_active_out);
  module.impl("residual_block_backward_values_out", &cat::residual::residual_block_backward_values_out);
  module.impl(
      "attention_head_backward_values_out",
      &cat::attention::attention_head_backward_values_out);
  module.impl(
      "ffn_block_backward_values_out",
      &cat::attention::ffn_block_backward_values_out);
  module.impl(
      "moe_guarded_scratch_zero_out",
      &cat::moe::moe_guarded_scratch_zero_out);
  module.impl(
      "moe_merge_route_status_out",
      &cat::moe::moe_merge_route_status_out);
  module.impl(
      "moe_route_activity_out",
      &cat::moe::moe_route_activity_out);
  module.impl(
      "moe_route_pack_out",
      &cat::moe::moe_route_pack_out);
  module.impl(
      "moe_expert_dispatch_out",
      &cat::moe::moe_expert_dispatch_out);
  module.impl(
      "moe_expert_backward_out",
      &cat::moe::moe_expert_backward_out);
  module.impl(
      "moe_active_expert_backward_values_from_state_out",
      &cat::moe::moe_active_expert_backward_values_from_state_out);
  module.impl(
      "moe_all_active_expert_backward_values_from_state_out",
      &cat::moe::moe_all_active_expert_backward_values_from_state_out);
  module.impl(
      "embedding_selected_backward_values_out",
      &cat::embedding::embedding_selected_backward_values_out);
  module.impl(
      "tied_embedding_backward_values_out",
      &cat::embedding::tied_embedding_backward_values_out);
  module.impl(
      "seeded_dropout_out",
      &cat::dropout::seeded_dropout_out);
  module.impl(
      "step_seeded_dropout_out",
      &cat::dropout::seeded_dropout_out);
  module.impl(
      "seeded_dropout_backward_out",
      &cat::dropout::seeded_dropout_backward_out);
  module.impl(
      "step_seeded_dropout_backward_out",
      &cat::dropout::seeded_dropout_backward_out);
  module.impl(
      "selector_select_out",
      &cat::selection::selector_select_out);
  module.impl(
      "selected_mean_energy_fraction_out",
      &cat::selection::selected_mean_energy_fraction_out);
  module.impl(
      "logical_stream_clip_begin_out",
      &cat::optimiser::logical_stream_clip_begin_out);
  module.impl(
      "logical_segment_clip_sumsq_out",
      &cat::optimiser::logical_segment_clip_sumsq_out);
  module.impl(
      "logical_stream_clip_finalize_out",
      &cat::optimiser::logical_stream_clip_finalize_out);
  module.impl(
      "sparse_segment_descriptor_out",
      &cat::optimiser::sparse_segment_descriptor_out);
  module.impl(
      "compact_indexed_sgd_update_trusted_",
      &cat::optimiser::compact_indexed_sgd_update_trusted_);
  module.impl(
      "compact_indexed_momentum_update_trusted_",
      &cat::optimiser::compact_indexed_momentum_update_trusted_);
  module.impl(
      "compact_indexed_adamw_update_trusted_",
      &cat::optimiser::compact_indexed_adamw_update_trusted_);
  module.impl(
      "compact_indexed_adamw_update_with_second_moment_trusted_",
      &cat::optimiser::compact_indexed_adamw_update_with_second_moment_trusted_);
}

#ifdef CAT_VERIFY_CUDA_API
TORCH_LIBRARY_IMPL(CAT, CatchAll, module) {
  module.impl("verification_start", &cat::verification::start);
  module.impl("verification_stop", &cat::verification::stop);
  module.impl("verification_set_section", &cat::verification::set_section);
  module.impl("verification_clear_section", &cat::verification::clear_section);
  module.impl("verification_records", &cat::verification::records);
  module.impl("verification_had_overflow", &cat::verification::had_overflow);
  module.impl("verification_record_count", &cat::verification::record_count);
}
#endif

extern "C" PyObject* PyInit_cat_lowrank_native() {
  static PyModuleDef module = {
      PyModuleDef_HEAD_INIT,
      "cat_lowrank_native",
      nullptr,
      -1,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
      nullptr,
  };
  return PyModule_Create(&module);
}
