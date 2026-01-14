/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file dictionary_filter.cu
 * @brief Implementation of dictionary-optimized filter operations.
 */

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/filter.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_device_view.cuh>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

namespace cudf {
namespace dictionary {
namespace detail {

namespace {

/**
 * @brief Kernel to apply dictionary filter cache to indices.
 *
 * For each row, looks up the filter result from the cache using the
 * dictionary index as the cache key. This is O(1) per row.
 */
template <int block_size>
CUDF_KERNEL void apply_dict_filter_kernel(int32_t const* indices,
                                          bool const* key_mask,
                                          bool* output_mask,
                                          size_type num_rows)
{
  auto const tid    = blockIdx.x * blockDim.x + threadIdx.x;
  auto const stride = blockDim.x * gridDim.x;

  for (size_type row = tid; row < num_rows; row += stride) {
    // O(1) lookup: use index as key into the filter cache
    int32_t const dict_idx = indices[row];
    output_mask[row]       = key_mask[dict_idx];
  }
}

/**
 * @brief Kernel to apply dictionary filter with null handling.
 */
template <int block_size>
CUDF_KERNEL void apply_dict_filter_kernel_nullable(int32_t const* indices,
                                                   bitmask_type const* indices_null_mask,
                                                   bool const* key_mask,
                                                   bool* output_mask,
                                                   size_type num_rows)
{
  auto const tid    = blockIdx.x * blockDim.x + threadIdx.x;
  auto const stride = blockDim.x * gridDim.x;

  for (size_type row = tid; row < num_rows; row += stride) {
    // Check if row is null
    bool const is_null =
      indices_null_mask != nullptr && !bit_is_set(indices_null_mask, row);

    if (is_null) {
      output_mask[row] = false;  // Null values don't pass filter
    } else {
      int32_t const dict_idx = indices[row];
      output_mask[row]       = key_mask[dict_idx];
    }
  }
}

/**
 * @brief Functor to evaluate comparison filter on dictionary keys.
 */
template <typename T, ast::ast_operator Op>
struct comparison_evaluator {
  T const* keys;
  T compare_value;

  __device__ bool operator()(size_type idx) const
  {
    T const key_value = keys[idx];

    if constexpr (Op == ast::ast_operator::LESS) {
      return key_value < compare_value;
    } else if constexpr (Op == ast::ast_operator::LESS_EQUAL) {
      return key_value <= compare_value;
    } else if constexpr (Op == ast::ast_operator::GREATER) {
      return key_value > compare_value;
    } else if constexpr (Op == ast::ast_operator::GREATER_EQUAL) {
      return key_value >= compare_value;
    } else if constexpr (Op == ast::ast_operator::EQUAL) {
      return key_value == compare_value;
    } else if constexpr (Op == ast::ast_operator::NOT_EQUAL) {
      return key_value != compare_value;
    }
    return false;
  }
};

/**
 * @brief Build key filter mask using comparison operator.
 */
template <typename T>
std::unique_ptr<column> build_comparison_key_mask(column_view const& keys,
                                                  ast::ast_operator op,
                                                  T compare_value,
                                                  rmm::cuda_stream_view stream,
                                                  rmm::device_async_resource_ref mr)
{
  auto const num_keys = keys.size();
  auto key_mask       = make_fixed_width_column(
    data_type{type_id::BOOL8}, num_keys, mask_state::UNALLOCATED, stream, mr);

  auto const keys_data = keys.data<T>();
  auto output          = key_mask->mutable_view().data<bool>();

  auto eval_filter = [keys_data, compare_value, output, op] __device__(size_type idx) {
    T const key_value = keys_data[idx];
    bool result       = false;

    switch (op) {
      case ast::ast_operator::LESS: result = key_value < compare_value; break;
      case ast::ast_operator::LESS_EQUAL: result = key_value <= compare_value; break;
      case ast::ast_operator::GREATER: result = key_value > compare_value; break;
      case ast::ast_operator::GREATER_EQUAL: result = key_value >= compare_value; break;
      case ast::ast_operator::EQUAL: result = key_value == compare_value; break;
      case ast::ast_operator::NOT_EQUAL: result = key_value != compare_value; break;
      default: break;
    }

    output[idx] = result;
  };

  thrust::for_each(rmm::exec_policy(stream),
                   thrust::make_counting_iterator<size_type>(0),
                   thrust::make_counting_iterator<size_type>(num_keys),
                   eval_filter);

  return key_mask;
}

/**
 * @brief Type dispatcher for building comparison key mask.
 */
struct build_key_mask_dispatcher {
  column_view const& keys;
  ast::ast_operator op;
  scalar const& compare_value;
  rmm::cuda_stream_view stream;
  rmm::device_async_resource_ref mr;

  template <typename T, CUDF_ENABLE_IF(cudf::is_numeric<T>() || cudf::is_chrono<T>())>
  std::unique_ptr<column> operator()()
  {
    using ScalarType = cudf::scalar_type_t<T>;
    auto const& typed_scalar = static_cast<ScalarType const&>(compare_value);
    return build_comparison_key_mask<T>(keys, op, typed_scalar.value(stream), stream, mr);
  }

  template <typename T, CUDF_ENABLE_IF(!cudf::is_numeric<T>() && !cudf::is_chrono<T>())>
  std::unique_ptr<column> operator()()
  {
    CUDF_FAIL("Unsupported type for dictionary filter comparison");
  }
};

}  // namespace

std::unique_ptr<column> evaluate_filter_on_keys(column_view const& keys,
                                                ast::expression const& filter,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr)
{
  // Create a single-column table with keys for AST evaluation
  auto const keys_table = table_view{{keys}};

  // Use cudf::compute_column to evaluate the filter expression on keys
  return cudf::compute_column(keys_table, filter, stream, mr);
}

std::unique_ptr<column> apply_dictionary_filter(dictionary_column_view const& dict_col,
                                                column_view const& key_filter_result,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr)
{
  auto const num_rows = dict_col.size();
  auto const num_keys = dict_col.keys().size();

  CUDF_EXPECTS(key_filter_result.size() == num_keys,
               "Key filter result size must match number of dictionary keys");
  CUDF_EXPECTS(key_filter_result.type().id() == type_id::BOOL8,
               "Key filter result must be boolean type");

  // Create output boolean mask
  auto output_mask = make_fixed_width_column(
    data_type{type_id::BOOL8}, num_rows, mask_state::UNALLOCATED, stream, mr);

  // Get raw pointers
  auto const indices_ptr = dict_col.indices().data<int32_t>();
  auto const key_mask_ptr = key_filter_result.data<bool>();
  auto output_ptr = output_mask->mutable_view().data<bool>();

  // Launch kernel
  constexpr int block_size = 256;
  auto const num_blocks = cudf::util::div_rounding_up_safe(num_rows, block_size);

  if (dict_col.indices().has_nulls()) {
    apply_dict_filter_kernel_nullable<block_size>
      <<<num_blocks, block_size, 0, stream.value()>>>(
        indices_ptr, dict_col.indices().null_mask(), key_mask_ptr, output_ptr, num_rows);
  } else {
    apply_dict_filter_kernel<block_size>
      <<<num_blocks, block_size, 0, stream.value()>>>(
        indices_ptr, key_mask_ptr, output_ptr, num_rows);
  }

  return output_mask;
}

std::unique_ptr<column> filter_dictionary_column(dictionary_column_view const& dict_col,
                                                 ast::expression const& filter,
                                                 rmm::cuda_stream_view stream,
                                                 rmm::device_async_resource_ref mr)
{
  // Step 1: Evaluate filter on keys
  auto key_mask = evaluate_filter_on_keys(dict_col.keys(), filter, stream, mr);

  // Step 2: Apply to indices
  return apply_dictionary_filter(dict_col, key_mask->view(), stream, mr);
}

std::unique_ptr<column> filter_dictionary_column(dictionary_column_view const& dict_col,
                                                 ast::ast_operator op,
                                                 scalar const& value,
                                                 rmm::cuda_stream_view stream,
                                                 rmm::device_async_resource_ref mr)
{
  // Step 1: Build key mask using direct comparison
  auto const& keys = dict_col.keys();
  auto key_mask = cudf::type_dispatcher(
    keys.type(), build_key_mask_dispatcher{keys, op, value, stream, mr});

  // Step 2: Apply to indices
  return apply_dictionary_filter(dict_col, key_mask->view(), stream, mr);
}

bool should_use_dictionary_filter(size_type num_keys,
                                  size_type num_rows,
                                  std::optional<double> selectivity_hint)
{
  // Heuristic: Use dictionary filter if keys << rows
  // The threshold depends on the overhead of gather vs comparison

  // If we have very few rows, just do regular filter
  if (num_rows < 1000) { return false; }

  // If keys >= rows, no benefit from dictionary filter
  if (num_keys >= num_rows) { return false; }

  // Calculate the ratio of keys to rows
  double const ratio = static_cast<double>(num_keys) / static_cast<double>(num_rows);

  // Use dictionary filter if keys are less than 10% of rows
  // This is a conservative threshold - can be tuned based on benchmarks
  if (ratio < 0.1) { return true; }

  // For mid-range ratios, consider selectivity
  if (selectivity_hint.has_value()) {
    // If filter is very selective (few rows pass), dictionary filter helps less
    // because we're doing the gather anyway
    double const selectivity = selectivity_hint.value();

    // If selectivity is low (< 10%) and ratio is reasonable (< 50%), use dict filter
    if (selectivity < 0.1 && ratio < 0.5) { return true; }
  }

  return false;
}

}  // namespace detail

// Public API implementations
std::unique_ptr<column> evaluate_filter_on_keys(column_view const& keys,
                                                ast::expression const& filter,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr)
{
  return detail::evaluate_filter_on_keys(keys, filter, stream, mr);
}

std::unique_ptr<column> apply_dictionary_filter(dictionary_column_view const& dict_col,
                                                column_view const& key_filter_result,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr)
{
  return detail::apply_dictionary_filter(dict_col, key_filter_result, stream, mr);
}

std::unique_ptr<column> filter_dictionary_column(dictionary_column_view const& dict_col,
                                                 ast::expression const& filter,
                                                 rmm::cuda_stream_view stream,
                                                 rmm::device_async_resource_ref mr)
{
  return detail::filter_dictionary_column(dict_col, filter, stream, mr);
}

std::unique_ptr<column> filter_dictionary_column(dictionary_column_view const& dict_col,
                                                 ast::ast_operator op,
                                                 scalar const& value,
                                                 rmm::cuda_stream_view stream,
                                                 rmm::device_async_resource_ref mr)
{
  return detail::filter_dictionary_column(dict_col, op, value, stream, mr);
}

bool should_use_dictionary_filter(size_type num_keys,
                                  size_type num_rows,
                                  std::optional<double> selectivity_hint)
{
  return detail::should_use_dictionary_filter(num_keys, num_rows, selectivity_hint);
}

}  // namespace dictionary
}  // namespace cudf
