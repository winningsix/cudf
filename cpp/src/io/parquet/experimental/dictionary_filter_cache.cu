/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file dictionary_filter_cache.cu
 * @brief Implementation of Dictionary Filter Cache for Parquet reader optimization
 */

#include "dictionary_filter_cache.hpp"

#include <cudf/ast/detail/expression_evaluator.cuh>
#include <cudf/ast/detail/expression_transformer.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/transform.h>

namespace cudf::io::parquet::experimental::detail {

namespace {

// Threshold ratio: if num_dict_values / num_rows < this, use cache
constexpr double CARDINALITY_RATIO_THRESHOLD = 0.01;  // 1%

// Minimum row count to consider using cache (avoid overhead for small data)
constexpr cudf::size_type MIN_ROWS_FOR_CACHE = 10000;

// Maximum dictionary size to cache (very large dictionaries may not benefit)
constexpr cudf::size_type MAX_DICT_SIZE_FOR_CACHE = 1000000;

/**
 * @brief CUDA kernel to evaluate comparison filter on dictionary values
 *
 * @tparam T Data type of dictionary values
 * @tparam Op Comparison operator functor type
 */
template <typename T, typename Op>
CUDF_KERNEL void evaluate_comparison_filter_kernel(T const* dict_values,
                                                   cudf::size_type num_values,
                                                   T compare_value,
                                                   filter_cache_state* cache,
                                                   Op op)
{
  auto const idx = cudf::detail::grid_1d::global_thread_id();
  if (idx < num_values) {
    cache[idx] = op(dict_values[idx], compare_value) ? filter_cache_state::PASS
                                                     : filter_cache_state::FAIL;
  }
}

/**
 * @brief CUDA kernel to apply filter cache to dictionary indices
 */
CUDF_KERNEL void apply_filter_cache_kernel(cudf::size_type const* dict_indices,
                                           cudf::size_type num_rows,
                                           filter_cache_state const* cache,
                                           bool* output_mask)
{
  auto const idx = cudf::detail::grid_1d::global_thread_id();
  if (idx < num_rows) {
    auto const dict_idx = dict_indices[idx];
    output_mask[idx]    = (cache[dict_idx] == filter_cache_state::PASS);
  }
}

/**
 * @brief Comparison operator functors for filter evaluation
 */
struct less_op {
  template <typename T>
  __device__ bool operator()(T const& lhs, T const& rhs) const
  {
    return lhs < rhs;
  }
};

struct less_equal_op {
  template <typename T>
  __device__ bool operator()(T const& lhs, T const& rhs) const
  {
    return lhs <= rhs;
  }
};

struct greater_op {
  template <typename T>
  __device__ bool operator()(T const& lhs, T const& rhs) const
  {
    return lhs > rhs;
  }
};

struct greater_equal_op {
  template <typename T>
  __device__ bool operator()(T const& lhs, T const& rhs) const
  {
    return lhs >= rhs;
  }
};

struct equal_op {
  template <typename T>
  __device__ bool operator()(T const& lhs, T const& rhs) const
  {
    return lhs == rhs;
  }
};

struct not_equal_op {
  template <typename T>
  __device__ bool operator()(T const& lhs, T const& rhs) const
  {
    return lhs != rhs;
  }
};

/**
 * @brief Type dispatcher functor for building comparison filter cache
 */
struct build_comparison_cache_functor {
  template <typename T, CUDF_ENABLE_IF(cudf::is_relationally_comparable<T, T>())>
  std::unique_ptr<dictionary_filter_cache> operator()(cudf::column_view const& dict_values,
                                                      cudf::ast::ast_operator op,
                                                      cudf::scalar const& scalar_value,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr)
  {
    auto const num_values = dict_values.size();
    auto cache = std::make_unique<dictionary_filter_cache>(num_values, stream, mr);

    if (num_values == 0) {
      cache->set_populated();
      return cache;
    }

    // Get the scalar value
    auto const& typed_scalar = static_cast<cudf::scalar_type_t<T> const&>(scalar_value);
    T const compare_value    = typed_scalar.value(stream);

    auto const* dict_data   = dict_values.data<T>();
    auto* cache_data        = cache->data();
    auto const block_size   = 256;
    auto const num_blocks   = cudf::util::div_rounding_up_safe(num_values, block_size);

    // Launch appropriate kernel based on operator
    switch (op) {
      case cudf::ast::ast_operator::LESS:
        evaluate_comparison_filter_kernel<<<num_blocks, block_size, 0, stream.value()>>>(
          dict_data, num_values, compare_value, cache_data, less_op{});
        break;
      case cudf::ast::ast_operator::LESS_EQUAL:
        evaluate_comparison_filter_kernel<<<num_blocks, block_size, 0, stream.value()>>>(
          dict_data, num_values, compare_value, cache_data, less_equal_op{});
        break;
      case cudf::ast::ast_operator::GREATER:
        evaluate_comparison_filter_kernel<<<num_blocks, block_size, 0, stream.value()>>>(
          dict_data, num_values, compare_value, cache_data, greater_op{});
        break;
      case cudf::ast::ast_operator::GREATER_EQUAL:
        evaluate_comparison_filter_kernel<<<num_blocks, block_size, 0, stream.value()>>>(
          dict_data, num_values, compare_value, cache_data, greater_equal_op{});
        break;
      case cudf::ast::ast_operator::EQUAL:
        evaluate_comparison_filter_kernel<<<num_blocks, block_size, 0, stream.value()>>>(
          dict_data, num_values, compare_value, cache_data, equal_op{});
        break;
      case cudf::ast::ast_operator::NOT_EQUAL:
        evaluate_comparison_filter_kernel<<<num_blocks, block_size, 0, stream.value()>>>(
          dict_data, num_values, compare_value, cache_data, not_equal_op{});
        break;
      default: CUDF_FAIL("Unsupported comparison operator for dictionary filter cache");
    }

    cache->set_populated();
    return cache;
  }

  template <typename T, CUDF_ENABLE_IF(!cudf::is_relationally_comparable<T, T>())>
  std::unique_ptr<dictionary_filter_cache> operator()(cudf::column_view const&,
                                                      cudf::ast::ast_operator,
                                                      cudf::scalar const&,
                                                      rmm::cuda_stream_view,
                                                      rmm::device_async_resource_ref)
  {
    CUDF_FAIL("Dictionary filter cache not supported for this data type");
  }
};

}  // namespace

dictionary_filter_cache::dictionary_filter_cache(cudf::size_type num_dict_entries,
                                                 rmm::cuda_stream_view stream,
                                                 rmm::device_async_resource_ref mr)
  : _num_entries{num_dict_entries}, _cache{static_cast<std::size_t>(num_dict_entries), stream, mr}
{
  // Initialize cache with NOT_EVALUATED state
  thrust::fill(rmm::exec_policy_nosync(stream),
               _cache.begin(),
               _cache.end(),
               filter_cache_state::NOT_EVALUATED);
}

template <typename T>
std::unique_ptr<dictionary_filter_cache> build_comparison_filter_cache(
  cudf::column_view const& dict_values,
  cudf::ast::ast_operator op,
  cudf::scalar const& scalar_value,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  return build_comparison_cache_functor{}
    .template operator()<T>(dict_values, op, scalar_value, stream, mr);
}

std::unique_ptr<cudf::column> apply_dictionary_filter_cache(
  cudf::column_view const& dict_indices,
  dictionary_filter_cache const& cache,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  CUDF_EXPECTS(cache.is_populated(), "Dictionary filter cache must be populated before use");

  auto const num_rows = dict_indices.size();

  // Create output boolean column
  auto output =
    cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::BOOL8}, num_rows, mask_state::UNALLOCATED, stream, mr);

  if (num_rows == 0) { return output; }

  auto const* indices_data = dict_indices.data<cudf::size_type>();
  auto const* cache_data   = cache.data();
  auto* output_data        = output->mutable_view().data<bool>();

  auto const block_size = 256;
  auto const num_blocks = cudf::util::div_rounding_up_safe(num_rows, block_size);

  apply_filter_cache_kernel<<<num_blocks, block_size, 0, stream.value()>>>(
    indices_data, num_rows, cache_data, output_data);

  return output;
}

bool should_use_dictionary_filter_cache(cudf::size_type num_dict_values,
                                        cudf::size_type num_rows,
                                        std::optional<double> selectivity_hint)
{
  // Don't use cache for very small datasets
  if (num_rows < MIN_ROWS_FOR_CACHE) { return false; }

  // Don't use cache for very large dictionaries
  if (num_dict_values > MAX_DICT_SIZE_FOR_CACHE) { return false; }

  // Check cardinality ratio
  double const cardinality_ratio = static_cast<double>(num_dict_values) / num_rows;

  // If selectivity hint is provided, adjust threshold
  if (selectivity_hint.has_value()) {
    // Higher selectivity (more rows filtered) -> more beneficial
    double const adjusted_threshold = CARDINALITY_RATIO_THRESHOLD * (1.0 + selectivity_hint.value());
    return cardinality_ratio < adjusted_threshold;
  }

  return cardinality_ratio < CARDINALITY_RATIO_THRESHOLD;
}

// Explicit template instantiations for common types
#define INSTANTIATE_BUILD_COMPARISON_CACHE(T)                                \
  template std::unique_ptr<dictionary_filter_cache> build_comparison_filter_cache<T>( \
    cudf::column_view const& dict_values,                                    \
    cudf::ast::ast_operator op,                                              \
    cudf::scalar const& scalar_value,                                        \
    rmm::cuda_stream_view stream,                                            \
    rmm::device_async_resource_ref mr)

INSTANTIATE_BUILD_COMPARISON_CACHE(int8_t);
INSTANTIATE_BUILD_COMPARISON_CACHE(int16_t);
INSTANTIATE_BUILD_COMPARISON_CACHE(int32_t);
INSTANTIATE_BUILD_COMPARISON_CACHE(int64_t);
INSTANTIATE_BUILD_COMPARISON_CACHE(uint8_t);
INSTANTIATE_BUILD_COMPARISON_CACHE(uint16_t);
INSTANTIATE_BUILD_COMPARISON_CACHE(uint32_t);
INSTANTIATE_BUILD_COMPARISON_CACHE(uint64_t);
INSTANTIATE_BUILD_COMPARISON_CACHE(float);
INSTANTIATE_BUILD_COMPARISON_CACHE(double);

// Timestamp types
INSTANTIATE_BUILD_COMPARISON_CACHE(cudf::timestamp_D);
INSTANTIATE_BUILD_COMPARISON_CACHE(cudf::timestamp_s);
INSTANTIATE_BUILD_COMPARISON_CACHE(cudf::timestamp_ms);
INSTANTIATE_BUILD_COMPARISON_CACHE(cudf::timestamp_us);
INSTANTIATE_BUILD_COMPARISON_CACHE(cudf::timestamp_ns);

#undef INSTANTIATE_BUILD_COMPARISON_CACHE

}  // namespace cudf::io::parquet::experimental::detail
