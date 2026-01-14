/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file dictionary_filter_cache.hpp
 * @brief Dictionary Filter Cache for optimized filter evaluation on dictionary-encoded columns
 *
 * This implements Velox-style Dictionary Filter Cache optimization:
 * - For dictionary-encoded columns with low cardinality (few distinct values)
 * - Evaluate filter expression once per dictionary value instead of once per row
 * - Cache results for O(1) lookup during row filtering
 *
 * Example performance improvement:
 *   Without cache: 600M rows × filter evaluation = 600M evaluations
 *   With cache: 2555 dict values × evaluation + 600M O(1) lookups
 */

#pragma once

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/device_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <memory>
#include <optional>

namespace cudf::io::parquet::experimental::detail {

/**
 * @brief Result states for dictionary filter cache entries
 */
enum class filter_cache_state : uint8_t {
  NOT_EVALUATED = 0,  ///< Filter not yet evaluated for this dictionary value
  PASS          = 1,  ///< Dictionary value passes the filter
  FAIL          = 2   ///< Dictionary value fails the filter
};

/**
 * @brief Dictionary Filter Cache for a single column
 *
 * Caches filter evaluation results for each dictionary value to avoid
 * redundant filter evaluations during row processing.
 */
class dictionary_filter_cache {
 public:
  /**
   * @brief Construct a dictionary filter cache
   *
   * @param num_dict_entries Number of entries in the dictionary
   * @param stream CUDA stream for memory operations
   * @param mr Memory resource for device allocations
   */
  dictionary_filter_cache(cudf::size_type num_dict_entries,
                          rmm::cuda_stream_view stream,
                          rmm::device_async_resource_ref mr);

  /**
   * @brief Get the number of dictionary entries
   */
  [[nodiscard]] cudf::size_type num_entries() const noexcept { return _num_entries; }

  /**
   * @brief Get device pointer to the filter cache
   */
  [[nodiscard]] filter_cache_state* data() noexcept { return _cache.data(); }

  /**
   * @brief Get const device pointer to the filter cache
   */
  [[nodiscard]] filter_cache_state const* data() const noexcept { return _cache.data(); }

  /**
   * @brief Check if the cache has been populated with filter results
   */
  [[nodiscard]] bool is_populated() const noexcept { return _populated; }

  /**
   * @brief Mark the cache as populated
   */
  void set_populated() noexcept { _populated = true; }

 private:
  cudf::size_type _num_entries;
  rmm::device_uvector<filter_cache_state> _cache;
  bool _populated{false};
};

/**
 * @brief Build dictionary filter cache by evaluating filter on dictionary values
 *
 * This function evaluates the filter expression against all unique dictionary values
 * and caches the results. Subsequent row filtering can use O(1) lookups instead of
 * re-evaluating the filter for each row.
 *
 * @tparam T The data type of dictionary values
 *
 * @param dict_values Column view of dictionary values (from dictionary page)
 * @param filter Filter expression to evaluate
 * @param stream CUDA stream for kernel execution
 * @param mr Memory resource for allocations
 *
 * @return Dictionary filter cache with evaluated results
 */
template <typename T>
std::unique_ptr<dictionary_filter_cache> build_dictionary_filter_cache(
  cudf::column_view const& dict_values,
  cudf::ast::expression const& filter,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Apply dictionary filter cache to generate row mask
 *
 * Uses the cached filter results to generate a boolean mask indicating
 * which rows pass the filter, based on their dictionary indices.
 *
 * @param dict_indices Column of dictionary indices for each row
 * @param cache The populated dictionary filter cache
 * @param stream CUDA stream for kernel execution
 * @param mr Memory resource for output allocation
 *
 * @return Boolean column where true indicates the row passes the filter
 */
std::unique_ptr<cudf::column> apply_dictionary_filter_cache(
  cudf::column_view const& dict_indices,
  dictionary_filter_cache const& cache,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Evaluate comparison filter on dictionary values and build cache
 *
 * Optimized path for simple comparison filters (e.g., col < value, col == value)
 * that are common in SQL queries.
 *
 * @tparam T The data type of dictionary values
 *
 * @param dict_values Column view of dictionary values
 * @param op Comparison operator
 * @param scalar_value Scalar value to compare against
 * @param stream CUDA stream for kernel execution
 * @param mr Memory resource for allocations
 *
 * @return Dictionary filter cache with evaluated results
 */
template <typename T>
std::unique_ptr<dictionary_filter_cache> build_comparison_filter_cache(
  cudf::column_view const& dict_values,
  cudf::ast::ast_operator op,
  cudf::scalar const& scalar_value,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Check if a column benefits from dictionary filter cache
 *
 * Dictionary filter cache is beneficial when:
 * - Column is dictionary-encoded
 * - Cardinality (number of distinct values) is much smaller than row count
 * - Filter selectivity is high (many rows filtered out)
 *
 * @param num_dict_values Number of dictionary values
 * @param num_rows Number of rows in the column chunk
 * @param selectivity_hint Optional hint about expected filter selectivity (0.0 to 1.0)
 *
 * @return True if dictionary filter cache would be beneficial
 */
[[nodiscard]] bool should_use_dictionary_filter_cache(
  cudf::size_type num_dict_values,
  cudf::size_type num_rows,
  std::optional<double> selectivity_hint = std::nullopt);

}  // namespace cudf::io::parquet::experimental::detail
