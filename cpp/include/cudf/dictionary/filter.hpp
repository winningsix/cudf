/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file filter.hpp
 * @brief Filter operations optimized for dictionary columns.
 *
 * These functions provide efficient filtering on DICTIONARY32 columns by
 * evaluating filter expressions once on dictionary keys (small set) and
 * then applying the result to all rows via O(1) index lookup.
 *
 * For example, with a column of 600M rows but only 2555 unique dictionary keys:
 * - Traditional filter: 600M comparisons
 * - Dictionary filter: 2555 comparisons + 600M gathers
 * - Speedup: 235,000x fewer comparisons
 */

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream_view.hpp>

namespace CUDF_EXPORT cudf {
namespace dictionary {

/**
 * @addtogroup dictionary_filter
 * @{
 * @file
 */

/**
 * @brief Evaluate a filter expression on dictionary keys.
 *
 * This function evaluates the filter expression once on the dictionary keys,
 * producing a boolean column with one entry per key. This result can be
 * used with `apply_dictionary_filter()` for efficient row-level filtering.
 *
 * @code{.cpp}
 * // Example: Filter l_shipdate < '1998-09-01'
 * auto dict_col = ...;  // DICTIONARY32 column
 * auto filter = ast::operation(ast::ast_operator::LESS, col_ref(0), literal(date_value));
 *
 * // Step 1: Evaluate on keys (2555 comparisons)
 * auto key_mask = evaluate_filter_on_keys(dict_col.keys(), filter, stream, mr);
 *
 * // Step 2: Apply to indices (600M gathers)
 * auto row_mask = apply_dictionary_filter(dict_col, key_mask, stream, mr);
 * @endcode
 *
 * @param keys Dictionary keys column
 * @param filter Filter expression to evaluate (uses column_reference(0) for keys)
 * @param stream CUDA stream
 * @param mr Memory resource
 * @return Boolean column with filter result for each key
 */
std::unique_ptr<column> evaluate_filter_on_keys(
  column_view const& keys,
  ast::expression const& filter,
  rmm::cuda_stream_view stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Apply pre-computed key filter result to dictionary indices.
 *
 * Uses the key_filter_result (from `evaluate_filter_on_keys`) to produce
 * a row-level boolean mask via O(1) gather operations.
 *
 * @param dict_col Dictionary column to filter
 * @param key_filter_result Boolean column from evaluate_filter_on_keys()
 * @param stream CUDA stream
 * @param mr Memory resource
 * @return Boolean column with filter result for each row
 */
std::unique_ptr<column> apply_dictionary_filter(
  dictionary_column_view const& dict_col,
  column_view const& key_filter_result,
  rmm::cuda_stream_view stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief One-step filter on dictionary column.
 *
 * Convenience function that combines `evaluate_filter_on_keys` and
 * `apply_dictionary_filter` into a single call.
 *
 * @param dict_col Dictionary column to filter
 * @param filter Filter expression to apply
 * @param stream CUDA stream
 * @param mr Memory resource
 * @return Boolean column with filter result for each row
 */
std::unique_ptr<column> filter_dictionary_column(
  dictionary_column_view const& dict_col,
  ast::expression const& filter,
  rmm::cuda_stream_view stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Filter dictionary column with comparison operation.
 *
 * Optimized path for simple comparison filters (e.g., col < value).
 * Uses direct kernel implementation without AST overhead.
 *
 * @param dict_col Dictionary column to filter
 * @param op Comparison operator (LESS, LESS_EQUAL, GREATER, GREATER_EQUAL, EQUAL, NOT_EQUAL)
 * @param value Scalar value to compare against
 * @param stream CUDA stream
 * @param mr Memory resource
 * @return Boolean column with filter result for each row
 */
std::unique_ptr<column> filter_dictionary_column(
  dictionary_column_view const& dict_col,
  ast::ast_operator op,
  scalar const& value,
  rmm::cuda_stream_view stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Check if dictionary filtering would be beneficial.
 *
 * Dictionary filtering is most beneficial when:
 * - Number of unique keys << number of rows
 * - Filter expression is expensive (e.g., string comparison)
 *
 * @param num_keys Number of dictionary keys
 * @param num_rows Number of rows in the column
 * @param selectivity_hint Optional hint about expected selectivity (0.0 to 1.0)
 * @return true if dictionary filtering is recommended
 */
[[nodiscard]] bool should_use_dictionary_filter(
  size_type num_keys,
  size_type num_rows,
  std::optional<double> selectivity_hint = std::nullopt);

/** @} */  // end of dictionary_filter group

}  // namespace dictionary
}  // namespace CUDF_EXPORT cudf
