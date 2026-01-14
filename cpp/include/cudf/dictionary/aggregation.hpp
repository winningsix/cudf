/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file aggregation.hpp
 * @brief Aggregation operations optimized for dictionary columns.
 *
 * These functions provide efficient aggregation on DICTIONARY32 columns by
 * using dictionary indices as direct bucket keys, avoiding hash table overhead.
 *
 * For low-cardinality columns (e.g., l_returnflag with 3 unique values),
 * this provides significant speedup over hash-based groupby.
 */

#include <cudf/column/column.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream_view.hpp>

namespace CUDF_EXPORT cudf {
namespace dictionary {

/**
 * @addtogroup dictionary_aggregation
 * @{
 * @file
 */

/**
 * @brief Count rows by dictionary key.
 *
 * Counts the number of rows for each unique dictionary key.
 * Uses direct bucket indexing instead of hash table.
 *
 * @code{.cpp}
 * // Example: COUNT(*) GROUP BY l_returnflag
 * auto dict_col = ...;  // DICTIONARY32 column with 3 keys: A, N, R
 * auto result = count_by_dictionary(dict_col, stream, mr);
 * // Returns table with 2 columns: [keys, counts]
 * // keys:   [A, N, R]
 * // counts: [count_A, count_N, count_R]
 * @endcode
 *
 * @param keys Dictionary column to group by
 * @param stream CUDA stream
 * @param mr Memory resource
 * @return Table with (keys, counts) columns
 */
std::unique_ptr<table> count_by_dictionary(
  dictionary_column_view const& keys,
  rmm::cuda_stream_view stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Sum values by dictionary key.
 *
 * Computes the sum of values for each unique dictionary key.
 *
 * @code{.cpp}
 * // Example: SUM(l_quantity) GROUP BY l_returnflag
 * auto keys = ...;    // DICTIONARY32 column
 * auto values = ...;  // Numeric column to sum
 * auto result = sum_by_dictionary(keys, values, stream, mr);
 * // Returns table with 2 columns: [keys, sums]
 * @endcode
 *
 * @param keys Dictionary column to group by
 * @param values Numeric column to sum
 * @param stream CUDA stream
 * @param mr Memory resource
 * @return Table with (keys, sums) columns
 */
std::unique_ptr<table> sum_by_dictionary(
  dictionary_column_view const& keys,
  column_view const& values,
  rmm::cuda_stream_view stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Average values by dictionary key.
 *
 * Computes the average of values for each unique dictionary key.
 *
 * @param keys Dictionary column to group by
 * @param values Numeric column to average
 * @param stream CUDA stream
 * @param mr Memory resource
 * @return Table with (keys, averages) columns
 */
std::unique_ptr<table> avg_by_dictionary(
  dictionary_column_view const& keys,
  column_view const& values,
  rmm::cuda_stream_view stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Min values by dictionary key.
 *
 * Finds the minimum value for each unique dictionary key.
 *
 * @param keys Dictionary column to group by
 * @param values Numeric column to find min
 * @param stream CUDA stream
 * @param mr Memory resource
 * @return Table with (keys, mins) columns
 */
std::unique_ptr<table> min_by_dictionary(
  dictionary_column_view const& keys,
  column_view const& values,
  rmm::cuda_stream_view stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Max values by dictionary key.
 *
 * Finds the maximum value for each unique dictionary key.
 *
 * @param keys Dictionary column to group by
 * @param values Numeric column to find max
 * @param stream CUDA stream
 * @param mr Memory resource
 * @return Table with (keys, maxs) columns
 */
std::unique_ptr<table> max_by_dictionary(
  dictionary_column_view const& keys,
  column_view const& values,
  rmm::cuda_stream_view stream      = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/** @} */  // end of dictionary_aggregation group

}  // namespace dictionary
}  // namespace CUDF_EXPORT cudf
