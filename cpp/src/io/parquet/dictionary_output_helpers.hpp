/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file dictionary_output_helpers.hpp
 * @brief Helper functions for outputting Parquet columns as DICTIONARY32 type.
 */

#include "parquet_gpu.hpp"

#include <cudf/column/column.hpp>
#include <cudf/io/parquet.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_async_resource_ref.hpp>

#include <optional>
#include <string>
#include <vector>

namespace cudf::io::parquet::detail {

/**
 * @brief Check if a column should be output as dictionary-encoded.
 *
 * @param col_name Column name to check
 * @param dictionary_output_columns Optional list of columns to output as dictionary
 * @return true if the column should be output as DICTIONARY32
 */
[[nodiscard]] bool should_output_as_dictionary(
  std::string const& col_name,
  std::optional<std::vector<std::string>> const& dictionary_output_columns);

/**
 * @brief Check if a column chunk uses dictionary encoding throughout.
 *
 * A column can only be output as DICTIONARY32 if all its pages use
 * dictionary encoding. Mixed encoding (some dict, some plain) is not supported.
 *
 * @param chunk Column chunk descriptor
 * @param pages Device span of page info
 * @param stream CUDA stream
 * @return true if all pages in the chunk use dictionary encoding
 */
[[nodiscard]] bool is_fully_dictionary_encoded(ColumnChunkDesc const& chunk,
                                               device_span<PageInfo const> pages,
                                               rmm::cuda_stream_view stream);

/**
 * @brief Extract dictionary keys from a column chunk.
 *
 * Reads the dictionary page and extracts all unique values as a cudf column.
 *
 * @param chunk Column chunk descriptor containing dictionary page info
 * @param key_type Data type of the dictionary keys
 * @param stream CUDA stream
 * @param mr Memory resource for allocation
 * @return Column containing dictionary keys
 */
[[nodiscard]] std::unique_ptr<cudf::column> extract_dictionary_keys(
  ColumnChunkDesc const& chunk,
  cudf::data_type key_type,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Construct a DICTIONARY32 column from indices and keys.
 *
 * @param indices Column containing INT32 dictionary indices
 * @param keys Column containing dictionary keys
 * @param null_mask Null mask for the column
 * @param null_count Number of null values
 * @param stream CUDA stream
 * @param mr Memory resource for allocation
 * @return DICTIONARY32 column
 */
[[nodiscard]] std::unique_ptr<cudf::column> make_dictionary_output_column(
  std::unique_ptr<cudf::column> indices,
  std::unique_ptr<cudf::column> keys,
  rmm::device_buffer&& null_mask,
  cudf::size_type null_count,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Get the cudf data type for dictionary keys based on Parquet type.
 *
 * @param physical_type Parquet physical type
 * @param logical_type Optional Parquet logical type
 * @return cudf data type for the keys
 */
[[nodiscard]] cudf::data_type get_dictionary_key_type(
  Type physical_type, std::optional<LogicalType> const& logical_type);

}  // namespace cudf::io::parquet::detail
