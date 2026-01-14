/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file dictionary_output_helpers.cu
 * @brief Implementation of helper functions for dictionary output.
 */

#include "dictionary_output_helpers.hpp"
#include "parquet_gpu.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <algorithm>

namespace cudf::io::parquet::detail {

bool should_output_as_dictionary(
  std::string const& col_name,
  std::optional<std::vector<std::string>> const& dictionary_output_columns)
{
  if (!dictionary_output_columns.has_value()) { return false; }

  auto const& cols = dictionary_output_columns.value();
  return std::find(cols.begin(), cols.end(), col_name) != cols.end();
}

bool is_fully_dictionary_encoded(ColumnChunkDesc const& chunk,
                                 device_span<PageInfo const> pages,
                                 rmm::cuda_stream_view stream)
{
  // For now, check if the chunk has dictionary encoding enabled
  // A more thorough check would iterate through all pages

  // Check if there's a dictionary page
  // If codec is PLAIN_DICTIONARY or RLE_DICTIONARY, it's dictionary encoded
  // This is a simplified check - real implementation would need to verify
  // all data pages use dictionary encoding

  // TODO: Implement proper check by iterating through pages
  // For now, return false to indicate the feature is not yet ready
  return false;
}

std::unique_ptr<cudf::column> extract_dictionary_keys(ColumnChunkDesc const& chunk,
                                                       cudf::data_type key_type,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  // TODO: Implement dictionary keys extraction from dictionary page
  //
  // The dictionary page contains:
  // - For fixed-width types: contiguous array of values
  // - For strings: length-prefixed strings (4-byte length + chars)
  //
  // Steps:
  // 1. Get dictionary page data from chunk
  // 2. Parse based on physical type
  // 3. Create column from parsed values
  //
  // For now, return empty column as placeholder

  return cudf::make_empty_column(key_type);
}

std::unique_ptr<cudf::column> make_dictionary_output_column(
  std::unique_ptr<cudf::column> indices,
  std::unique_ptr<cudf::column> keys,
  rmm::device_buffer&& null_mask,
  cudf::size_type null_count,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  return cudf::make_dictionary_column(
    std::move(keys), std::move(indices), std::move(null_mask), null_count, stream, mr);
}

cudf::data_type get_dictionary_key_type(Type physical_type,
                                        std::optional<LogicalType> const& logical_type)
{
  // Map Parquet physical type to cudf data type for dictionary keys

  switch (physical_type) {
    case Type::BOOLEAN: return cudf::data_type{cudf::type_id::BOOL8};

    case Type::INT32:
      if (logical_type.has_value()) {
        switch (logical_type->type) {
          case LogicalType::DATE: return cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
          case LogicalType::TIME:
            // TIME_MILLIS
            return cudf::data_type{cudf::type_id::DURATION_MILLISECONDS};
          case LogicalType::DECIMAL:
            // Decimal stored as INT32
            return cudf::data_type{cudf::type_id::DECIMAL32};
          default: break;
        }
      }
      return cudf::data_type{cudf::type_id::INT32};

    case Type::INT64:
      if (logical_type.has_value()) {
        switch (logical_type->type) {
          case LogicalType::TIMESTAMP_MILLIS:
            return cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS};
          case LogicalType::TIMESTAMP_MICROS:
            return cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};
          case LogicalType::DECIMAL:
            // Decimal stored as INT64
            return cudf::data_type{cudf::type_id::DECIMAL64};
          default: break;
        }
      }
      return cudf::data_type{cudf::type_id::INT64};

    case Type::FLOAT: return cudf::data_type{cudf::type_id::FLOAT32};

    case Type::DOUBLE: return cudf::data_type{cudf::type_id::FLOAT64};

    case Type::BYTE_ARRAY:
      // Strings (most common case for dictionary encoding)
      return cudf::data_type{cudf::type_id::STRING};

    case Type::FIXED_LEN_BYTE_ARRAY:
      if (logical_type.has_value() && logical_type->type == LogicalType::DECIMAL) {
        return cudf::data_type{cudf::type_id::DECIMAL128};
      }
      // Binary data - treat as string for now
      return cudf::data_type{cudf::type_id::STRING};

    case Type::INT96:
      // INT96 timestamps - convert to TIMESTAMP_NANOSECONDS
      return cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS};

    default:
      // Unknown type - default to INT32
      return cudf::data_type{cudf::type_id::INT32};
  }
}

}  // namespace cudf::io::parquet::detail
