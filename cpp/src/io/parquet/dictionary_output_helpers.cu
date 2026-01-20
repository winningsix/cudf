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
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/scan.h>
#include <thrust/transform.h>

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
  // Check if there's a dictionary page - if so, assume all data pages use it
  // This is valid for most Parquet files written with dictionary encoding
  if (chunk.num_dict_pages <= 0 || chunk.dict_page == nullptr) { return false; }

  // For string columns (BYTE_ARRAY), check str_dict_index was built
  if (chunk.physical_type == Type::BYTE_ARRAY && chunk.str_dict_index == nullptr) { return false; }

  // Dictionary page exists and index is ready
  return true;
}

namespace {

/**
 * @brief Kernel to compute string offsets from dictionary page data.
 *
 * For BYTE_ARRAY type: each entry is 4-byte length + data
 * For FIXED_LEN_BYTE_ARRAY: each entry is fixed length
 */
__global__ void compute_dict_string_offsets_kernel(uint8_t const* dict_data,
                                                   int32_t dict_size,
                                                   int32_t num_entries,
                                                   int32_t type_length,
                                                   bool is_fixed_len,
                                                   int32_t* offsets)
{
  int const tid = blockIdx.x * blockDim.x + threadIdx.x;

  if (tid == 0) {
    offsets[0] = 0;
    int pos    = 0;

    for (int i = 0; i < num_entries && pos < dict_size; ++i) {
      int len = 0;
      if (is_fixed_len) {
        len = type_length;
      } else {
        // BYTE_ARRAY: 4-byte little-endian length prefix
        if (pos + 4 <= dict_size) {
          len = dict_data[pos + 0] | (dict_data[pos + 1] << 8) | (dict_data[pos + 2] << 16) |
                (dict_data[pos + 3] << 24);
          pos += 4;
        }
      }
      if (len >= 0 && pos + len <= dict_size) {
        offsets[i + 1] = offsets[i] + len;
        pos += len;
      } else {
        offsets[i + 1] = offsets[i];
      }
    }
  }
}

/**
 * @brief Kernel to copy dictionary strings to output buffer.
 */
__global__ void copy_dict_strings_kernel(uint8_t const* dict_data,
                                         int32_t dict_size,
                                         int32_t num_entries,
                                         int32_t const* offsets,
                                         char* chars_out)
{
  int const tid = blockIdx.x * blockDim.x + threadIdx.x;

  if (tid == 0) {
    int pos = 0;
    for (int i = 0; i < num_entries && pos < dict_size; ++i) {
      // Read length (4-byte little-endian)
      if (pos + 4 > dict_size) break;
      int len = dict_data[pos + 0] | (dict_data[pos + 1] << 8) | (dict_data[pos + 2] << 16) |
                (dict_data[pos + 3] << 24);
      pos += 4;

      if (len >= 0 && pos + len <= dict_size) {
        // Copy string data
        int out_pos = offsets[i];
        for (int j = 0; j < len; ++j) {
          chars_out[out_pos + j] = static_cast<char>(dict_data[pos + j]);
        }
        pos += len;
      }
    }
  }
}

/**
 * @brief Kernel to copy fixed-length dictionary strings.
 */
__global__ void copy_fixed_dict_strings_kernel(uint8_t const* dict_data,
                                               int32_t num_entries,
                                               int32_t type_length,
                                               char* chars_out)
{
  int const tid = blockIdx.x * blockDim.x + threadIdx.x;

  if (tid < num_entries) {
    int const src_pos = tid * type_length;
    int const dst_pos = tid * type_length;
    for (int j = 0; j < type_length; ++j) {
      chars_out[dst_pos + j] = static_cast<char>(dict_data[src_pos + j]);
    }
  }
}

}  // namespace

std::unique_ptr<cudf::column> extract_dictionary_keys(ColumnChunkDesc const& chunk,
                                                      cudf::data_type key_type,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr)
{
  // Verify we have a dictionary page
  if (chunk.dict_page == nullptr || chunk.dict_page->num_input_values <= 0) {
    return cudf::make_empty_column(key_type);
  }

  auto const num_entries = chunk.dict_page->num_input_values;
  auto const dict_data   = chunk.dict_page->page_data;
  auto const dict_size   = chunk.dict_page->uncompressed_page_size;

  // For STRING type, use the pre-built str_dict_index if available
  if (key_type.id() == cudf::type_id::STRING && chunk.str_dict_index != nullptr) {
    // str_dict_index is already on device and contains (ptr, len) pairs
    // We can use it to build a strings column directly

    // Allocate offsets
    auto offsets = cudf::detail::make_zeroed_device_uvector_async<int32_t>(
      num_entries + 1, stream, mr);

    // Compute total size and offsets from str_dict_index
    // str_dict_index[i].first = pointer to string, str_dict_index[i].second = length
    rmm::device_uvector<int32_t> lengths(num_entries, stream, mr);

    // Copy lengths from string_index_pair
    thrust::transform(rmm::exec_policy(stream),
                      chunk.str_dict_index,
                      chunk.str_dict_index + num_entries,
                      lengths.begin(),
                      [] __device__(string_index_pair const& sip) { return sip.second; });

    // Exclusive scan to get offsets
    thrust::exclusive_scan(
      rmm::exec_policy(stream), lengths.begin(), lengths.end(), offsets.begin(), 0);

    // Get total chars size
    int32_t total_chars = 0;
    cudaMemcpyAsync(
      &total_chars, offsets.data() + num_entries - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream.value());
    int32_t last_len = 0;
    cudaMemcpyAsync(
      &last_len, lengths.data() + num_entries - 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream.value());
    stream.synchronize();
    total_chars += last_len;

    // Set last offset
    cudaMemcpyAsync(
      offsets.data() + num_entries, &total_chars, sizeof(int32_t), cudaMemcpyHostToDevice, stream.value());

    // Allocate chars buffer
    rmm::device_uvector<char> chars(total_chars, stream, mr);

    // Copy strings using str_dict_index pointers
    auto const* str_idx = chunk.str_dict_index;
    thrust::for_each_n(
      rmm::exec_policy(stream),
      thrust::make_counting_iterator(0),
      num_entries,
      [str_idx, offsets = offsets.data(), chars = chars.data()] __device__(int i) {
        auto const& sip     = str_idx[i];
        auto const dst_pos  = offsets[i];
        auto const src      = sip.first;
        auto const len      = sip.second;
        for (int j = 0; j < len; ++j) {
          chars[dst_pos + j] = src[j];
        }
      });

    // Create strings column
    return cudf::make_strings_column(
      num_entries,
      std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::INT32}, num_entries + 1, offsets.release(), rmm::device_buffer{}, 0),
      chars.release(),
      0,
      rmm::device_buffer{});
  }

  // Fallback: return empty column for unsupported types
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
