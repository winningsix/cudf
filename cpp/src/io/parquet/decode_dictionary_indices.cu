/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file decode_dictionary_indices.cu
 * @brief Kernel to decode dictionary indices directly without value lookup.
 *
 * This kernel outputs INT32 dictionary indices instead of decoded values,
 * enabling dictionary-encoded column output from Parquet reader.
 */

#include "page_data.cuh"
#include "page_decode.cuh"
#include "parquet_gpu.hpp"
#include "rle_stream.cuh"

#include <cudf/detail/utilities/cuda.cuh>

namespace cudf::io::parquet::detail {

namespace {

/**
 * @brief Decode dictionary indices to output buffer without value lookup.
 *
 * Unlike the standard decode path that performs dict_base[dict_idx] lookup,
 * this function directly outputs the raw dictionary indices.
 *
 * @tparam block_size Thread block size
 * @tparam has_lists_t Whether the column has list nesting
 * @tparam copy_mode_t Copy mode (direct or indirect)
 * @tparam state_buf State buffer type
 *
 * @param s Page state
 * @param sb State buffer
 * @param start Start index in value buffer
 * @param end End index in value buffer
 * @param t Thread index
 */
template <int block_size, bool has_lists_t, copy_mode copy_mode_t, typename state_buf>
__device__ void decode_dictionary_indices_impl(
  page_state_s* s, state_buf* const sb, int start, int end, int t)
{
  constexpr int num_warps      = block_size / cudf::detail::warp_size;
  constexpr int max_batch_size = num_warps * cudf::detail::warp_size;

  // nesting level that is storing actual leaf values
  int const leaf_level_index = s->col.max_nesting_depth - 1;
  auto const data_out        = s->nesting_info[leaf_level_index].data_out;

  int const skipped_leaf_values = s->page.skipped_leaf_values;

  // decode values - output dictionary indices directly
  int thread_pos = start + t;
  while (thread_pos < end) {
    // Index from value buffer (doesn't include nulls) to final array (has gaps for nulls)
    int const dst_pos = [&]() {
      if constexpr (copy_mode_t == copy_mode::DIRECT) {
        return thread_pos - s->first_row;
      } else {
        int dst_pos = sb->nz_idx[rolling_index<state_buf::nz_buf_size>(thread_pos)];
        if constexpr (!has_lists_t) { dst_pos -= s->first_row; }
        return dst_pos;
      }
    }();

    // dst_pos may be negative (values before first_row) for non-lists.
    if (dst_pos >= 0) {
      // src_pos represents the logical row position we want to read from.
      int const src_pos = [&]() {
        if constexpr (has_lists_t) { return thread_pos + skipped_leaf_values; }
        return thread_pos;
      }();

      // Read the dictionary index from the buffer
      uint32_t const dict_idx = sb->dict_idx[rolling_index<state_buf::dict_buf_size>(src_pos)];

      // Output dictionary index directly (NOT the looked-up value)
      // Cast data_out to int32_t* since dictionary indices are INT32
      auto* const dst = reinterpret_cast<int32_t*>(data_out) + dst_pos;
      *dst            = static_cast<int32_t>(dict_idx);
    }

    thread_pos += max_batch_size;
  }
}

}  // anonymous namespace

// Note: The actual kernel instantiation would be done in a separate compilation unit
// or integrated into the existing decode_fixed.cu with appropriate flags.
//
// For now, this file provides the core implementation that can be called from
// the main decode kernel when dictionary output mode is enabled.

/**
 * @brief Host function to check if a column should output dictionary indices.
 *
 * This is called during reader setup to determine if a column should be
 * output as DICTIONARY32 type.
 *
 * @param col_name Column name
 * @param dictionary_output_columns List of columns to output as dictionary
 * @return true if the column should output dictionary indices
 */
bool should_output_dictionary_indices(
  std::string const& col_name,
  std::optional<std::vector<std::string>> const& dictionary_output_columns)
{
  if (!dictionary_output_columns.has_value()) { return false; }

  auto const& cols = dictionary_output_columns.value();
  return std::find(cols.begin(), cols.end(), col_name) != cols.end();
}

}  // namespace cudf::io::parquet::detail
