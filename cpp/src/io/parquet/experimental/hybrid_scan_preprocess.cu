/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "hybrid_scan_helpers.hpp"
#include "hybrid_scan_impl.hpp"
#include "io/parquet/reader_impl_preprocess_utils.cuh"
#include "io/utilities/time_utils.cuh"

#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/functional>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>

#include <numeric>
#include <algorithm>

namespace cudf::io::parquet::experimental::detail {

namespace {

using parquet::detail::chunk_page_info;
using parquet::detail::ColumnChunkDesc;
using parquet::detail::PageInfo;

/**
 * @brief Decode the dictionary page information from each column chunk
 *
 * @param chunks Host device span of column chunk descriptors, one per input column chunk
 * @param pages Host device span of empty page headers to fill in, one per input column chunk
 * @param stream CUDA stream
 */
void decode_dictionary_page_headers(cudf::detail::hostdevice_span<ColumnChunkDesc> chunks,
                                    cudf::detail::hostdevice_span<PageInfo> pages,
                                    rmm::cuda_stream_view stream)
{
  CUDF_FUNC_RANGE();

  rmm::device_uvector<chunk_page_info> chunk_page_info(chunks.size(), stream);
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   thrust::counting_iterator<cuda::std::size_t>(0),
                   thrust::counting_iterator(chunks.size()),
                   [cpi = chunk_page_info.begin(), pages = pages.device_begin()] __device__(
                     auto page_idx) { cpi[page_idx].pages = &pages[page_idx]; });

  parquet::kernel_error error_code(stream);

  parquet::detail::decode_page_headers(chunks, chunk_page_info.begin(), error_code.data(), stream);

  if (auto const error = error_code.value_sync(stream); error != 0) {
    CUDF_FAIL("Parquet header parsing failed with code(s) " +
              parquet::kernel_error::to_string(error));
  }

  // Setup dictionary page for each chunk
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   pages.device_begin(),
                   pages.device_end(),
                   [chunks = chunks.device_begin()] __device__(PageInfo const& p) {
                     if (p.flags & parquet::detail::PAGEINFO_FLAGS_DICTIONARY) {
                       chunks[p.chunk_idx].dict_page = &p;
                     }
                   });

  pages.device_to_host_async(stream);
  chunks.device_to_host_async(stream);
  stream.synchronize();
}

}  // namespace

void hybrid_scan_reader_impl::prepare_row_groups(
  read_mode mode, cudf::host_span<std::vector<size_type> const> row_group_indices)
{
  std::tie(_file_itm_data.global_skip_rows,
           _file_itm_data.global_num_rows,
           _file_itm_data.row_groups,
           _file_itm_data.num_rows_per_source,
           _file_itm_data.num_input_row_groups,
           _file_itm_data.surviving_row_groups) =
    _extended_metadata->select_row_groups(
      {}, row_group_indices, {}, {}, {}, {}, {}, {}, {}, _stream);

  CUDF_EXPECTS(
    std::cmp_less_equal(_file_itm_data.global_num_rows, std::numeric_limits<size_type>::max()),
    "READ_ALL mode does not support reading number of rows more than cudf's column size limit. "
    "For reading larger number of rows, please use chunked_parquet_reader.",
    std::overflow_error);

  // check for page indexes
  _has_page_index = std::all_of(_file_itm_data.row_groups.cbegin(),
                                _file_itm_data.row_groups.cend(),
                                [](auto const& row_group) { return row_group.has_page_index(); });

  if (_file_itm_data.global_num_rows > 0 && not _file_itm_data.row_groups.empty() &&
      not _input_columns.empty()) {
    // fills in chunk information without physically loading or decompressing
    // the associated data
    create_global_chunk_info();

    // compute schedule of input reads.
    compute_input_passes(mode);
  }

  _file_preprocessed = true;
}

bool hybrid_scan_reader_impl::setup_column_chunks(
  cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data)
{
  auto const& row_groups_info = _pass_itm_data->row_groups;
  auto& chunks                = _pass_itm_data->chunks;

  // Descriptors for all the chunks that make up the selected columns
  auto const num_input_columns = _input_columns.size();
  auto const num_chunks        = row_groups_info.size() * num_input_columns;

  // Initialize column chunk information
  size_t total_decompressed_size = 0;
  size_type chunk_count          = 0;
  for (auto const& rg : row_groups_info) {
    // generate ColumnChunkDesc objects for everything to be decoded (all input columns)
    for (size_t i = 0; i < num_input_columns; ++i) {
      auto const& col = _input_columns[i];
      // look up metadata
      auto& col_meta =
        _extended_metadata->get_column_metadata(rg.index, rg.source_index, col.schema_idx);

      if (col_meta.codec != Compression::UNCOMPRESSED) {
        total_decompressed_size += col_meta.total_uncompressed_size;
      }

      CUDF_EXPECTS(column_chunk_data[chunk_count].data() != nullptr and
                     column_chunk_data[chunk_count].size() > 0,
                   "Encountered an invalid column chunk data span");
      // Set pointer to compressed data from the device span
      chunks[chunk_count].compressed_data = column_chunk_data[chunk_count].data();

      chunk_count++;
    }
  }
  return total_decompressed_size > 0;
}

void hybrid_scan_reader_impl::setup_compressed_data(
  cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data)
{
  auto& pass = *_pass_itm_data;

  // This function should never be called if `num_rows == 0`.
  CUDF_EXPECTS(_pass_itm_data->num_rows > 0, "Number of reading rows must not be zero.");

  auto& chunks = pass.chunks;

  pass.has_compressed_data = setup_column_chunks(column_chunk_data);

  // Process dataset chunk pages into output columns
  auto const total_pages = _has_page_index ? count_page_headers_with_pgidx(chunks, _stream)
                                           : count_page_headers(chunks, _stream);
  if (total_pages <= 0) { return; }
  rmm::device_uvector<PageInfo> unsorted_pages(total_pages, _stream);

  // decoding of column/page information
  parquet::detail::decode_page_headers(pass, unsorted_pages, _has_page_index, _stream);
  CUDF_EXPECTS(pass.page_offsets.size() - 1 == static_cast<size_t>(_input_columns.size()),
               "Encountered page_offsets / num_columns mismatch");
}

std::tuple<bool,
           cudf::detail::hostdevice_vector<ColumnChunkDesc>,
           cudf::detail::hostdevice_vector<PageInfo>>
hybrid_scan_reader_impl::prepare_dictionaries(
  cudf::host_span<std::vector<size_type> const> row_group_indices,
  cudf::host_span<cudf::device_span<uint8_t const> const> dictionary_page_data,
  cudf::host_span<int const> dictionary_col_schemas,
  parquet_reader_options const& options,
  rmm::cuda_stream_view stream)
{
  // Create row group information for the input row group indices
  auto const row_groups_info = std::get<2>(_extended_metadata->select_row_groups(
    {}, row_group_indices, {}, {}, {}, {}, {}, {}, {}, _stream));

  CUDF_EXPECTS(
    row_groups_info.size() * dictionary_col_schemas.size() == dictionary_page_data.size(),
    "Dictionary page data size must match the number of row groups times the number of columns "
    "with dictionaries and an (in)equality predicate");

  // Number of column chunks
  auto const total_column_chunks = dictionary_page_data.size();

  // Boolean to check if any of the column chunnks have compressed data
  auto has_compressed_data = false;

  // Initialize column chunk descriptors
  auto chunks = cudf::detail::hostdevice_vector<cudf::io::parquet::detail::ColumnChunkDesc>(
    total_column_chunks, stream);
  auto chunk_idx = 0;

  // For all row groups
  for (auto const& rg : row_groups_info) {
    auto const& row_group = _extended_metadata->get_row_group(rg.index, rg.source_index);

    // For all columns with dictionary page and (in)equality predicate
    for (auto col_schema_idx : dictionary_col_schemas) {
      // look up metadata
      auto& col_meta =
        _extended_metadata->get_column_metadata(rg.index, rg.source_index, col_schema_idx);
      auto& schema = _extended_metadata->get_schema(
        _extended_metadata->map_schema_index(col_schema_idx, rg.source_index), rg.source_index);

      // dictionary data buffer for this column chunk
      auto& dict_page_data = dictionary_page_data[chunk_idx];

      // Check if the column chunk has compressed data
      has_compressed_data |=
        col_meta.codec != Compression::UNCOMPRESSED and col_meta.total_compressed_size > 0;

      // TODO: Use `parquet::detail::conversion_info` instead of directly computing `clock_rate`
      // when AST support for decimals is available
      auto const column_type_id =
        parquet::detail::to_type_id(schema,
                                    options.is_enabled_convert_strings_to_categories(),
                                    options.get_timestamp_type().id());
      auto const clock_rate = is_chrono(data_type{column_type_id})
                                ? to_clockrate(options.get_timestamp_type().id())
                                : int32_t{0};

      // Create a column chunk descriptor - zero/null values for all fields that are not needed
      chunks[chunk_idx] = ColumnChunkDesc(static_cast<int64_t>(dict_page_data.size()),
                                          const_cast<uint8_t*>(dict_page_data.data()),
                                          col_meta.num_values,
                                          schema.type,
                                          schema.type_length,
                                          0,  // start_row
                                          0,  // num_rows
                                          0,  // max_definition_level
                                          0,  // max_repetition_level
                                          0,  // max_nesting_depth
                                          0,  // def_level_bits
                                          0,  // rep_level_bits
                                          col_meta.codec,
                                          schema.logical_type,
                                          clock_rate,
                                          0,  // src_col_index
                                          col_schema_idx,
                                          nullptr,  // chunk_info
                                          0.0f,     // list_bytes_per_row_est
                                          false,    // strings_to_categorical
                                          rg.source_index);
      // Set the number of dictionary and data pages
      chunks[chunk_idx].num_dict_pages = static_cast<int32_t>(dict_page_data.size() > 0);
      chunks[chunk_idx].num_data_pages = 0;  // Always zero at this stage
      chunk_idx++;
    }
  }

  // Copy the column chunk descriptors to the device
  chunks.host_to_device_async(stream);

  // Create page infos for each column chunk's dictionary page
  cudf::detail::hostdevice_vector<PageInfo> pages(total_column_chunks, stream);

  // Decode dictionary page headers
  decode_dictionary_page_headers(chunks, pages, stream);

  return {has_compressed_data, std::move(chunks), std::move(pages)};
}

void hybrid_scan_reader_impl::update_row_mask(cudf::column_view const& in_row_mask,
                                              cudf::mutable_column_view& out_row_mask,
                                              cudf::size_type out_row_mask_offset,
                                              rmm::cuda_stream_view stream)
{
  CUDF_FUNC_RANGE();

  auto const total_rows = static_cast<cudf::size_type>(in_row_mask.size());

  CUDF_EXPECTS(out_row_mask_offset + total_rows <= out_row_mask.size(),
               "Input and output row mask columns must have the same number of rows");
  CUDF_EXPECTS(out_row_mask.type().id() == type_id::BOOL8,
               "Output row mask column must be a boolean column");
  CUDF_EXPECTS(in_row_mask.type().id() == type_id::BOOL8,
               "Input row mask column must be a boolean column");

  // Update output row mask such that out_row_mask[i] = true, iff in_row_mask[i] is valid and true.
  // This is inline with the masking behavior of cudf::detail::apply_boolean_mask.
  thrust::transform(rmm::exec_policy_nosync(stream),
                    thrust::counting_iterator<cudf::size_type>(0),
                    thrust::make_counting_iterator(total_rows),
                    out_row_mask.begin<bool>() + out_row_mask_offset,
                    [is_nullable = in_row_mask.nullable(),
                     in_row_mask = in_row_mask.begin<bool>(),
                     in_bitmask  = in_row_mask.null_mask()] __device__(auto row_idx) {
                      auto const is_valid = not is_nullable or bit_is_set(in_bitmask, row_idx);
                      auto const is_true  = in_row_mask[row_idx];
                      if (is_nullable) {
                        return is_valid and is_true;
                      } else {
                        return is_true;
                      }
                    });

  // Make sure the null mask of the output row mask column is all valid after the update. This is
  // to correctly assess if a payload column data page can be pruned. An invalid row in the row mask
  // column means the corresponding data page cannot be pruned.
  if (out_row_mask.nullable()) {
    cudf::set_null_mask(out_row_mask.null_mask(), 0, total_rows, true, stream);
    out_row_mask.set_null_count(0);
  }
}


namespace {

using parquet::detail::ColumnChunkDesc;
using parquet::detail::PageInfo;
using parquet::detail::decode_kernel_mask;

decode_kernel_mask cpu_kernel_mask_for_page(PageInfo const& page, ColumnChunkDesc const& chunk)
{
  if (page.flags & parquet::detail::PAGEINFO_FLAGS_DICTIONARY) {
    return decode_kernel_mask::NONE;
  }

  auto is_nested_fn = [](ColumnChunkDesc const& c) { return c.max_nesting_depth > 1; };
  auto is_list_fn = [](ColumnChunkDesc const& c) {
    return c.max_level[parquet::detail::level_type::REPETITION] > 0;
  };
  auto is_byte_array_fn = [](ColumnChunkDesc const& c) {
    return c.physical_type == parquet::Type::BYTE_ARRAY;
  };
  auto is_boolean_fn = [](ColumnChunkDesc const& c) {
    return c.physical_type == parquet::Type::BOOLEAN;
  };
  auto is_string_col_fn = [](ColumnChunkDesc const& c) {
    if (c.logical_type.has_value() &&
        c.logical_type->type == parquet::LogicalType::DECIMAL) {
      return false;
    }
    auto nba = c.physical_type == parquet::Type::BYTE_ARRAY && !c.is_strings_to_cat;
    auto flba = c.physical_type == parquet::Type::FIXED_LEN_BYTE_ARRAY;
    return nba || flba;
  };

  using Enc = parquet::Encoding;

  if (page.encoding == Enc::DELTA_BINARY_PACKED) {
    return decode_kernel_mask::DELTA_BINARY;
  } else if (page.encoding == Enc::DELTA_BYTE_ARRAY) {
    return decode_kernel_mask::DELTA_BYTE_ARRAY;
  } else if (page.encoding == Enc::DELTA_LENGTH_BYTE_ARRAY) {
    return decode_kernel_mask::DELTA_LENGTH_BA;
  } else if (is_boolean_fn(chunk)) {
    return is_list_fn(chunk)     ? decode_kernel_mask::BOOLEAN_LIST
         : is_nested_fn(chunk)   ? decode_kernel_mask::BOOLEAN_NESTED
                                 : decode_kernel_mask::BOOLEAN;
  }

  if (is_string_col_fn(chunk)) {
    if (page.encoding == Enc::PLAIN) {
      return is_list_fn(chunk)     ? decode_kernel_mask::STRING_LIST
           : is_nested_fn(chunk)   ? decode_kernel_mask::STRING_NESTED
                                   : decode_kernel_mask::STRING;
    } else if (page.encoding == Enc::PLAIN_DICTIONARY || page.encoding == Enc::RLE_DICTIONARY) {
      return is_list_fn(chunk)     ? decode_kernel_mask::STRING_DICT_LIST
           : is_nested_fn(chunk)   ? decode_kernel_mask::STRING_DICT_NESTED
                                   : decode_kernel_mask::STRING_DICT;
    } else if (page.encoding == Enc::BYTE_STREAM_SPLIT) {
      return is_list_fn(chunk)     ? decode_kernel_mask::STRING_STREAM_SPLIT_LIST
           : is_nested_fn(chunk)   ? decode_kernel_mask::STRING_STREAM_SPLIT_NESTED
                                   : decode_kernel_mask::STRING_STREAM_SPLIT;
    }
  }

  if (!is_byte_array_fn(chunk)) {
    if (page.encoding == Enc::PLAIN) {
      return is_list_fn(chunk)     ? decode_kernel_mask::FIXED_WIDTH_NO_DICT_LIST
           : is_nested_fn(chunk)   ? decode_kernel_mask::FIXED_WIDTH_NO_DICT_NESTED
                                   : decode_kernel_mask::FIXED_WIDTH_NO_DICT;
    } else if (page.encoding == Enc::PLAIN_DICTIONARY || page.encoding == Enc::RLE_DICTIONARY) {
      return is_list_fn(chunk)     ? decode_kernel_mask::FIXED_WIDTH_DICT_LIST
           : is_nested_fn(chunk)   ? decode_kernel_mask::FIXED_WIDTH_DICT_NESTED
                                   : decode_kernel_mask::FIXED_WIDTH_DICT;
    } else if (page.encoding == Enc::BYTE_STREAM_SPLIT) {
      return is_list_fn(chunk)     ? decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_LIST
           : is_nested_fn(chunk)   ? decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_NESTED
                                   : decode_kernel_mask::BYTE_STREAM_SPLIT_FIXED_WIDTH_FLAT;
    }
  }

  if (page.encoding == Enc::BYTE_STREAM_SPLIT) {
    return decode_kernel_mask::BYTE_STREAM_SPLIT;
  }

  return decode_kernel_mask::GENERAL;
}

}  // anonymous namespace

void hybrid_scan_reader_impl::setup_compressed_data_with_cpu_pages(
  cudf::host_span<cudf::device_span<uint8_t const> const> column_chunk_data,
  cudf::host_span<std::vector<cpu_page_header> const> cpu_pages)
{
  CUDF_FUNC_RANGE();

  auto& pass = *_pass_itm_data;
  pass.has_compressed_data = setup_column_chunks(column_chunk_data);

  size_t total_pages = 0;
  for (auto const& chunk_pages : cpu_pages) {
    total_pages += chunk_pages.size();
  }
  if (total_pages == 0) { return; }

  auto& chunks = pass.chunks;

  // Set page counts per chunk from CPU data
  size_t chunk_idx = 0;
  for (auto const& chunk_pages : cpu_pages) {
    int32_t dict_pg = 0, data_pg = 0;
    for (auto const& pg : chunk_pages) {
      if (pg.page_type == 2) { dict_pg++; } else { data_pg++; }
    }
    chunks[chunk_idx].num_dict_pages = dict_pg;
    chunks[chunk_idx].num_data_pages = data_pg;
    chunk_idx++;
  }

  // Build unsorted pages on CPU
  std::vector<PageInfo> unsorted(total_pages);
  size_t page_idx = 0;
  chunk_idx = 0;

  for (auto const& chunk_pages : cpu_pages) {
    auto const& chunk = chunks[chunk_idx];
    auto const* device_base = column_chunk_data[chunk_idx].data();

    for (auto const& cpg : chunk_pages) {
      auto& pi = unsorted[page_idx];
      std::memset(&pi, 0, sizeof(PageInfo));

      pi.compressed_page_size = cpg.compressed_page_size;
      pi.uncompressed_page_size = cpg.uncompressed_page_size;
      pi.num_input_values = cpg.num_values;
      pi.chunk_idx = static_cast<int32_t>(chunk_idx);
      pi.src_col_schema = chunk.src_col_schema;
      pi.encoding = static_cast<parquet::Encoding>(cpg.encoding);
      pi.definition_level_encoding =
        static_cast<parquet::Encoding>(cpg.definition_level_encoding);
      pi.repetition_level_encoding =
        static_cast<parquet::Encoding>(cpg.repetition_level_encoding);
      pi.page_data = const_cast<uint8_t*>(device_base + cpg.data_offset);

      switch (cpg.page_type) {
        case 0:  // DATA_PAGE
          pi.flags = 0;
          pi.num_rows = cpg.num_values;
          break;
        case 3:  // DATA_PAGE_V2
          pi.flags = parquet::detail::PAGEINFO_FLAGS_V2;
          pi.definition_level_encoding = parquet::Encoding::RLE;
          pi.repetition_level_encoding = parquet::Encoding::RLE;
          pi.lvl_bytes[parquet::detail::level_type::DEFINITION] = cpg.lvl_bytes_def;
          pi.lvl_bytes[parquet::detail::level_type::REPETITION] = cpg.lvl_bytes_rep;
          pi.is_compressed = cpg.is_compressed;
          pi.num_rows = cpg.num_values;
          break;
        case 2:  // DICTIONARY_PAGE
          pi.flags = parquet::detail::PAGEINFO_FLAGS_DICTIONARY;
          break;
        default:
          break;
      }

      pi.kernel_mask = cpu_kernel_mask_for_page(pi, chunk);
      page_idx++;
    }
    chunk_idx++;
  }

  // Sort pages by src_col_index (CPU stable sort, same as GPU sort_pages)
  std::vector<size_t> sort_indices(total_pages);
  std::iota(sort_indices.begin(), sort_indices.end(), 0);
  std::stable_sort(sort_indices.begin(), sort_indices.end(),
    [&](size_t a, size_t b) {
      return chunks[unsorted[a].chunk_idx].src_col_index <
             chunks[unsorted[b].chunk_idx].src_col_index;
    });

  pass.pages = cudf::detail::hostdevice_vector<PageInfo>(total_pages, _stream);
  for (size_t i = 0; i < total_pages; i++) {
    pass.pages[i] = unsorted[sort_indices[i]];
  }

  // Compute page_offsets (exclusive scan of page counts per column)
  auto const num_columns = _input_columns.size();
  std::vector<size_type> h_page_counts(num_columns + 1, 0);
  for (size_t i = 0; i < total_pages; i++) {
    auto const col_idx = chunks[pass.pages[i].chunk_idx].src_col_index;
    if (col_idx >= 0 && static_cast<size_t>(col_idx) < num_columns) {
      h_page_counts[col_idx]++;
    }
  }
  std::vector<size_type> h_page_offsets(num_columns + 1, 0);
  for (size_t i = 0; i < num_columns; i++) {
    h_page_offsets[i + 1] = h_page_offsets[i] + h_page_counts[i];
  }
  pass.page_offsets = rmm::device_uvector<size_type>(num_columns + 1, _stream);
  CUDF_CUDA_TRY(cudaMemcpyAsync(pass.page_offsets.data(),
                                  h_page_offsets.data(),
                                  (num_columns + 1) * sizeof(size_type),
                                  cudaMemcpyHostToDevice,
                                  _stream.value()));

  // Set dict_page for each chunk (device pointer into pass.pages)
  for (size_t i = 0; i < total_pages; i++) {
    auto& pg = pass.pages[i];
    if (pg.flags & parquet::detail::PAGEINFO_FLAGS_DICTIONARY) {
      chunks[pg.chunk_idx].dict_page = &pass.pages.d_begin()[i];
    }
  }

  // Async upload to device — NO synchronize needed here!
  pass.pages.host_to_device_async(_stream);
  pass.chunks.host_to_device_async(_stream);

  CUDF_EXPECTS(pass.page_offsets.size() - 1 == num_columns,
               "Encountered page_offsets / num_columns mismatch");
}

}  // namespace cudf::io::parquet::experimental::detail
