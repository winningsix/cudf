/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file dictionary_aggregation.cu
 * @brief Implementation of dictionary-optimized aggregation operations.
 */

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/dictionary/aggregation.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <cuda/atomic>
#include <limits>

namespace cudf {
namespace dictionary {
namespace detail {

namespace {

/**
 * @brief Kernel to count rows by dictionary index.
 */
template <int block_size>
CUDF_KERNEL void count_by_dict_kernel(int32_t const* indices,
                                      bitmask_type const* null_mask,
                                      size_type* counts,
                                      size_type num_rows)
{
  auto const tid    = blockIdx.x * blockDim.x + threadIdx.x;
  auto const stride = blockDim.x * gridDim.x;

  for (size_type row = tid; row < num_rows; row += stride) {
    bool const is_valid = null_mask == nullptr || bit_is_set(null_mask, row);
    if (is_valid) {
      int32_t const dict_idx = indices[row];
      cuda::atomic_ref<size_type, cuda::thread_scope_device> count_ref{counts[dict_idx]};
      count_ref.fetch_add(1, cuda::std::memory_order_relaxed);
    }
  }
}

/**
 * @brief Kernel to sum values by dictionary index.
 */
template <typename T, int block_size>
CUDF_KERNEL void sum_by_dict_kernel(int32_t const* indices,
                                    bitmask_type const* indices_null_mask,
                                    T const* values,
                                    bitmask_type const* values_null_mask,
                                    double* sums,
                                    size_type* counts,
                                    size_type num_rows)
{
  auto const tid    = blockIdx.x * blockDim.x + threadIdx.x;
  auto const stride = blockDim.x * gridDim.x;

  for (size_type row = tid; row < num_rows; row += stride) {
    bool const idx_valid = indices_null_mask == nullptr || bit_is_set(indices_null_mask, row);
    bool const val_valid = values_null_mask == nullptr || bit_is_set(values_null_mask, row);

    if (idx_valid && val_valid) {
      int32_t const dict_idx = indices[row];
      double const value     = static_cast<double>(values[row]);

      cuda::atomic_ref<double, cuda::thread_scope_device> sum_ref{sums[dict_idx]};
      sum_ref.fetch_add(value, cuda::std::memory_order_relaxed);

      if (counts != nullptr) {
        cuda::atomic_ref<size_type, cuda::thread_scope_device> count_ref{counts[dict_idx]};
        count_ref.fetch_add(1, cuda::std::memory_order_relaxed);
      }
    }
  }
}

/**
 * @brief Kernel to find min values by dictionary index.
 */
template <typename T, int block_size>
CUDF_KERNEL void min_by_dict_kernel(int32_t const* indices,
                                    bitmask_type const* indices_null_mask,
                                    T const* values,
                                    bitmask_type const* values_null_mask,
                                    T* mins,
                                    size_type num_rows)
{
  auto const tid    = blockIdx.x * blockDim.x + threadIdx.x;
  auto const stride = blockDim.x * gridDim.x;

  for (size_type row = tid; row < num_rows; row += stride) {
    bool const idx_valid = indices_null_mask == nullptr || bit_is_set(indices_null_mask, row);
    bool const val_valid = values_null_mask == nullptr || bit_is_set(values_null_mask, row);

    if (idx_valid && val_valid) {
      int32_t const dict_idx = indices[row];
      T const value          = values[row];

      cuda::atomic_ref<T, cuda::thread_scope_device> min_ref{mins[dict_idx]};
      min_ref.fetch_min(value, cuda::std::memory_order_relaxed);
    }
  }
}

/**
 * @brief Kernel to find max values by dictionary index.
 */
template <typename T, int block_size>
CUDF_KERNEL void max_by_dict_kernel(int32_t const* indices,
                                    bitmask_type const* indices_null_mask,
                                    T const* values,
                                    bitmask_type const* values_null_mask,
                                    T* maxs,
                                    size_type num_rows)
{
  auto const tid    = blockIdx.x * blockDim.x + threadIdx.x;
  auto const stride = blockDim.x * gridDim.x;

  for (size_type row = tid; row < num_rows; row += stride) {
    bool const idx_valid = indices_null_mask == nullptr || bit_is_set(indices_null_mask, row);
    bool const val_valid = values_null_mask == nullptr || bit_is_set(values_null_mask, row);

    if (idx_valid && val_valid) {
      int32_t const dict_idx = indices[row];
      T const value          = values[row];

      cuda::atomic_ref<T, cuda::thread_scope_device> max_ref{maxs[dict_idx]};
      max_ref.fetch_max(value, cuda::std::memory_order_relaxed);
    }
  }
}

/**
 * @brief Type dispatcher for sum aggregation.
 */
struct sum_dispatcher {
  dictionary_column_view const& keys;
  column_view const& values;
  rmm::cuda_stream_view stream;
  rmm::device_async_resource_ref mr;

  template <typename T, CUDF_ENABLE_IF(cudf::is_numeric<T>())>
  std::unique_ptr<table> operator()()
  {
    auto const num_keys = keys.keys().size();
    auto const num_rows = keys.size();

    // Allocate sum and count arrays
    rmm::device_uvector<double> sums(num_keys, stream);
    rmm::device_uvector<size_type> counts(num_keys, stream);

    thrust::fill(rmm::exec_policy(stream), sums.begin(), sums.end(), 0.0);
    thrust::fill(rmm::exec_policy(stream), counts.begin(), counts.end(), 0);

    // Launch kernel
    constexpr int block_size = 256;
    auto const num_blocks    = cudf::util::div_rounding_up_safe(num_rows, block_size);

    sum_by_dict_kernel<T, block_size><<<num_blocks, block_size, 0, stream.value()>>>(
      keys.indices().data<int32_t>(),
      keys.indices().null_mask(),
      values.data<T>(),
      values.null_mask(),
      sums.data(),
      counts.data(),
      num_rows);

    // Create result columns
    auto keys_copy = std::make_unique<column>(keys.keys(), stream, mr);
    auto sums_col  = make_fixed_width_column(
      data_type{type_id::FLOAT64}, num_keys, mask_state::UNALLOCATED, stream, mr);

    CUDF_CUDA_TRY(cudaMemcpyAsync(sums_col->mutable_view().data<double>(),
                                   sums.data(),
                                   num_keys * sizeof(double),
                                   cudaMemcpyDeviceToDevice,
                                   stream.value()));

    std::vector<std::unique_ptr<column>> result_cols;
    result_cols.push_back(std::move(keys_copy));
    result_cols.push_back(std::move(sums_col));

    return std::make_unique<table>(std::move(result_cols));
  }

  template <typename T, CUDF_ENABLE_IF(!cudf::is_numeric<T>())>
  std::unique_ptr<table> operator()()
  {
    CUDF_FAIL("sum_by_dictionary only supports numeric types");
  }
};

/**
 * @brief Type dispatcher for avg aggregation.
 */
struct avg_dispatcher {
  dictionary_column_view const& keys;
  column_view const& values;
  rmm::cuda_stream_view stream;
  rmm::device_async_resource_ref mr;

  template <typename T, CUDF_ENABLE_IF(cudf::is_numeric<T>())>
  std::unique_ptr<table> operator()()
  {
    auto const num_keys = keys.keys().size();
    auto const num_rows = keys.size();

    // Allocate sum and count arrays
    rmm::device_uvector<double> sums(num_keys, stream);
    rmm::device_uvector<size_type> counts(num_keys, stream);

    thrust::fill(rmm::exec_policy(stream), sums.begin(), sums.end(), 0.0);
    thrust::fill(rmm::exec_policy(stream), counts.begin(), counts.end(), 0);

    // Launch kernel
    constexpr int block_size = 256;
    auto const num_blocks    = cudf::util::div_rounding_up_safe(num_rows, block_size);

    sum_by_dict_kernel<T, block_size><<<num_blocks, block_size, 0, stream.value()>>>(
      keys.indices().data<int32_t>(),
      keys.indices().null_mask(),
      values.data<T>(),
      values.null_mask(),
      sums.data(),
      counts.data(),
      num_rows);

    // Compute averages
    auto avgs_col = make_fixed_width_column(
      data_type{type_id::FLOAT64}, num_keys, mask_state::UNALLOCATED, stream, mr);

    auto avgs_ptr   = avgs_col->mutable_view().data<double>();
    auto sums_ptr   = sums.data();
    auto counts_ptr = counts.data();

    thrust::transform(rmm::exec_policy(stream),
                      thrust::make_counting_iterator<size_type>(0),
                      thrust::make_counting_iterator<size_type>(num_keys),
                      avgs_ptr,
                      [sums_ptr, counts_ptr] __device__(size_type idx) {
                        return counts_ptr[idx] > 0 ? sums_ptr[idx] / counts_ptr[idx] : 0.0;
                      });

    // Create result
    auto keys_copy = std::make_unique<column>(keys.keys(), stream, mr);

    std::vector<std::unique_ptr<column>> result_cols;
    result_cols.push_back(std::move(keys_copy));
    result_cols.push_back(std::move(avgs_col));

    return std::make_unique<table>(std::move(result_cols));
  }

  template <typename T, CUDF_ENABLE_IF(!cudf::is_numeric<T>())>
  std::unique_ptr<table> operator()()
  {
    CUDF_FAIL("avg_by_dictionary only supports numeric types");
  }
};

}  // namespace

std::unique_ptr<table> count_by_dictionary(dictionary_column_view const& keys,
                                            rmm::cuda_stream_view stream,
                                            rmm::device_async_resource_ref mr)
{
  auto const num_keys = keys.keys().size();
  auto const num_rows = keys.size();

  // Allocate count array
  rmm::device_uvector<size_type> counts(num_keys, stream);
  thrust::fill(rmm::exec_policy(stream), counts.begin(), counts.end(), 0);

  // Launch kernel
  constexpr int block_size = 256;
  auto const num_blocks    = cudf::util::div_rounding_up_safe(num_rows, block_size);

  count_by_dict_kernel<block_size><<<num_blocks, block_size, 0, stream.value()>>>(
    keys.indices().data<int32_t>(), keys.indices().null_mask(), counts.data(), num_rows);

  // Create result columns
  auto keys_copy = std::make_unique<column>(keys.keys(), stream, mr);
  auto counts_col =
    make_fixed_width_column(data_type{type_id::INT32}, num_keys, mask_state::UNALLOCATED, stream, mr);

  CUDF_CUDA_TRY(cudaMemcpyAsync(counts_col->mutable_view().data<size_type>(),
                                 counts.data(),
                                 num_keys * sizeof(size_type),
                                 cudaMemcpyDeviceToDevice,
                                 stream.value()));

  std::vector<std::unique_ptr<column>> result_cols;
  result_cols.push_back(std::move(keys_copy));
  result_cols.push_back(std::move(counts_col));

  return std::make_unique<table>(std::move(result_cols));
}

std::unique_ptr<table> sum_by_dictionary(dictionary_column_view const& keys,
                                          column_view const& values,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  CUDF_EXPECTS(keys.size() == values.size(), "Keys and values must have same size");
  return cudf::type_dispatcher(values.type(), sum_dispatcher{keys, values, stream, mr});
}

std::unique_ptr<table> avg_by_dictionary(dictionary_column_view const& keys,
                                          column_view const& values,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  CUDF_EXPECTS(keys.size() == values.size(), "Keys and values must have same size");
  return cudf::type_dispatcher(values.type(), avg_dispatcher{keys, values, stream, mr});
}

std::unique_ptr<table> min_by_dictionary(dictionary_column_view const& keys,
                                          column_view const& values,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  // TODO: Implement with type dispatcher and atomic min
  CUDF_FAIL("min_by_dictionary not yet implemented");
}

std::unique_ptr<table> max_by_dictionary(dictionary_column_view const& keys,
                                          column_view const& values,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  // TODO: Implement with type dispatcher and atomic max
  CUDF_FAIL("max_by_dictionary not yet implemented");
}

}  // namespace detail

// Public API
std::unique_ptr<table> count_by_dictionary(dictionary_column_view const& keys,
                                            rmm::cuda_stream_view stream,
                                            rmm::device_async_resource_ref mr)
{
  return detail::count_by_dictionary(keys, stream, mr);
}

std::unique_ptr<table> sum_by_dictionary(dictionary_column_view const& keys,
                                          column_view const& values,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  return detail::sum_by_dictionary(keys, values, stream, mr);
}

std::unique_ptr<table> avg_by_dictionary(dictionary_column_view const& keys,
                                          column_view const& values,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  return detail::avg_by_dictionary(keys, values, stream, mr);
}

std::unique_ptr<table> min_by_dictionary(dictionary_column_view const& keys,
                                          column_view const& values,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  return detail::min_by_dictionary(keys, values, stream, mr);
}

std::unique_ptr<table> max_by_dictionary(dictionary_column_view const& keys,
                                          column_view const& values,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  return detail::max_by_dictionary(keys, values, stream, mr);
}

}  // namespace dictionary
}  // namespace cudf
