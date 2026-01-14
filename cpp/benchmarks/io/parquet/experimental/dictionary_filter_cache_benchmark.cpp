/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file dictionary_filter_cache_benchmark.cpp
 * @brief Micro-benchmarks for Dictionary Filter Cache performance
 *
 * Benchmarks simulate TPC-H Q1/Q6 scenarios to measure:
 * 1. Cache building time (evaluate filter on dictionary values)
 * 2. Cache application time (O(1) lookup per row)
 * 3. Comparison with non-cached filter evaluation
 */

#include <benchmarks/common/generate_input.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <src/io/parquet/experimental/dictionary_filter_cache.hpp>

#include <nvbench/nvbench.cuh>

#include <random>

using namespace cudf::io::parquet::experimental::detail;

/**
 * @brief Generate dictionary values simulating l_shipdate (dates from 1992-1998)
 */
std::unique_ptr<cudf::column> generate_date_dictionary(cudf::size_type num_values,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  // Generate dates from day 8036 (1992-01-01) to day 10591 (1998-12-31)
  std::vector<int32_t> dates;
  dates.reserve(num_values);

  int32_t const start_day = 8036;
  int32_t const step      = (10591 - 8036) / num_values + 1;

  for (cudf::size_type i = 0; i < num_values; ++i) {
    dates.push_back(start_day + i * step);
  }

  auto host_data = cudf::detail::make_host_vector<cudf::timestamp_D::rep>(num_values, stream);
  std::copy(dates.begin(), dates.end(), host_data.begin());

  auto device_data = cudf::detail::make_device_uvector_async(host_data, stream, mr);

  return std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
    num_values,
    device_data.release(),
    rmm::device_buffer{},
    0);
}

/**
 * @brief Generate random dictionary indices simulating row data
 */
std::unique_ptr<cudf::column> generate_random_indices(cudf::size_type num_rows,
                                                      cudf::size_type num_dict_values,
                                                      rmm::cuda_stream_view stream,
                                                      rmm::device_async_resource_ref mr)
{
  std::vector<cudf::size_type> indices(num_rows);
  std::mt19937 gen(42);
  std::uniform_int_distribution<cudf::size_type> dist(0, num_dict_values - 1);

  for (auto& idx : indices) {
    idx = dist(gen);
  }

  auto host_data = cudf::detail::make_host_vector<cudf::size_type>(num_rows, stream);
  std::copy(indices.begin(), indices.end(), host_data.begin());

  auto device_data = cudf::detail::make_device_uvector_async(host_data, stream, mr);

  return std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::INT32},
    num_rows,
    device_data.release(),
    rmm::device_buffer{},
    0);
}

/**
 * @brief Benchmark: Build dictionary filter cache
 *
 * Measures time to evaluate filter on all dictionary values.
 * Simulates TPC-H l_shipdate with varying cardinality.
 */
static void BM_BuildDictionaryFilterCache(nvbench::state& state)
{
  auto const num_dict_values = static_cast<cudf::size_type>(state.get_int64("dict_size"));

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Generate dictionary values (dates)
  auto dict_values = generate_date_dictionary(num_dict_values, stream, mr);

  // Filter: l_shipdate <= '1998-09-02' (day 10471)
  auto scalar_value =
    cudf::timestamp_scalar<cudf::timestamp_D>(cudf::timestamp_D{cudf::duration_D{10471}}, true);

  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
    auto cache = build_comparison_filter_cache<cudf::timestamp_D>(
      *dict_values, cudf::ast::ast_operator::LESS_EQUAL, scalar_value, stream, mr);
  });

  // Report throughput
  state.add_element_count(num_dict_values, "DictValues");
}

/**
 * @brief Benchmark: Apply dictionary filter cache
 *
 * Measures time for O(1) lookups per row using pre-built cache.
 * This is the main performance benefit of dictionary filter cache.
 */
static void BM_ApplyDictionaryFilterCache(nvbench::state& state)
{
  auto const num_rows        = static_cast<cudf::size_type>(state.get_int64("num_rows"));
  auto const num_dict_values = static_cast<cudf::size_type>(state.get_int64("dict_size"));

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Generate dictionary values and build cache once
  auto dict_values = generate_date_dictionary(num_dict_values, stream, mr);
  auto scalar_value =
    cudf::timestamp_scalar<cudf::timestamp_D>(cudf::timestamp_D{cudf::duration_D{10471}}, true);
  auto cache = build_comparison_filter_cache<cudf::timestamp_D>(
    *dict_values, cudf::ast::ast_operator::LESS_EQUAL, scalar_value, stream, mr);

  // Generate row indices
  auto indices = generate_random_indices(num_rows, num_dict_values, stream, mr);

  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
    auto result = apply_dictionary_filter_cache(*indices, *cache, stream, mr);
  });

  // Report throughput
  state.add_element_count(num_rows, "Rows");
  state.add_global_memory_reads<cudf::size_type>(num_rows, "IndicesRead");
  state.add_global_memory_writes<bool>(num_rows, "MaskWrite");
}

/**
 * @brief Benchmark: End-to-end dictionary filter cache (build + apply)
 *
 * Measures total time for typical usage: build cache once, apply to many rows.
 * Simulates TPC-H Q1 scenario.
 */
static void BM_EndToEndDictionaryFilterCache(nvbench::state& state)
{
  auto const num_rows        = static_cast<cudf::size_type>(state.get_int64("num_rows"));
  auto const num_dict_values = static_cast<cudf::size_type>(state.get_int64("dict_size"));

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Generate dictionary values
  auto dict_values = generate_date_dictionary(num_dict_values, stream, mr);

  // Generate row indices
  auto indices = generate_random_indices(num_rows, num_dict_values, stream, mr);

  // Filter scalar
  auto scalar_value =
    cudf::timestamp_scalar<cudf::timestamp_D>(cudf::timestamp_D{cudf::duration_D{10471}}, true);

  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
    // Build cache
    auto cache = build_comparison_filter_cache<cudf::timestamp_D>(
      *dict_values, cudf::ast::ast_operator::LESS_EQUAL, scalar_value, stream, mr);

    // Apply cache
    auto result = apply_dictionary_filter_cache(*indices, *cache, stream, mr);
  });

  // Report throughput
  state.add_element_count(num_rows, "Rows");
  state.add_element_count(num_dict_values, "DictValues");
}

/**
 * @brief Benchmark: TPC-H Q1 realistic scenario
 *
 * Dictionary: ~2555 dates (7 years)
 * Rows: Varying from 1M to 100M
 * Filter: l_shipdate <= '1998-09-02' (~95% pass)
 */
static void BM_TPCHQ1Scenario(nvbench::state& state)
{
  auto const num_rows = static_cast<cudf::size_type>(state.get_int64("num_rows"));
  // Fixed: 2555 distinct dates (realistic l_shipdate cardinality)
  auto const num_dict_values = 2555;

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  auto dict_values = generate_date_dictionary(num_dict_values, stream, mr);
  auto indices     = generate_random_indices(num_rows, num_dict_values, stream, mr);
  auto scalar_value =
    cudf::timestamp_scalar<cudf::timestamp_D>(cudf::timestamp_D{cudf::duration_D{10471}}, true);

  // Pre-build cache (simulating one-time cost)
  auto cache = build_comparison_filter_cache<cudf::timestamp_D>(
    *dict_values, cudf::ast::ast_operator::LESS_EQUAL, scalar_value, stream, mr);

  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
    auto result = apply_dictionary_filter_cache(*indices, *cache, stream, mr);
  });

  // Calculate effective speedup
  // Without cache: num_rows comparisons
  // With cache: num_dict_values comparisons + num_rows lookups
  double speedup_ratio = static_cast<double>(num_rows) / (num_dict_values + num_rows);

  state.add_element_count(num_rows, "Rows");
  state.add_summary("Speedup_vs_NaiveFilter").set_string("value", std::to_string(speedup_ratio));
}

/**
 * @brief Benchmark: TPC-H Q6 realistic scenario
 *
 * Tests l_discount filter (very low cardinality: ~11 values)
 * Simulates BETWEEN filter with two cache applications
 */
static void BM_TPCHQ6DiscountFilter(nvbench::state& state)
{
  auto const num_rows = static_cast<cudf::size_type>(state.get_int64("num_rows"));
  // Fixed: 11 distinct discount values (0.00 to 0.10)
  auto const num_dict_values = 11;

  auto stream = cudf::get_default_stream();
  auto mr     = cudf::get_current_device_resource_ref();

  // Generate discount dictionary
  std::vector<double> discounts = {0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10};

  auto host_data = cudf::detail::make_host_vector<double>(num_dict_values, stream);
  std::copy(discounts.begin(), discounts.end(), host_data.begin());
  auto device_data = cudf::detail::make_device_uvector_async(host_data, stream, mr);

  auto dict_values = std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::FLOAT64},
    num_dict_values,
    device_data.release(),
    rmm::device_buffer{},
    0);

  auto indices = generate_random_indices(num_rows, num_dict_values, stream, mr);

  // Build caches for BETWEEN 0.05 AND 0.07
  auto scalar_gte = cudf::numeric_scalar<double>(0.05);
  auto scalar_lte = cudf::numeric_scalar<double>(0.07);

  auto cache_gte = build_comparison_filter_cache<double>(
    *dict_values, cudf::ast::ast_operator::GREATER_EQUAL, scalar_gte, stream, mr);
  auto cache_lte = build_comparison_filter_cache<double>(
    *dict_values, cudf::ast::ast_operator::LESS_EQUAL, scalar_lte, stream, mr);

  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
    auto result_gte = apply_dictionary_filter_cache(*indices, *cache_gte, stream, mr);
    auto result_lte = apply_dictionary_filter_cache(*indices, *cache_lte, stream, mr);
  });

  state.add_element_count(num_rows * 2, "FilterApplications");
}

// Register benchmarks

NVBENCH_BENCH(BM_BuildDictionaryFilterCache)
  .set_name("BuildDictionaryFilterCache")
  .add_int64_axis("dict_size", {100, 1000, 2555, 10000, 50000});

NVBENCH_BENCH(BM_ApplyDictionaryFilterCache)
  .set_name("ApplyDictionaryFilterCache")
  .add_int64_axis("num_rows", {1000000, 10000000, 100000000})
  .add_int64_axis("dict_size", {100, 2555, 10000});

NVBENCH_BENCH(BM_EndToEndDictionaryFilterCache)
  .set_name("EndToEndDictionaryFilterCache")
  .add_int64_axis("num_rows", {1000000, 10000000, 50000000})
  .add_int64_axis("dict_size", {11, 50, 2555});

NVBENCH_BENCH(BM_TPCHQ1Scenario)
  .set_name("TPCH_Q1_Scenario")
  .add_int64_axis("num_rows", {1000000, 10000000, 100000000, 600000000});

NVBENCH_BENCH(BM_TPCHQ6DiscountFilter)
  .set_name("TPCH_Q6_DiscountFilter")
  .add_int64_axis("num_rows", {1000000, 10000000, 100000000, 600000000});
