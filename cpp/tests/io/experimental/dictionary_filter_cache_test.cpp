/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file dictionary_filter_cache_test.cpp
 * @brief Unit tests for Dictionary Filter Cache functionality
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/type_lists.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <src/io/parquet/experimental/dictionary_filter_cache.hpp>

#include <algorithm>
#include <numeric>
#include <vector>

namespace {

using namespace cudf::io::parquet::experimental::detail;

class DictionaryFilterCacheTest : public cudf::test::BaseFixture {
 protected:
  rmm::cuda_stream_view stream() { return cudf::get_default_stream(); }
  rmm::device_async_resource_ref mr() { return cudf::get_current_device_resource_ref(); }
};

// Test basic cache construction
TEST_F(DictionaryFilterCacheTest, BasicConstruction)
{
  auto const num_entries = 100;
  auto cache             = dictionary_filter_cache(num_entries, stream(), mr());

  EXPECT_EQ(cache.num_entries(), num_entries);
  EXPECT_FALSE(cache.is_populated());
  EXPECT_NE(cache.data(), nullptr);
}

// Test empty cache
TEST_F(DictionaryFilterCacheTest, EmptyCache)
{
  auto cache = dictionary_filter_cache(0, stream(), mr());

  EXPECT_EQ(cache.num_entries(), 0);
  EXPECT_FALSE(cache.is_populated());
}

// Test should_use_dictionary_filter_cache heuristics
TEST_F(DictionaryFilterCacheTest, ShouldUseCacheHeuristics)
{
  // Small dataset - should not use cache
  EXPECT_FALSE(should_use_dictionary_filter_cache(10, 100));
  EXPECT_FALSE(should_use_dictionary_filter_cache(100, 1000));

  // Large dataset with low cardinality - should use cache
  EXPECT_TRUE(should_use_dictionary_filter_cache(100, 1000000));
  EXPECT_TRUE(should_use_dictionary_filter_cache(2555, 600000000));  // TPC-H l_shipdate scenario

  // Large dataset with high cardinality - should not use cache
  EXPECT_FALSE(should_use_dictionary_filter_cache(500000, 1000000));

  // Very large dictionary - should not use cache
  EXPECT_FALSE(should_use_dictionary_filter_cache(2000000, 100000000));

  // With selectivity hint
  EXPECT_TRUE(
    should_use_dictionary_filter_cache(1000, 100000, 0.9));  // High selectivity, more beneficial
}

// Test comparison filter cache with integers - LESS operator
TEST_F(DictionaryFilterCacheTest, ComparisonFilterLess)
{
  // Create dictionary values [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
  auto dict_values = cudf::test::fixed_width_column_wrapper<int32_t>{0, 10, 20, 30, 40, 50, 60, 70, 80, 90};

  // Filter: value < 50
  auto scalar_value = cudf::numeric_scalar<int32_t>(50);

  auto cache = build_comparison_filter_cache<int32_t>(
    dict_values, cudf::ast::ast_operator::LESS, scalar_value, stream(), mr());

  EXPECT_TRUE(cache->is_populated());
  EXPECT_EQ(cache->num_entries(), 10);

  // Apply cache to indices [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto result  = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  // Expected: first 5 (0-40) pass, last 5 (50-90) fail
  auto expected = cudf::test::fixed_width_column_wrapper<bool>{true, true, true, true, true, false, false, false, false, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

// Test comparison filter cache with LESS_EQUAL operator
TEST_F(DictionaryFilterCacheTest, ComparisonFilterLessEqual)
{
  auto dict_values = cudf::test::fixed_width_column_wrapper<int32_t>{0, 10, 20, 30, 40, 50, 60, 70, 80, 90};
  auto scalar_value = cudf::numeric_scalar<int32_t>(50);

  auto cache = build_comparison_filter_cache<int32_t>(
    dict_values, cudf::ast::ast_operator::LESS_EQUAL, scalar_value, stream(), mr());

  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto result  = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  // Expected: first 6 (0-50) pass, last 4 (60-90) fail
  auto expected = cudf::test::fixed_width_column_wrapper<bool>{true, true, true, true, true, true, false, false, false, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

// Test comparison filter cache with GREATER operator
TEST_F(DictionaryFilterCacheTest, ComparisonFilterGreater)
{
  auto dict_values = cudf::test::fixed_width_column_wrapper<int32_t>{0, 10, 20, 30, 40, 50, 60, 70, 80, 90};
  auto scalar_value = cudf::numeric_scalar<int32_t>(50);

  auto cache = build_comparison_filter_cache<int32_t>(
    dict_values, cudf::ast::ast_operator::GREATER, scalar_value, stream(), mr());

  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto result  = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  // Expected: first 6 (0-50) fail, last 4 (60-90) pass
  auto expected = cudf::test::fixed_width_column_wrapper<bool>{false, false, false, false, false, false, true, true, true, true};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

// Test comparison filter cache with EQUAL operator
TEST_F(DictionaryFilterCacheTest, ComparisonFilterEqual)
{
  auto dict_values = cudf::test::fixed_width_column_wrapper<int32_t>{0, 10, 20, 30, 40, 50, 60, 70, 80, 90};
  auto scalar_value = cudf::numeric_scalar<int32_t>(50);

  auto cache = build_comparison_filter_cache<int32_t>(
    dict_values, cudf::ast::ast_operator::EQUAL, scalar_value, stream(), mr());

  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto result  = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  // Expected: only index 5 (value 50) passes
  auto expected = cudf::test::fixed_width_column_wrapper<bool>{false, false, false, false, false, true, false, false, false, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

// Test comparison filter cache with NOT_EQUAL operator
TEST_F(DictionaryFilterCacheTest, ComparisonFilterNotEqual)
{
  auto dict_values = cudf::test::fixed_width_column_wrapper<int32_t>{0, 10, 20, 30, 40, 50, 60, 70, 80, 90};
  auto scalar_value = cudf::numeric_scalar<int32_t>(50);

  auto cache = build_comparison_filter_cache<int32_t>(
    dict_values, cudf::ast::ast_operator::NOT_EQUAL, scalar_value, stream(), mr());

  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  auto result  = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  // Expected: all except index 5 (value 50) pass
  auto expected = cudf::test::fixed_width_column_wrapper<bool>{true, true, true, true, true, false, true, true, true, true};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

// Test with repeated dictionary indices (simulating real-world data)
TEST_F(DictionaryFilterCacheTest, RepeatedIndices)
{
  // Small dictionary with 5 values
  auto dict_values = cudf::test::fixed_width_column_wrapper<int32_t>{10, 20, 30, 40, 50};
  auto scalar_value = cudf::numeric_scalar<int32_t>(25);

  auto cache = build_comparison_filter_cache<int32_t>(
    dict_values, cudf::ast::ast_operator::LESS, scalar_value, stream(), mr());

  // Indices that repeat dictionary values (simulating 20 rows with only 5 distinct values)
  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>{
    0, 1, 2, 3, 4,  // First occurrence of each value
    0, 0, 1, 1, 2,  // Repeated indices
    3, 3, 4, 4, 0,  // More repeats
    1, 2, 3, 4, 0   // Even more
  };

  auto result = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  // Values < 25: indices 0 (10), 1 (20) pass
  auto expected = cudf::test::fixed_width_column_wrapper<bool>{
    true, true, false, false, false,   // 10, 20 pass
    true, true, true, true, false,     // 10, 10, 20, 20 pass; 30 fail
    false, false, false, false, true,  // 40, 40, 50, 50 fail; 10 pass
    true, false, false, false, true    // 20 pass; 30, 40, 50 fail; 10 pass
  };
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

// Test with floating point types
TEST_F(DictionaryFilterCacheTest, FloatingPointFilter)
{
  auto dict_values = cudf::test::fixed_width_column_wrapper<double>{0.5, 1.5, 2.5, 3.5, 4.5};
  auto scalar_value = cudf::numeric_scalar<double>(2.0);

  auto cache = build_comparison_filter_cache<double>(
    dict_values, cudf::ast::ast_operator::LESS, scalar_value, stream(), mr());

  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2, 3, 4};
  auto result  = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  // 0.5 and 1.5 are < 2.0
  auto expected = cudf::test::fixed_width_column_wrapper<bool>{true, true, false, false, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

// Test with timestamp types (TPC-H l_shipdate scenario)
TEST_F(DictionaryFilterCacheTest, TimestampFilter)
{
  // Simulate dates: 1992-01-01, 1994-01-01, 1996-01-01, 1998-01-01, 2000-01-01
  // (as days since epoch)
  auto dict_values = cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, int32_t>{
    8036,   // ~1992-01-01
    8766,   // ~1994-01-01
    9497,   // ~1996-01-01
    10227,  // ~1998-01-01
    10958   // ~2000-01-01
  };

  // Filter: date < 1996-06-01 (about day 9648)
  auto scalar_value = cudf::timestamp_scalar<cudf::timestamp_D>(
    cudf::timestamp_D{cudf::duration_D{9648}}, true);

  auto cache = build_comparison_filter_cache<cudf::timestamp_D>(
    dict_values, cudf::ast::ast_operator::LESS, scalar_value, stream(), mr());

  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>{0, 1, 2, 3, 4};
  auto result  = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  // 1992, 1994, 1996 dates pass (< mid-1996)
  auto expected = cudf::test::fixed_width_column_wrapper<bool>{true, true, true, false, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

// Test large dictionary (performance test)
TEST_F(DictionaryFilterCacheTest, LargeDictionary)
{
  // Create a dictionary with 10000 values
  std::vector<int32_t> dict_data(10000);
  std::iota(dict_data.begin(), dict_data.end(), 0);
  auto dict_values = cudf::test::fixed_width_column_wrapper<int32_t>(dict_data.begin(), dict_data.end());

  // Filter: value < 5000
  auto scalar_value = cudf::numeric_scalar<int32_t>(5000);

  auto cache = build_comparison_filter_cache<int32_t>(
    dict_values, cudf::ast::ast_operator::LESS, scalar_value, stream(), mr());

  EXPECT_TRUE(cache->is_populated());
  EXPECT_EQ(cache->num_entries(), 10000);

  // Create indices that use the full dictionary range
  std::vector<cudf::size_type> indices_data(10000);
  std::iota(indices_data.begin(), indices_data.end(), 0);
  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>(indices_data.begin(), indices_data.end());

  auto result = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  // First 5000 should pass, rest should fail
  std::vector<bool> expected_data(10000);
  std::fill(expected_data.begin(), expected_data.begin() + 5000, true);
  std::fill(expected_data.begin() + 5000, expected_data.end(), false);
  auto expected = cudf::test::fixed_width_column_wrapper<bool>(expected_data.begin(), expected_data.end());

  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

// Test empty dictionary values
TEST_F(DictionaryFilterCacheTest, EmptyDictionaryValues)
{
  auto dict_values = cudf::test::fixed_width_column_wrapper<int32_t>{};
  auto scalar_value = cudf::numeric_scalar<int32_t>(50);

  auto cache = build_comparison_filter_cache<int32_t>(
    dict_values, cudf::ast::ast_operator::LESS, scalar_value, stream(), mr());

  EXPECT_TRUE(cache->is_populated());
  EXPECT_EQ(cache->num_entries(), 0);
}

// Test TPC-H Q1 scenario: l_shipdate <= date '1998-09-02'
// With dictionary-encoded dates, most values pass (low selectivity ~95%)
TEST_F(DictionaryFilterCacheTest, TPCHQ1Scenario)
{
  // Simulate l_shipdate dictionary with ~2555 distinct dates from 1992-01-01 to 1998-12-31
  // For this test, use 100 representative dates
  std::vector<int32_t> dates;
  for (int i = 0; i < 100; ++i) {
    dates.push_back(8036 + i * 25);  // Spread across ~7 years
  }
  auto dict_values = cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, int32_t>(dates.begin(), dates.end());

  // Q1 filter: l_shipdate <= '1998-09-02' (approximately day 10471)
  auto scalar_value = cudf::timestamp_scalar<cudf::timestamp_D>(
    cudf::timestamp_D{cudf::duration_D{10471}}, true);

  auto cache = build_comparison_filter_cache<cudf::timestamp_D>(
    dict_values, cudf::ast::ast_operator::LESS_EQUAL, scalar_value, stream(), mr());

  // Count how many dictionary values pass
  // In real TPC-H, ~95% of dates pass this filter
  // In our test data: dates from 8036 to 8036 + 99*25 = 10511
  // Values <= 10471 pass

  std::vector<cudf::size_type> all_indices(100);
  std::iota(all_indices.begin(), all_indices.end(), 0);
  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>(all_indices.begin(), all_indices.end());

  auto result = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  // Verify result is not empty and has correct size
  EXPECT_EQ(result->size(), 100);
}

// Test TPC-H Q6 scenario: l_shipdate >= '1994-01-01' AND l_shipdate < '1995-01-01'
// Higher selectivity ~2-5% (most values filtered out)
TEST_F(DictionaryFilterCacheTest, TPCHQ6ScenarioRange)
{
  // For Q6, we need to simulate a range filter
  // This tests just one side of the range
  std::vector<int32_t> dates;
  for (int i = 0; i < 100; ++i) {
    dates.push_back(8036 + i * 25);  // Dates from 1992 to ~1998
  }
  auto dict_values = cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, int32_t>(dates.begin(), dates.end());

  // Filter: l_shipdate >= '1994-01-01' (day ~8766)
  auto scalar_value = cudf::timestamp_scalar<cudf::timestamp_D>(
    cudf::timestamp_D{cudf::duration_D{8766}}, true);

  auto cache = build_comparison_filter_cache<cudf::timestamp_D>(
    dict_values, cudf::ast::ast_operator::GREATER_EQUAL, scalar_value, stream(), mr());

  std::vector<cudf::size_type> all_indices(100);
  std::iota(all_indices.begin(), all_indices.end(), 0);
  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>(all_indices.begin(), all_indices.end());

  auto result = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  EXPECT_EQ(result->size(), 100);
}

// ============================================================================
// TPC-H Q1 Complete Scenario
// Query: SELECT ... FROM lineitem WHERE l_shipdate <= date '1998-09-02'
// Characteristics: Low selectivity (~95% rows pass), date filter
// ============================================================================
TEST_F(DictionaryFilterCacheTest, TPCHQ1Complete)
{
  // Simulate realistic l_shipdate dictionary: 2555 distinct dates (7 years)
  // Range: 1992-01-01 (day 8036) to 1998-12-31 (day 10591)
  std::vector<int32_t> dates;
  for (int32_t day = 8036; day <= 10591; ++day) {
    dates.push_back(day);
  }
  auto dict_values = cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, int32_t>(
    dates.begin(), dates.end());

  // Q1 filter: l_shipdate <= '1998-09-02' (day 10471)
  auto scalar_value = cudf::timestamp_scalar<cudf::timestamp_D>(
    cudf::timestamp_D{cudf::duration_D{10471}}, true);

  auto cache = build_comparison_filter_cache<cudf::timestamp_D>(
    dict_values, cudf::ast::ast_operator::LESS_EQUAL, scalar_value, stream(), mr());

  EXPECT_TRUE(cache->is_populated());
  EXPECT_EQ(cache->num_entries(), static_cast<cudf::size_type>(dates.size()));

  // Simulate many rows (100K) with random dictionary indices
  std::vector<cudf::size_type> row_indices(100000);
  srand(42);
  for (auto& idx : row_indices) {
    idx = rand() % dates.size();
  }
  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
    row_indices.begin(), row_indices.end());

  auto result = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  EXPECT_EQ(result->size(), 100000);

  // Verify approximately 95% of rows pass (dates <= 1998-09-02)
  // Expected: (10471 - 8036 + 1) / (10591 - 8036 + 1) ≈ 95.3%
  auto result_host = cudf::test::to_host<bool>(*result);
  auto pass_count  = std::count(result_host.first.begin(), result_host.first.end(), true);
  double pass_rate = static_cast<double>(pass_count) / result->size();

  // Allow some variance due to random distribution
  EXPECT_GT(pass_rate, 0.90);  // At least 90%
  EXPECT_LT(pass_rate, 0.99);  // At most 99%
}

// ============================================================================
// TPC-H Q6 Complete Scenario
// Query: SELECT ... FROM lineitem WHERE
//   l_shipdate >= date '1994-01-01' AND l_shipdate < date '1995-01-01'
//   AND l_discount BETWEEN 0.05 AND 0.07
//   AND l_quantity < 24
// Characteristics: High selectivity (~2-5% rows pass), multiple filters
// ============================================================================
TEST_F(DictionaryFilterCacheTest, TPCHQ6CompleteShipdate)
{
  // Test l_shipdate filter: >= '1994-01-01' AND < '1995-01-01'
  // This tests one cache for each comparison

  std::vector<int32_t> dates;
  for (int32_t day = 8036; day <= 10591; ++day) {
    dates.push_back(day);
  }
  auto dict_values = cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, int32_t>(
    dates.begin(), dates.end());

  // Filter 1: l_shipdate >= '1994-01-01' (day 8766)
  auto scalar_gte = cudf::timestamp_scalar<cudf::timestamp_D>(
    cudf::timestamp_D{cudf::duration_D{8766}}, true);
  auto cache_gte  = build_comparison_filter_cache<cudf::timestamp_D>(
    dict_values, cudf::ast::ast_operator::GREATER_EQUAL, scalar_gte, stream(), mr());

  // Filter 2: l_shipdate < '1995-01-01' (day 9131)
  auto scalar_lt = cudf::timestamp_scalar<cudf::timestamp_D>(
    cudf::timestamp_D{cudf::duration_D{9131}}, true);
  auto cache_lt  = build_comparison_filter_cache<cudf::timestamp_D>(
    dict_values, cudf::ast::ast_operator::LESS, scalar_lt, stream(), mr());

  // Test with simulated row data
  std::vector<cudf::size_type> row_indices(100000);
  srand(123);
  for (auto& idx : row_indices) {
    idx = rand() % dates.size();
  }
  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
    row_indices.begin(), row_indices.end());

  auto result_gte = apply_dictionary_filter_cache(indices, *cache_gte, stream(), mr());
  auto result_lt  = apply_dictionary_filter_cache(indices, *cache_lt, stream(), mr());

  // Expected selectivity for date range: (9131 - 8766) / (10591 - 8036) ≈ 14.3%
  auto host_gte = cudf::test::to_host<bool>(*result_gte);
  auto host_lt  = cudf::test::to_host<bool>(*result_lt);

  // Count rows passing both filters
  int combined_pass = 0;
  for (size_t i = 0; i < row_indices.size(); ++i) {
    if (host_gte.first[i] && host_lt.first[i]) {
      combined_pass++;
    }
  }
  double combined_rate = static_cast<double>(combined_pass) / row_indices.size();

  // Combined rate should be around 14%
  EXPECT_GT(combined_rate, 0.10);
  EXPECT_LT(combined_rate, 0.20);
}

// Test l_discount filter (very low cardinality: ~11 values)
TEST_F(DictionaryFilterCacheTest, TPCHQ6Discount)
{
  // l_discount typically has values 0.00 to 0.10 (11 distinct values)
  auto dict_values = cudf::test::fixed_width_column_wrapper<double>{
    0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10};

  // Filter: l_discount >= 0.05
  auto scalar_gte = cudf::numeric_scalar<double>(0.05);
  auto cache_gte  = build_comparison_filter_cache<double>(
    dict_values, cudf::ast::ast_operator::GREATER_EQUAL, scalar_gte, stream(), mr());

  // Filter: l_discount <= 0.07
  auto scalar_lte = cudf::numeric_scalar<double>(0.07);
  auto cache_lte  = build_comparison_filter_cache<double>(
    dict_values, cudf::ast::ast_operator::LESS_EQUAL, scalar_lte, stream(), mr());

  // Test with simulated row data (1M rows with 11 distinct values)
  std::vector<cudf::size_type> row_indices(1000000);
  srand(456);
  for (auto& idx : row_indices) {
    idx = rand() % 11;  // 11 distinct values
  }
  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
    row_indices.begin(), row_indices.end());

  auto result_gte = apply_dictionary_filter_cache(indices, *cache_gte, stream(), mr());
  auto result_lte = apply_dictionary_filter_cache(indices, *cache_lte, stream(), mr());

  auto host_gte = cudf::test::to_host<bool>(*result_gte);
  auto host_lte = cudf::test::to_host<bool>(*result_lte);

  // Count rows passing both filters (0.05, 0.06, 0.07 = indices 5,6,7)
  int combined_pass = 0;
  for (size_t i = 0; i < row_indices.size(); ++i) {
    if (host_gte.first[i] && host_lte.first[i]) {
      combined_pass++;
    }
  }
  double combined_rate = static_cast<double>(combined_pass) / row_indices.size();

  // Expected: 3/11 ≈ 27%
  EXPECT_GT(combined_rate, 0.20);
  EXPECT_LT(combined_rate, 0.35);
}

// Test l_quantity filter (low cardinality: ~50 values)
TEST_F(DictionaryFilterCacheTest, TPCHQ6Quantity)
{
  // l_quantity typically has values 1 to 50
  std::vector<int32_t> quantities;
  for (int32_t q = 1; q <= 50; ++q) {
    quantities.push_back(q);
  }
  auto dict_values = cudf::test::fixed_width_column_wrapper<int32_t>(
    quantities.begin(), quantities.end());

  // Filter: l_quantity < 24
  auto scalar_value = cudf::numeric_scalar<int32_t>(24);
  auto cache        = build_comparison_filter_cache<int32_t>(
    dict_values, cudf::ast::ast_operator::LESS, scalar_value, stream(), mr());

  // Test with simulated row data
  std::vector<cudf::size_type> row_indices(100000);
  srand(789);
  for (auto& idx : row_indices) {
    idx = rand() % 50;  // 50 distinct values
  }
  auto indices = cudf::test::fixed_width_column_wrapper<cudf::size_type>(
    row_indices.begin(), row_indices.end());

  auto result = apply_dictionary_filter_cache(indices, *cache, stream(), mr());

  auto host = cudf::test::to_host<bool>(*result);
  auto pass_count =
    std::count(host.first.begin(), host.first.end(), true);
  double pass_rate = static_cast<double>(pass_count) / row_indices.size();

  // Expected: 23/50 = 46%
  EXPECT_GT(pass_rate, 0.40);
  EXPECT_LT(pass_rate, 0.52);
}

// ============================================================================
// Performance/Scalability Test
// Simulates real-world cardinality ratios
// ============================================================================
TEST_F(DictionaryFilterCacheTest, RealWorldCardinality)
{
  // Simulate l_shipdate with 2555 distinct values in 600M conceptual rows
  // (We test cache building only, not 600M actual rows)

  std::vector<int32_t> dates;
  for (int32_t day = 8036; day <= 10591; ++day) {
    dates.push_back(day);
  }
  auto dict_values = cudf::test::fixed_width_column_wrapper<cudf::timestamp_D, int32_t>(
    dates.begin(), dates.end());

  // Verify cache can be built efficiently
  auto scalar_value = cudf::timestamp_scalar<cudf::timestamp_D>(
    cudf::timestamp_D{cudf::duration_D{10471}}, true);

  // Time the cache building (should be fast: ~2555 kernel invocations)
  auto start = std::chrono::high_resolution_clock::now();

  auto cache = build_comparison_filter_cache<cudf::timestamp_D>(
    dict_values, cudf::ast::ast_operator::LESS_EQUAL, scalar_value, stream(), mr());

  // Sync and measure time
  stream().synchronize();
  auto end = std::chrono::high_resolution_clock::now();

  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  // Cache building for 2555 values should complete in < 10ms
  EXPECT_LT(duration.count(), 10000);  // 10ms

  // Verify cache is populated correctly
  EXPECT_TRUE(cache->is_populated());
  EXPECT_EQ(cache->num_entries(), static_cast<cudf::size_type>(dates.size()));
}

}  // namespace

CUDF_TEST_PROGRAM_MAIN()
