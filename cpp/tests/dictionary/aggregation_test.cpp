/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file aggregation_test.cpp
 * @brief Unit tests for dictionary aggregation operations.
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>

#include <cudf/dictionary/aggregation.hpp>
#include <cudf/dictionary/encode.hpp>

#include <vector>

namespace cudf::dictionary::test {

class DictionaryAggregationTest : public cudf::test::BaseFixture {
 protected:
  template <typename T>
  std::unique_ptr<cudf::column> make_dict_column(std::vector<T> const& values)
  {
    cudf::test::fixed_width_column_wrapper<T> col(values.begin(), values.end());
    return cudf::dictionary::encode(col);
  }
};

/**
 * @brief Test count_by_dictionary.
 */
TEST_F(DictionaryAggregationTest, CountByDictionary)
{
  // Keys: [A, B, A, C, B, A, C, C] -> indices [0, 1, 0, 2, 1, 0, 2, 2]
  // Expected counts: A=3, B=2, C=3
  auto dict_col = make_dict_column<int32_t>({1, 2, 1, 3, 2, 1, 3, 3});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  auto result = cudf::dictionary::count_by_dictionary(dict_view);

  EXPECT_EQ(result->num_columns(), 2);
  EXPECT_EQ(result->num_rows(), 3);  // 3 unique keys

  // Verify counts
  auto counts_col = result->get_column(1).view();
  std::vector<int32_t> expected_counts = {3, 2, 3};  // For keys 1, 2, 3
  
  cudf::test::fixed_width_column_wrapper<int32_t> expected(
    expected_counts.begin(), expected_counts.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(counts_col, expected);
}

/**
 * @brief Test sum_by_dictionary with INT32 values.
 */
TEST_F(DictionaryAggregationTest, SumByDictionaryInt32)
{
  // Keys: [1, 2, 1, 3, 2, 1, 3, 3] -> 3 unique keys
  // Values: [10, 20, 30, 40, 50, 60, 70, 80]
  // Expected sums: key1=10+30+60=100, key2=20+50=70, key3=40+70+80=190
  auto dict_col = make_dict_column<int32_t>({1, 2, 1, 3, 2, 1, 3, 3});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  cudf::test::fixed_width_column_wrapper<int32_t> values({10, 20, 30, 40, 50, 60, 70, 80});

  auto result = cudf::dictionary::sum_by_dictionary(dict_view, values);

  EXPECT_EQ(result->num_columns(), 2);
  EXPECT_EQ(result->num_rows(), 3);

  // Verify sums (as FLOAT64)
  auto sums_col = result->get_column(1).view();
  std::vector<double> expected_sums = {100.0, 70.0, 190.0};
  
  cudf::test::fixed_width_column_wrapper<double> expected(
    expected_sums.begin(), expected_sums.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(sums_col, expected);
}

/**
 * @brief Test sum_by_dictionary with FLOAT64 values.
 */
TEST_F(DictionaryAggregationTest, SumByDictionaryFloat64)
{
  auto dict_col = make_dict_column<int32_t>({1, 2, 1, 2, 1});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  cudf::test::fixed_width_column_wrapper<double> values({1.5, 2.5, 3.5, 4.5, 5.5});

  auto result = cudf::dictionary::sum_by_dictionary(dict_view, values);

  EXPECT_EQ(result->num_rows(), 2);

  // key1 sum: 1.5 + 3.5 + 5.5 = 10.5
  // key2 sum: 2.5 + 4.5 = 7.0
  auto sums_col = result->get_column(1).view();
  cudf::test::fixed_width_column_wrapper<double> expected({10.5, 7.0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(sums_col, expected);
}

/**
 * @brief Test avg_by_dictionary.
 */
TEST_F(DictionaryAggregationTest, AvgByDictionary)
{
  auto dict_col = make_dict_column<int32_t>({1, 2, 1, 2, 1});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  cudf::test::fixed_width_column_wrapper<int32_t> values({10, 20, 30, 40, 50});

  auto result = cudf::dictionary::avg_by_dictionary(dict_view, values);

  EXPECT_EQ(result->num_rows(), 2);

  // key1 avg: (10 + 30 + 50) / 3 = 30.0
  // key2 avg: (20 + 40) / 2 = 30.0
  auto avgs_col = result->get_column(1).view();
  cudf::test::fixed_width_column_wrapper<double> expected({30.0, 30.0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(avgs_col, expected);
}

/**
 * @brief Test TPC-H Q1 style aggregation.
 */
TEST_F(DictionaryAggregationTest, TPCHQ1StyleAggregation)
{
  // Simulate l_returnflag with 3 values (A, N, R)
  // 100 rows, cycling through 3 values
  std::vector<int32_t> returnflags;
  std::vector<int64_t> quantities;
  returnflags.reserve(100);
  quantities.reserve(100);

  for (int i = 0; i < 100; ++i) {
    returnflags.push_back(i % 3);  // 0, 1, 2 cycling
    quantities.push_back(i + 1);    // 1 to 100
  }

  auto dict_col = make_dict_column<int32_t>(returnflags);
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  cudf::test::fixed_width_column_wrapper<int64_t> qty_col(quantities.begin(), quantities.end());

  // COUNT
  auto count_result = cudf::dictionary::count_by_dictionary(dict_view);
  EXPECT_EQ(count_result->num_rows(), 3);

  auto counts = count_result->get_column(1).view();
  // Each key appears 33 or 34 times (100/3)
  std::vector<int32_t> expected_counts = {34, 34, 32};  // 0->34, 1->34, 2->32
  cudf::test::fixed_width_column_wrapper<int32_t> expected_count(
    expected_counts.begin(), expected_counts.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(counts, expected_count);

  // SUM
  auto sum_result = cudf::dictionary::sum_by_dictionary(dict_view, qty_col);
  EXPECT_EQ(sum_result->num_rows(), 3);

  // Key 0: 1 + 4 + 7 + ... + 100 = sum of (3k+1) for k=0..33
  // Key 1: 2 + 5 + 8 + ... + 99 = sum of (3k+2) for k=0..32
  // Key 2: 3 + 6 + 9 + ... + 99 = sum of (3k+3) for k=0..32
  auto sums = sum_result->get_column(1).view();
  // Expected: key0=1717, key1=1683, key2=1650
  std::vector<double> expected_sums = {1717.0, 1683.0, 1650.0};
  cudf::test::fixed_width_column_wrapper<double> expected_sum(
    expected_sums.begin(), expected_sums.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(sums, expected_sum);
}

/**
 * @brief Test with single key (edge case).
 */
TEST_F(DictionaryAggregationTest, SingleKey)
{
  // All same value
  auto dict_col = make_dict_column<int32_t>({5, 5, 5, 5, 5});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  cudf::test::fixed_width_column_wrapper<int32_t> values({1, 2, 3, 4, 5});

  auto count_result = cudf::dictionary::count_by_dictionary(dict_view);
  EXPECT_EQ(count_result->num_rows(), 1);

  auto sum_result = cudf::dictionary::sum_by_dictionary(dict_view, values);
  EXPECT_EQ(sum_result->num_rows(), 1);

  // Sum should be 1+2+3+4+5 = 15
  auto sums = sum_result->get_column(1).view();
  cudf::test::fixed_width_column_wrapper<double> expected({15.0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(sums, expected);
}

}  // namespace cudf::dictionary::test
