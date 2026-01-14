/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file dictionary_filter_test.cpp
 * @brief Unit tests for dictionary filter operations.
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>

#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/dictionary/filter.hpp>
#include <cudf/scalar/scalar.hpp>

#include <vector>

namespace cudf::dictionary::test {

/**
 * @brief Test fixture for dictionary filter tests.
 */
class DictionaryFilterTest : public cudf::test::BaseFixture {
 protected:
  /**
   * @brief Create a dictionary column from values.
   */
  template <typename T>
  std::unique_ptr<cudf::column> make_dict_column(std::vector<T> const& values)
  {
    cudf::test::fixed_width_column_wrapper<T> col(values.begin(), values.end());
    return cudf::dictionary::encode(col);
  }

  /**
   * @brief Create a dictionary column from string values.
   */
  std::unique_ptr<cudf::column> make_dict_string_column(
    std::vector<std::string> const& values)
  {
    cudf::test::strings_column_wrapper col(values.begin(), values.end());
    return cudf::dictionary::encode(col);
  }
};

/**
 * @brief Test should_use_dictionary_filter heuristic.
 */
TEST_F(DictionaryFilterTest, ShouldUseDictionaryFilter)
{
  // Few rows - don't use dictionary filter
  EXPECT_FALSE(cudf::dictionary::should_use_dictionary_filter(10, 100));

  // Keys == rows - no benefit
  EXPECT_FALSE(cudf::dictionary::should_use_dictionary_filter(1000, 1000));

  // Keys > rows - no benefit
  EXPECT_FALSE(cudf::dictionary::should_use_dictionary_filter(2000, 1000));

  // Keys << rows - use dictionary filter
  EXPECT_TRUE(cudf::dictionary::should_use_dictionary_filter(100, 1000000));
  EXPECT_TRUE(cudf::dictionary::should_use_dictionary_filter(2555, 600000000));

  // With selectivity hint
  EXPECT_TRUE(cudf::dictionary::should_use_dictionary_filter(1000, 100000, 0.05));
}

/**
 * @brief Test simple less-than filter on INT32.
 */
TEST_F(DictionaryFilterTest, LessThanFilterInt32)
{
  // Create dictionary column: values [1, 5, 3, 5, 1, 3, 1]
  // Keys will be [1, 3, 5], indices [0, 2, 1, 2, 0, 1, 0]
  auto dict_col = make_dict_column<int32_t>({1, 5, 3, 5, 1, 3, 1});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  // Filter: value < 4
  // Keys < 4: [true, true, false] (1 < 4, 3 < 4, 5 >= 4)
  // Expected result: [true, false, true, false, true, true, true]
  auto scalar_value = cudf::numeric_scalar<int32_t>(4);
  auto result = cudf::dictionary::filter_dictionary_column(
    dict_view, cudf::ast::ast_operator::LESS, scalar_value);

  // Verify result
  cudf::test::fixed_width_column_wrapper<bool> expected({true, false, true, false, true, true, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

/**
 * @brief Test greater-than filter on INT32.
 */
TEST_F(DictionaryFilterTest, GreaterThanFilterInt32)
{
  auto dict_col = make_dict_column<int32_t>({1, 5, 3, 5, 1, 3, 1});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  // Filter: value > 2
  auto scalar_value = cudf::numeric_scalar<int32_t>(2);
  auto result = cudf::dictionary::filter_dictionary_column(
    dict_view, cudf::ast::ast_operator::GREATER, scalar_value);

  // Expected: [false, true, true, true, false, true, false]
  cudf::test::fixed_width_column_wrapper<bool> expected({false, true, true, true, false, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

/**
 * @brief Test equality filter on INT32.
 */
TEST_F(DictionaryFilterTest, EqualFilterInt32)
{
  auto dict_col = make_dict_column<int32_t>({1, 5, 3, 5, 1, 3, 1});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  // Filter: value == 5
  auto scalar_value = cudf::numeric_scalar<int32_t>(5);
  auto result = cudf::dictionary::filter_dictionary_column(
    dict_view, cudf::ast::ast_operator::EQUAL, scalar_value);

  // Expected: [false, true, false, true, false, false, false]
  cudf::test::fixed_width_column_wrapper<bool> expected({false, true, false, true, false, false, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

/**
 * @brief Test filter on INT64 (timestamp-like).
 */
TEST_F(DictionaryFilterTest, LessThanFilterInt64)
{
  // Simulate date values (days since epoch)
  auto dict_col = make_dict_column<int64_t>({8035, 8040, 8035, 8050, 8040, 8060});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  // Filter: value < 8045
  auto scalar_value = cudf::numeric_scalar<int64_t>(8045);
  auto result = cudf::dictionary::filter_dictionary_column(
    dict_view, cudf::ast::ast_operator::LESS, scalar_value);

  // Keys [8035, 8040, 8050, 8060] < 8045 = [true, true, false, false]
  // Indices [0, 1, 0, 2, 1, 3] -> [true, true, true, false, true, false]
  cudf::test::fixed_width_column_wrapper<bool> expected({true, true, true, false, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

/**
 * @brief Test filter on FLOAT64.
 */
TEST_F(DictionaryFilterTest, LessThanFilterFloat64)
{
  auto dict_col = make_dict_column<double>({0.05, 0.07, 0.06, 0.07, 0.05, 0.08});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  // Filter: value <= 0.06
  auto scalar_value = cudf::numeric_scalar<double>(0.06);
  auto result = cudf::dictionary::filter_dictionary_column(
    dict_view, cudf::ast::ast_operator::LESS_EQUAL, scalar_value);

  // Expected: [true, false, true, false, true, false]
  cudf::test::fixed_width_column_wrapper<bool> expected({true, false, true, false, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

/**
 * @brief Test evaluate_filter_on_keys separately.
 */
TEST_F(DictionaryFilterTest, EvaluateFilterOnKeys)
{
  auto dict_col = make_dict_column<int32_t>({1, 5, 3, 5, 1, 3, 1});
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  // Get keys and evaluate filter
  auto keys = dict_view.keys();

  // Create AST filter: column[0] < 4
  auto col_ref = cudf::ast::column_reference(0);
  auto literal = cudf::ast::literal(cudf::numeric_scalar<int32_t>(4));
  auto filter = cudf::ast::operation(cudf::ast::ast_operator::LESS, col_ref, literal);

  auto key_mask = cudf::dictionary::evaluate_filter_on_keys(keys, filter);

  // Keys are [1, 3, 5], filter is < 4
  // Expected key_mask: [true, true, false]
  EXPECT_EQ(key_mask->size(), 3);

  // Apply to indices
  auto result = cudf::dictionary::apply_dictionary_filter(dict_view, key_mask->view());

  // Expected: [true, false, true, false, true, true, true]
  cudf::test::fixed_width_column_wrapper<bool> expected({true, false, true, false, true, true, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
}

/**
 * @brief Test TPC-H Q1 style filter: l_shipdate <= '1998-09-02'.
 */
TEST_F(DictionaryFilterTest, TPCHQ1StyleFilter)
{
  // Simulate l_shipdate column with ~2555 unique dates
  // For testing, use a smaller set
  std::vector<int32_t> dates;
  dates.reserve(1000);

  // Generate dates: 100 unique values, repeated
  int32_t base_date = 8035;  // 1992-01-01
  for (int i = 0; i < 1000; ++i) {
    dates.push_back(base_date + (i % 100));
  }

  auto dict_col = make_dict_column<int32_t>(dates);
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  // Filter: shipdate <= 8100 (roughly equivalent to date comparison)
  auto scalar_value = cudf::numeric_scalar<int32_t>(8100);
  auto result = cudf::dictionary::filter_dictionary_column(
    dict_view, cudf::ast::ast_operator::LESS_EQUAL, scalar_value);

  // Verify size
  EXPECT_EQ(result->size(), 1000);

  // Count true values (should be about 65% since 65 of 100 keys pass)
  auto result_view = result->view();
  auto true_count = thrust::count(rmm::exec_policy(cudf::get_default_stream()),
                                   result_view.data<bool>(),
                                   result_view.data<bool>() + result_view.size(),
                                   true);
  
  // Each key 0-64 passes (65 keys), each appears 10 times
  EXPECT_EQ(true_count, 660);  // 66 keys * 10 rows each (0-65 inclusive)
}

/**
 * @brief Test TPC-H Q6 style multi-condition filter.
 */
TEST_F(DictionaryFilterTest, TPCHQ6StyleFilter)
{
  // l_discount BETWEEN 0.05 AND 0.07
  std::vector<double> discounts = {0.04, 0.05, 0.06, 0.07, 0.08, 0.05, 0.06, 0.07, 0.04};
  auto dict_col = make_dict_column<double>(discounts);
  auto dict_view = cudf::dictionary_column_view(*dict_col);

  // First filter: discount >= 0.05
  auto scalar_low = cudf::numeric_scalar<double>(0.05);
  auto result_ge = cudf::dictionary::filter_dictionary_column(
    dict_view, cudf::ast::ast_operator::GREATER_EQUAL, scalar_low);

  // Expected: [false, true, true, true, true, true, true, true, false]
  cudf::test::fixed_width_column_wrapper<bool> expected_ge(
    {false, true, true, true, true, true, true, true, false});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result_ge, expected_ge);

  // Second filter: discount <= 0.07
  auto scalar_high = cudf::numeric_scalar<double>(0.07);
  auto result_le = cudf::dictionary::filter_dictionary_column(
    dict_view, cudf::ast::ast_operator::LESS_EQUAL, scalar_high);

  // Expected: [true, true, true, true, false, true, true, true, true]
  cudf::test::fixed_width_column_wrapper<bool> expected_le(
    {true, true, true, true, false, true, true, true, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result_le, expected_le);
}

/**
 * @brief Test filter performance benefit calculation.
 */
TEST_F(DictionaryFilterTest, PerformanceBenefitCalculation)
{
  // TPC-H lineitem scenario:
  // - 600M rows
  // - l_shipdate: 2555 unique keys
  // - l_returnflag: 3 unique keys
  // - l_shipmode: 7 unique keys

  // l_shipdate: 2555 keys / 600M rows = 0.000004, huge benefit
  EXPECT_TRUE(cudf::dictionary::should_use_dictionary_filter(2555, 600000000));

  // l_returnflag: 3 keys / 600M rows, huge benefit
  EXPECT_TRUE(cudf::dictionary::should_use_dictionary_filter(3, 600000000));

  // l_shipmode: 7 keys / 600M rows, huge benefit
  EXPECT_TRUE(cudf::dictionary::should_use_dictionary_filter(7, 600000000));

  // High cardinality column (not beneficial)
  // 100M unique keys / 600M rows = 16.7%
  EXPECT_FALSE(cudf::dictionary::should_use_dictionary_filter(100000000, 600000000));
}

}  // namespace cudf::dictionary::test
