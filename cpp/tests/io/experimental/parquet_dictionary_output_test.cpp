/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file parquet_dictionary_output_test.cpp
 * @brief Unit tests for Parquet reader dictionary output feature.
 *
 * Tests the ability to read Parquet files with dictionary-encoded columns
 * and output them as DICTIONARY32 columns instead of decoded values.
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column_view.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <string>
#include <vector>

namespace cudf::io::parquet::test {

/**
 * @brief Test fixture for Parquet dictionary output tests.
 */
class ParquetDictionaryOutputTest : public cudf::test::BaseFixture {
 protected:
  /**
   * @brief Create a test Parquet file with dictionary-encoded columns.
   *
   * @param filepath Path to write the Parquet file
   * @param strings String column data (low cardinality for dict encoding)
   * @param dates Date column data
   * @param ints Integer column data
   */
  void create_test_parquet_file(std::string const& filepath,
                                std::vector<std::string> const& strings,
                                std::vector<int32_t> const& dates,
                                std::vector<int64_t> const& ints)
  {
    // Create columns
    cudf::test::strings_column_wrapper str_col(strings.begin(), strings.end());
    cudf::test::fixed_width_column_wrapper<int32_t> date_col(dates.begin(), dates.end());
    cudf::test::fixed_width_column_wrapper<int64_t> int_col(ints.begin(), ints.end());

    // Create table
    auto table = cudf::table_view{{str_col, date_col, int_col}};

    // Write with dictionary encoding enabled
    cudf::io::table_input_metadata metadata(table);
    metadata.column_metadata[0].set_name("str_col");
    metadata.column_metadata[1].set_name("date_col");
    metadata.column_metadata[2].set_name("int_col");

    cudf::io::parquet_writer_options opts =
      cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
        .metadata(metadata)
        .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
        .build();

    cudf::io::write_parquet(opts);
  }

  /**
   * @brief Create test data simulating TPC-H lineitem columns.
   *
   * @param num_rows Number of rows to generate
   * @return Tuple of (returnflags, shipmode, shipdates)
   */
  auto create_tpch_style_data(size_t num_rows)
  {
    // l_returnflag: 3 unique values (A, N, R)
    std::vector<std::string> returnflags;
    returnflags.reserve(num_rows);
    char flags[] = {'A', 'N', 'R'};
    for (size_t i = 0; i < num_rows; ++i) {
      returnflags.push_back(std::string(1, flags[i % 3]));
    }

    // l_shipmode: 7 unique values
    std::vector<std::string> shipmodes;
    shipmodes.reserve(num_rows);
    std::vector<std::string> modes = {"AIR", "FOB", "MAIL", "RAIL", "REG AIR", "SHIP", "TRUCK"};
    for (size_t i = 0; i < num_rows; ++i) {
      shipmodes.push_back(modes[i % modes.size()]);
    }

    // l_shipdate: ~2555 unique values (7 years of dates)
    std::vector<int32_t> shipdates;
    shipdates.reserve(num_rows);
    // Days since epoch, covering 1992-01-01 to 1998-12-31
    int32_t base_date = 8035;  // 1992-01-01
    for (size_t i = 0; i < num_rows; ++i) {
      shipdates.push_back(base_date + static_cast<int32_t>(i % 2555));
    }

    return std::make_tuple(returnflags, shipmodes, shipdates);
  }
};

/**
 * @brief Test that dictionary_output_columns option is correctly parsed.
 */
TEST_F(ParquetDictionaryOutputTest, OptionsParsing)
{
  // Create reader options with dictionary output columns
  auto source = cudf::io::source_info{std::vector<uint8_t>{}};  // Empty source for testing

  auto options = cudf::io::parquet_reader_options::builder(source)
                   .dictionary_output_columns({"col1", "col2"})
                   .build();

  // Verify the option is set
  auto const& dict_cols = options.get_dictionary_output_columns();
  EXPECT_TRUE(dict_cols.has_value());
  EXPECT_EQ(dict_cols->size(), 2);
  EXPECT_EQ((*dict_cols)[0], "col1");
  EXPECT_EQ((*dict_cols)[1], "col2");
}

/**
 * @brief Test reading a file without dictionary output (baseline).
 */
TEST_F(ParquetDictionaryOutputTest, ReadWithoutDictionaryOutput)
{
  // Create test data
  std::vector<std::string> strings = {"A", "B", "A", "C", "B", "A", "C", "C"};
  std::vector<int32_t> dates       = {1, 2, 3, 1, 2, 3, 1, 2};
  std::vector<int64_t> ints        = {100, 200, 100, 300, 200, 100, 300, 300};

  // Write test file
  std::string filepath = "test_dict_output_baseline.parquet";
  create_test_parquet_file(filepath, strings, dates, ints);

  // Read without dictionary output (default behavior)
  auto source  = cudf::io::source_info{filepath};
  auto options = cudf::io::parquet_reader_options::builder(source).build();

  auto result = cudf::io::read_parquet(options);

  // Verify column types are NOT DICTIONARY32
  EXPECT_EQ(result.tbl->num_columns(), 3);
  EXPECT_EQ(result.tbl->get_column(0).type().id(), cudf::type_id::STRING);
  EXPECT_NE(result.tbl->get_column(0).type().id(), cudf::type_id::DICTIONARY32);
  EXPECT_EQ(result.tbl->get_column(1).type().id(), cudf::type_id::INT32);
  EXPECT_EQ(result.tbl->get_column(2).type().id(), cudf::type_id::INT64);

  // Cleanup
  std::remove(filepath.c_str());
}

// Note: The following test is placeholder for when dictionary output is implemented.
// Currently it will fail as the feature is not yet complete.

/**
 * @brief Test reading a file with dictionary output enabled.
 *
 * TODO: Enable this test when dictionary output feature is fully implemented.
 */
TEST_F(ParquetDictionaryOutputTest, DISABLED_ReadWithDictionaryOutput)
{
  // Create test data
  std::vector<std::string> strings = {"A", "B", "A", "C", "B", "A", "C", "C"};
  std::vector<int32_t> dates       = {1, 2, 3, 1, 2, 3, 1, 2};
  std::vector<int64_t> ints        = {100, 200, 100, 300, 200, 100, 300, 300};

  // Write test file
  std::string filepath = "test_dict_output.parquet";
  create_test_parquet_file(filepath, strings, dates, ints);

  // Read with dictionary output for string column
  auto source  = cudf::io::source_info{filepath};
  auto options = cudf::io::parquet_reader_options::builder(source)
                   .dictionary_output_columns({"str_col"})
                   .build();

  auto result = cudf::io::read_parquet(options);

  // Verify str_col is DICTIONARY32
  EXPECT_EQ(result.tbl->num_columns(), 3);
  EXPECT_EQ(result.tbl->get_column(0).type().id(), cudf::type_id::DICTIONARY32);

  // Other columns should remain unchanged
  EXPECT_EQ(result.tbl->get_column(1).type().id(), cudf::type_id::INT32);
  EXPECT_EQ(result.tbl->get_column(2).type().id(), cudf::type_id::INT64);

  // Verify dictionary column structure
  auto dict_col = cudf::dictionary_column_view(result.tbl->get_column(0));
  EXPECT_EQ(dict_col.size(), 8);
  EXPECT_EQ(dict_col.keys().size(), 3);  // 3 unique values: A, B, C

  // Cleanup
  std::remove(filepath.c_str());
}

/**
 * @brief Test TPC-H Q1 style scenario with dictionary output.
 *
 * TODO: Enable this test when dictionary output feature is fully implemented.
 */
TEST_F(ParquetDictionaryOutputTest, DISABLED_TPCHQ1StyleDictionaryOutput)
{
  // Create TPC-H style test data
  auto [returnflags, shipmodes, shipdates] = create_tpch_style_data(1000);

  // Create columns
  cudf::test::strings_column_wrapper rf_col(returnflags.begin(), returnflags.end());
  cudf::test::strings_column_wrapper sm_col(shipmodes.begin(), shipmodes.end());
  cudf::test::fixed_width_column_wrapper<int32_t> sd_col(shipdates.begin(), shipdates.end());

  // Create table
  auto table = cudf::table_view{{rf_col, sm_col, sd_col}};

  // Write test file
  std::string filepath = "test_tpch_q1_dict.parquet";
  cudf::io::table_input_metadata metadata(table);
  metadata.column_metadata[0].set_name("l_returnflag");
  metadata.column_metadata[1].set_name("l_shipmode");
  metadata.column_metadata[2].set_name("l_shipdate");

  cudf::io::parquet_writer_options opts =
    cudf::io::parquet_writer_options::builder(cudf::io::sink_info{filepath}, table)
      .metadata(metadata)
      .dictionary_policy(cudf::io::dictionary_policy::ALWAYS)
      .build();

  cudf::io::write_parquet(opts);

  // Read with dictionary output for groupby columns
  auto source  = cudf::io::source_info{filepath};
  auto options = cudf::io::parquet_reader_options::builder(source)
                   .dictionary_output_columns({"l_returnflag", "l_shipmode"})
                   .build();

  auto result = cudf::io::read_parquet(options);

  // Verify dictionary columns
  EXPECT_EQ(result.tbl->get_column(0).type().id(), cudf::type_id::DICTIONARY32);
  EXPECT_EQ(result.tbl->get_column(1).type().id(), cudf::type_id::DICTIONARY32);

  // l_returnflag should have 3 keys
  auto rf_dict = cudf::dictionary_column_view(result.tbl->get_column(0));
  EXPECT_EQ(rf_dict.keys().size(), 3);

  // l_shipmode should have 7 keys
  auto sm_dict = cudf::dictionary_column_view(result.tbl->get_column(1));
  EXPECT_EQ(sm_dict.keys().size(), 7);

  // Cleanup
  std::remove(filepath.c_str());
}

}  // namespace cudf::io::parquet::test
