/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cudf_jni_apis.hpp"
#include "dtype_utils.hpp"

#include <cudf/dictionary/aggregation.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>

extern "C" {

/**
 * @brief Count rows by dictionary key.
 *
 * @param env JNI environment
 * @param dict_column_handle Handle to dictionary column
 * @return Array of [keys_column, counts_column] handles
 */
JNIEXPORT jlongArray JNICALL
Java_ai_rapids_cudf_ColumnVector_countByDictionary(JNIEnv* env,
                                                    jclass,
                                                    jlong dict_column_handle)
{
  JNI_NULL_CHECK(env, dict_column_handle, "dict_column is null", nullptr);

  try {
    cudf::jni::auto_set_device(env);
    auto const* col = reinterpret_cast<cudf::column_view const*>(dict_column_handle);

    // Verify it's a dictionary column
    if (col->type().id() != cudf::type_id::DICTIONARY32) {
      JNI_THROW_NEW(env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "Column is not DICTIONARY32 type", nullptr);
    }

    cudf::dictionary_column_view dict_view(*col);
    auto result = cudf::dictionary::count_by_dictionary(dict_view,
                                                         cudf::get_default_stream(),
                                                         rmm::mr::get_current_device_resource());

    return cudf::jni::convert_table_for_return(env, result);
  }
  CATCH_STD(env, nullptr);
}

/**
 * @brief Sum values by dictionary key.
 *
 * @param env JNI environment
 * @param dict_column_handle Handle to dictionary column (keys)
 * @param values_column_handle Handle to values column
 * @return Array of [keys_column, sums_column] handles
 */
JNIEXPORT jlongArray JNICALL
Java_ai_rapids_cudf_ColumnVector_sumByDictionary(JNIEnv* env,
                                                  jclass,
                                                  jlong dict_column_handle,
                                                  jlong values_column_handle)
{
  JNI_NULL_CHECK(env, dict_column_handle, "dict_column is null", nullptr);
  JNI_NULL_CHECK(env, values_column_handle, "values_column is null", nullptr);

  try {
    cudf::jni::auto_set_device(env);
    auto const* dict_col = reinterpret_cast<cudf::column_view const*>(dict_column_handle);
    auto const* values = reinterpret_cast<cudf::column_view const*>(values_column_handle);

    // Verify it's a dictionary column
    if (dict_col->type().id() != cudf::type_id::DICTIONARY32) {
      JNI_THROW_NEW(env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "Column is not DICTIONARY32 type", nullptr);
    }

    cudf::dictionary_column_view dict_view(*dict_col);
    auto result = cudf::dictionary::sum_by_dictionary(dict_view,
                                                       *values,
                                                       cudf::get_default_stream(),
                                                       rmm::mr::get_current_device_resource());

    return cudf::jni::convert_table_for_return(env, result);
  }
  CATCH_STD(env, nullptr);
}

/**
 * @brief Average values by dictionary key.
 *
 * @param env JNI environment
 * @param dict_column_handle Handle to dictionary column (keys)
 * @param values_column_handle Handle to values column
 * @return Array of [keys_column, avgs_column] handles
 */
JNIEXPORT jlongArray JNICALL
Java_ai_rapids_cudf_ColumnVector_avgByDictionary(JNIEnv* env,
                                                  jclass,
                                                  jlong dict_column_handle,
                                                  jlong values_column_handle)
{
  JNI_NULL_CHECK(env, dict_column_handle, "dict_column is null", nullptr);
  JNI_NULL_CHECK(env, values_column_handle, "values_column is null", nullptr);

  try {
    cudf::jni::auto_set_device(env);
    auto const* dict_col = reinterpret_cast<cudf::column_view const*>(dict_column_handle);
    auto const* values = reinterpret_cast<cudf::column_view const*>(values_column_handle);

    // Verify it's a dictionary column
    if (dict_col->type().id() != cudf::type_id::DICTIONARY32) {
      JNI_THROW_NEW(env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "Column is not DICTIONARY32 type", nullptr);
    }

    cudf::dictionary_column_view dict_view(*dict_col);
    auto result = cudf::dictionary::avg_by_dictionary(dict_view,
                                                       *values,
                                                       cudf::get_default_stream(),
                                                       rmm::mr::get_current_device_resource());

    return cudf::jni::convert_table_for_return(env, result);
  }
  CATCH_STD(env, nullptr);
}

/**
 * @brief Check if a column is dictionary encoded.
 *
 * @param env JNI environment
 * @param column_handle Handle to column
 * @return true if dictionary encoded
 */
JNIEXPORT jboolean JNICALL
Java_ai_rapids_cudf_ColumnVector_isDictionaryEncoded(JNIEnv* env,
                                                      jclass,
                                                      jlong column_handle)
{
  JNI_NULL_CHECK(env, column_handle, "column is null", JNI_FALSE);

  try {
    cudf::jni::auto_set_device(env);
    auto const* col = reinterpret_cast<cudf::column_view const*>(column_handle);
    return col->type().id() == cudf::type_id::DICTIONARY32 ? JNI_TRUE : JNI_FALSE;
  }
  CATCH_STD(env, JNI_FALSE);
}

/**
 * @brief Get the number of unique keys in a dictionary column.
 *
 * @param env JNI environment
 * @param dict_column_handle Handle to dictionary column
 * @return Number of unique dictionary keys
 */
JNIEXPORT jlong JNICALL
Java_ai_rapids_cudf_ColumnVector_getDictionaryKeyCount(JNIEnv* env,
                                                        jclass,
                                                        jlong dict_column_handle)
{
  JNI_NULL_CHECK(env, dict_column_handle, "dict_column is null", -1);

  try {
    cudf::jni::auto_set_device(env);
    auto const* col = reinterpret_cast<cudf::column_view const*>(dict_column_handle);

    if (col->type().id() != cudf::type_id::DICTIONARY32) {
      JNI_THROW_NEW(env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "Column is not DICTIONARY32 type", -1);
    }

    cudf::dictionary_column_view dict_view(*col);
    return static_cast<jlong>(dict_view.keys().size());
  }
  CATCH_STD(env, -1);
}

}  // extern "C"
