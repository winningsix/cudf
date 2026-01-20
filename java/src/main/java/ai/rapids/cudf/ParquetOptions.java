/*
 *
 *  SPDX-FileCopyrightText: Copyright (c) 2019, NVIDIA CORPORATION.
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package ai.rapids.cudf;

import java.util.ArrayList;
import java.util.Collection;
import java.util.List;

/**
 * Options for reading a parquet file
 */
public class ParquetOptions extends ColumnFilterOptions {

  public static ParquetOptions DEFAULT = new ParquetOptions(new Builder());

  private final DType unit;
  private final boolean[] readBinaryAsString;
  private final boolean preserveDictionaryEncoding;
  private final String[] dictionaryOutputColumns;

  private ParquetOptions(Builder builder) {
    super(builder);
    unit = builder.unit;
    readBinaryAsString = new boolean[builder.binaryAsStringColumns.size()];
    for (int i = 0 ; i < builder.binaryAsStringColumns.size() ; i++) {
      readBinaryAsString[i] = builder.binaryAsStringColumns.get(i);
    }
    preserveDictionaryEncoding = builder.preserveDictionaryEncoding;
    if (builder.dictionaryOutputColumns != null && !builder.dictionaryOutputColumns.isEmpty()) {
      dictionaryOutputColumns = builder.dictionaryOutputColumns.toArray(new String[0]);
    } else {
      dictionaryOutputColumns = null;
    }
  }

  DType timeUnit() {
    return unit;
  }

  boolean[] getReadBinaryAsString() {
    return readBinaryAsString;
  }

  boolean isPreserveDictionaryEncoding() {
    return preserveDictionaryEncoding;
  }

  /**
   * Get the columns to output as dictionary-encoded (DICTIONARY32 type).
   * @return array of column names, or null if not set
   */
  String[] getDictionaryOutputColumns() {
    return dictionaryOutputColumns;
  }

  public static ParquetOptions.Builder builder() {
    return new Builder();
  }

  public static class Builder extends ColumnFilterOptions.Builder<Builder> {
    private DType unit = DType.EMPTY;
    final List<Boolean> binaryAsStringColumns = new ArrayList<>();
    private boolean preserveDictionaryEncoding = false;
    private List<String> dictionaryOutputColumns = null;

    /**
     * Specify the time unit to use when returning timestamps.
     * @param unit default unit of time specified by the user
     * @return builder for chaining
     */
    public Builder withTimeUnit(DType unit) {
      assert unit.isTimestampType();
      this.unit = unit;
      return this;
    }

    /**
     * Include one or more specific columns.  Any column not included will not be read.
     * @param names the name of the column, or more than one if you want.
     */
    @Override
    public Builder includeColumn(String... names) {
      super.includeColumn(names);
      for (int i = 0 ; i < names.length ; i++) {
        binaryAsStringColumns.add(true);
      }
      return this;
    }

    /**
     * Include this column.
     * @param name the name of the column
     * @param isBinary whether this column is to be read in as binary
     */
    public Builder includeColumn(String name, boolean isBinary) {
      includeColumnNames.add(name);
      binaryAsStringColumns.add(!isBinary);
      return this;
    }

    /**
     * Include one or more specific columns.  Any column not included will not be read.
     * @param names the name of the column, or more than one if you want.
     */
    @Override
    public Builder includeColumn(Collection<String> names) {
      super.includeColumn(names);
      for (int i = 0 ; i < names.size() ; i++) {
        binaryAsStringColumns.add(true);
      }
      return this;
    }

    /**
     * Preserve dictionary encoding for eligible Parquet columns.
     * @param preserve true to preserve dictionary encoding
     * @return builder for chaining
     */
    public Builder withPreserveDictionaryEncoding(boolean preserve) {
      this.preserveDictionaryEncoding = preserve;
      return this;
    }

    /**
     * Specify columns to output as dictionary-encoded (DICTIONARY32 type).
     * When specified, these columns will be read as dictionary columns with:
     * - Keys: The unique dictionary values from the Parquet file
     * - Indices: INT32 indices referencing the keys
     * 
     * This is useful for:
     * - Reducing memory bandwidth for low-cardinality columns
     * - Enabling dictionary-aware GroupBy and Join optimizations
     * 
     * @param columns collection of column names to output as dictionary-encoded
     * @return builder for chaining
     */
    public Builder withDictionaryOutputColumns(Collection<String> columns) {
      if (columns != null && !columns.isEmpty()) {
        this.dictionaryOutputColumns = new ArrayList<>(columns);
      }
      return this;
    }

    /**
     * Specify columns to output as dictionary-encoded (DICTIONARY32 type).
     * @param columns array of column names to output as dictionary-encoded
     * @return builder for chaining
     */
    public Builder withDictionaryOutputColumns(String... columns) {
      if (columns != null && columns.length > 0) {
        this.dictionaryOutputColumns = new ArrayList<>();
        for (String col : columns) {
          this.dictionaryOutputColumns.add(col);
        }
      }
      return this;
    }

    public ParquetOptions build() {
      return new ParquetOptions(this);
    }
  }
}
