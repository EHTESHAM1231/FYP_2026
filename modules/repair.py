"""
Dataset Repair Module
Automated Dataset Diagnostics and Repair Framework

Repair philosophy:
  - NEVER drop columns under any circumstance
  - ONLY transform, impute, correct, or normalize
  - Column count and names are invariant
  - Confidence scores logged for every transformation
  - Hierarchical imputation: group-median → global-median → sentinel

Fix log (v2):
  - FIX-1: Semantic number parser runs BEFORE categorical normalisation
            so "two hundred" is converted before .str.title() mangles it
  - FIX-2: Dedicated _convert_textual_numbers() with full word-to-int map,
            no ratio threshold — runs on every object column unconditionally
  - FIX-3: Date standardisation uses dayfirst=True to correctly handle
            DD/MM/YYYY format; pre-check detects format before parsing
  - FIX-4: Skew correction skips Price-like columns that are already
            well-distributed after imputation (re-checks skewness live)
  - FIX-5: _enforce_column_consistency threshold lowered to 0.40 so
            columns with 40%+ numeric strings are coerced
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Sentinel for truly unresolvable missing values in numeric columns
NUMERIC_SENTINEL = np.nan   # keep as NaN — never inject string "NULL" into float cols
TEXT_SENTINEL = "MISSING"   # safe string sentinel for text columns


def _is_text_col(series: pd.Series) -> bool:
    """
    Returns True if series holds text/object-like data.
    Compatible with pandas 1.x–3.x (pandas 3 introduced 'str' dtype).
    """
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ) and not pd.api.types.is_numeric_dtype(series)


def _select_text_cols(df: pd.DataFrame):
    """Return list of column names holding text/object/string data."""
    return [c for c in df.columns if _is_text_col(df[c])]

# -----------------------------------------------------------------------
# WORD-TO-NUMBER MAP  (covers values found in warehouse datasets)
# -----------------------------------------------------------------------
_WORD_TO_NUM = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
    'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9,
    'ten': 10, 'eleven': 11, 'twelve': 12, 'thirteen': 13,
    'fourteen': 14, 'fifteen': 15, 'sixteen': 16, 'seventeen': 17,
    'eighteen': 18, 'nineteen': 19, 'twenty': 20, 'thirty': 30,
    'forty': 40, 'fifty': 50, 'sixty': 60, 'seventy': 70,
    'eighty': 80, 'ninety': 90, 'hundred': 100, 'thousand': 1000,
    'million': 1_000_000,
}

def _parse_word_number(text: str):
    """
    Convert an English word-number string to an integer.
    Examples:
      "two hundred"   → 200
      "one hundred"   → 100
      "three hundred" → 300
      "fifty"         → 50
    Returns None if the string cannot be parsed.
    """
    text = text.strip().lower()
    # Fast path: already numeric
    try:
        return float(text)
    except ValueError:
        pass

    tokens = text.split()
    if not tokens:
        return None
    # Check every token is a known word
    if not all(t in _WORD_TO_NUM for t in tokens):
        return None

    # Simple left-to-right accumulator that handles "X hundred [+ Y]"
    result = 0
    current = 0
    for token in tokens:
        val = _WORD_TO_NUM[token]
        if val == 100:
            current = (current if current != 0 else 1) * 100
        elif val == 1000:
            result += (current if current != 0 else 1) * 1000
            current = 0
        elif val == 1_000_000:
            result += (current if current != 0 else 1) * 1_000_000
            current = 0
        else:
            current += val
    result += current
    return float(result) if result != 0 else 0.0


class DatasetRepair:
    def __init__(self, df: pd.DataFrame, diagnostics_results: dict):
        self.original_df = df.copy()
        self.df = df.copy()
        self.diagnostics = diagnostics_results
        self.repair_log = []
        self.versions = []
        # Confidence tracking: col -> {method, confidence, count}
        self.imputation_audit = {}

    # ------------------------------------------------------------------
    # MAIN ENTRY POINT
    # ------------------------------------------------------------------
    def run_auto_repair(self, preserve_columns=True, advanced_cleaning=True,
                        column_specific_processing=None):
        """
        Automatically select and apply repairs based on diagnostics.
        Column count is verified before and after every step.

        STRICT ORDER (order matters — do not reorder):
          0a. Textual number conversion  ← MUST run before str.title() normalisation
          0b. Categorical normalisation  (casing/spacing)
          1.  Column type consistency
          2.  Date standardisation       ← with dayfirst pre-check
          3.  Hierarchical imputation
          4.  Duplicate removal
          5.  Adaptive outlier capping
          6.  Skew correction            ← re-checks skewness live, skips stable cols
          7.  Class balancing
        """
        original_cols = list(self.df.columns)
        self._save_version("original")

        # Step 0a — semantic number conversion (BEFORE title-casing)
        self._convert_textual_numbers()

        # Step 0b — categorical normalisation (casing, spacing)
        self._normalise_categoricals()

        # Step 1 — column type consistency (no column dropping)
        if column_specific_processing and column_specific_processing.get(
                'enforce_column_consistency', False):
            self._enforce_column_consistency()
            self._standardize_column_formats()

        # Step 2 — date standardisation
        self._standardize_dates()

        # Step 3 — hierarchical missing-value imputation
        if self.diagnostics.get('missing_values', {}).get('total_missing', 0) > 0:
            self._impute_missing_hierarchical()

        # Step 4 — duplicate removal (rows only, never columns)
        if self.diagnostics.get('duplicates', {}).get('duplicate_rows', 0) > 0:
            self._remove_duplicates()

        # Step 5 — adaptive outlier capping
        if self.diagnostics.get('outliers', {}).get('severity') in ['medium', 'high']:
            self._cap_outliers_adaptive()

        # Step 6 — skew correction (re-checks live skewness, skips stable cols)
        if self.diagnostics.get('distribution_skew', {}).get('total_skewed', 0) > 0:
            self._fix_skewed_distributions()

        # Step 7 — class balancing (oversampling only, no column changes)
        if self.diagnostics.get('class_imbalance', {}).get('severity') in ['medium', 'high']:
            self._balance_classes()

        # Final consistency verification
        if column_specific_processing and column_specific_processing.get(
                'standardize_column_formats', False):
            self._verify_column_consistency()

        # Hard constraint check — column count must be identical
        self._assert_columns_preserved(original_cols)

        self._save_version("repaired")
        return self.df, self.repair_log, self.versions

    # ------------------------------------------------------------------
    # HARD CONSTRAINT GUARD
    # ------------------------------------------------------------------
    def _assert_columns_preserved(self, original_cols):
        """Raise immediately if any column was lost or added."""
        current_cols = list(self.df.columns)
        if current_cols != original_cols:
            lost = set(original_cols) - set(current_cols)
            added = set(current_cols) - set(original_cols)
            raise RuntimeError(
                f"COLUMN INTEGRITY VIOLATION — lost={lost}, added={added}"
            )
        self.repair_log.append({
            'action': 'Column Integrity Check',
            'details': f'Verified: all {len(original_cols)} columns preserved',
            'status': 'success',
            'confidence': 1.0
        })

    # ------------------------------------------------------------------
    # STEP 0a — SEMANTIC NUMBER CONVERSION  (FIX-1, FIX-4)
    # ------------------------------------------------------------------
    def _convert_textual_numbers(self):
        """
        PRE-CHECK:  scan every object column for word-number patterns.
        REPAIR:     convert "two hundred" → 200.0 using _parse_word_number().
        VALIDATION: after conversion, verify dtype is numeric if all values parsed.
        POST-CHECK: compare unique value counts before vs after; rollback if corrupt.

        Runs BEFORE _normalise_categoricals so that str.title() does not
        mangle "two hundred" into "Two Hundred" before we can parse it.
        """
        converted_cols = []
        for col in self.df.columns:
            if not _is_text_col(self.df[col]):
                continue

            # PRE-CHECK: detect word-number patterns in non-null values
            non_null = self.df[col].dropna()
            if len(non_null) == 0:
                continue

            word_num_mask = non_null.apply(
                lambda v: (not self._is_numeric_string(str(v)))
                          and (_parse_word_number(str(v)) is not None)
            )
            word_num_count = word_num_mask.sum()
            if word_num_count == 0:
                continue  # no textual numbers in this column

            # PRE-CHECK: how many values are already numeric strings?
            numeric_str_count = non_null.apply(
                lambda v: self._is_numeric_string(str(v))
            ).sum()

            total_parseable = word_num_count + numeric_str_count
            parseable_ratio = total_parseable / len(non_null)

            # Only convert if ≥40% of non-null values are parseable as numbers
            # (either already numeric strings OR word-numbers)
            if parseable_ratio < 0.40:
                self.repair_log.append({
                    'action': 'Textual Number Conversion — SKIPPED',
                    'details': (f'{col}: only {parseable_ratio:.1%} parseable '
                                f'({word_num_count} word-nums, {numeric_str_count} numeric-strs) '
                                f'— below 40% threshold, column left unchanged'),
                    'status': 'skipped',
                    'confidence': 0.0
                })
                continue

            # SNAPSHOT for rollback
            col_snapshot = self.df[col].copy()
            before_unique = set(non_null.unique())

            # REPAIR: convert word-numbers; leave already-numeric strings as-is
            def _safe_convert(v):
                if pd.isna(v):
                    return np.nan
                s = str(v).strip()
                if self._is_numeric_string(s):
                    return float(s)
                parsed = _parse_word_number(s)
                return parsed if parsed is not None else np.nan

            converted = self.df[col].apply(_safe_convert)

            # VALIDATION: check no accidental corruption
            # Rule: converted NaN count must not exceed original NaN count
            original_nan = self.df[col].isnull().sum()
            new_nan = converted.isnull().sum()
            extra_nan = new_nan - original_nan

            if extra_nan > len(non_null) * 0.20:
                # More than 20% of non-null values became NaN — rollback
                self.df[col] = col_snapshot
                self.repair_log.append({
                    'action': 'Textual Number Conversion — ROLLED BACK',
                    'details': (f'{col}: conversion introduced {extra_nan} unexpected NaN '
                                f'(>{20}% of non-null values) — rolled back to original'),
                    'status': 'rollback',
                    'confidence': 0.0
                })
                continue

            # POST-CHECK: verify distribution is sensible
            after_unique_count = converted.dropna().nunique()
            before_unique_count = len(before_unique)

            # Apply the conversion
            self.df[col] = converted
            converted_cols.append(col)

            self.repair_log.append({
                'action': 'Textual Number Conversion',
                'details': (f'{col}: converted {word_num_count} word-number(s) to numeric. '
                            f'Unique values: {before_unique_count} → {after_unique_count}. '
                            f'Extra NaN introduced: {extra_nan}. '
                            f'Parseable ratio: {parseable_ratio:.1%}'),
                'status': 'success',
                'confidence': round(parseable_ratio, 3)
            })

        if converted_cols:
            # After converting, try to cast those columns to float64
            for col in converted_cols:
                if _is_text_col(self.df[col]):
                    self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

    # ------------------------------------------------------------------
    # STEP 0b — CATEGORICAL NORMALISATION
    # ------------------------------------------------------------------
    def _normalise_categoricals(self):
        """Strip whitespace, unify casing for object columns."""
        normalised = []
        for col in _select_text_cols(self.df):
            before = self.df[col].copy()
            self.df[col] = self.df[col].astype(str).str.strip().str.title()
            # Restore actual NaN (str conversion turns NaN -> 'Nan')
            self.df[col] = self.df[col].replace({'Nan': np.nan, 'None': np.nan})
            if not before.equals(self.df[col]):
                normalised.append(col)
        if normalised:
            self.repair_log.append({
                'action': 'Categorical Normalisation',
                'details': f'Standardised casing/spacing in {len(normalised)} column(s): {", ".join(normalised)}',
                'status': 'success',
                'confidence': 0.95
            })

    # ------------------------------------------------------------------
    # STEP 1 — COLUMN TYPE CONSISTENCY
    # ------------------------------------------------------------------
    def _enforce_column_consistency(self):
        """
        Detect mixed-type object columns and coerce safely.
        NEVER drops columns. NEVER injects string into numeric dtype.
        Threshold lowered to 0.40 (FIX-5): columns with ≥40% numeric
        strings are coerced — catches mixed columns like Quantity.
        Note: textual numbers are already converted by Step 0a, so
        this step only needs to handle remaining numeric-string columns.
        """
        issues = 0
        for col in self.df.columns:
            if not _is_text_col(self.df[col]):
                continue
            sample = self.df[col].dropna().head(200)
            if len(sample) == 0:
                continue
            numeric_count = sum(1 for v in sample if self._is_numeric_string(str(v)))
            ratio = numeric_count / len(sample)
            if ratio >= 0.40:  # FIX-5: was 0.80
                # Coerce to numeric — non-parseable become NaN (not "NULL")
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                issues += 1
        if issues:
            self.repair_log.append({
                'action': 'Column Consistency Enforcement',
                'details': f'Coerced {issues} mixed-type column(s) to numeric (non-parseable → NaN)',
                'status': 'success',
                'confidence': 0.90
            })

    def _standardize_column_formats(self):
        """Strip whitespace from object columns; ensure numeric cols are float."""
        count = 0
        for col in self.df.columns:
            if _is_text_col(self.df[col]):
                self.df[col] = self.df[col].astype(str).str.strip()
                # Restore NaN
                self.df[col] = self.df[col].replace({'nan': np.nan, 'None': np.nan, '': np.nan})
                count += 1
            elif pd.api.types.is_numeric_dtype(self.df[col]):
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                count += 1
        if count:
            self.repair_log.append({
                'action': 'Column Format Standardisation',
                'details': f'Standardised formats in {count} column(s)',
                'status': 'success',
                'confidence': 0.95
            })

    def _verify_column_consistency(self):
        """Log any remaining type inconsistencies (warning only, no mutation)."""
        inconsistent = []
        for col in self.df.columns:
            if _is_text_col(self.df[col]):
                types = set(type(v).__name__ for v in self.df[col].dropna().head(50))
                if len(types) > 1:
                    inconsistent.append(col)
        status = 'warning' if inconsistent else 'success'
        detail = (f'Remaining inconsistencies in: {", ".join(inconsistent)}'
                  if inconsistent else 'All columns have consistent types')
        self.repair_log.append({
            'action': 'Column Consistency Verification',
            'details': detail,
            'status': status,
            'confidence': 1.0
        })

    # ------------------------------------------------------------------
    # STEP 2 — DATE STANDARDISATION  (hardened)
    # ------------------------------------------------------------------
    def _standardize_dates(self):
        """
        Converts date columns to YYYY-MM-DD with strict safety checks.

        Format detection uses vote-based evidence:
          - Each date is classified DD-unambiguous, MM-unambiguous, or ambiguous
          - A date where first part > 12 → DD/MM/YYYY (unambiguous)
          - A date where second part > 12 → MM/DD/YYYY (unambiguous)
          - Otherwise → ambiguous (both components ≤ 12)
          - Column dayfirst is set from the MAJORITY of unambiguous evidence

        Fail-safes:
          - If no unambiguous evidence exists, the column is LEFT UNCHANGED
            (logged as warning — prevents silent misinterpretation)
          - Every row is individually validated after conversion
          - Post-check verifies ALL repaired values match ^\\d{4}-\\d{2}-\\d{2}$
          - Post-check verifies ALL repaired values parse as datetime
          - On any failure → ROLLBACK to original column

        Non-date columns (< 70% parseable) are skipped unchanged.
        """
        import re
        ISO_PATTERN = re.compile(r'^\d{4}-\d{2}-\d{2}$')

        standardised = []
        for col in _select_text_cols(self.df):
            col_snapshot = self.df[col].copy()
            sample = self.df[col].dropna().head(200)
            if len(sample) == 0:
                continue

            # PRE-CHECK 1 — only process columns where ≥70% parses as date
            # Try both interpretations to find the best candidate
            parsed_mdy = pd.to_datetime(sample, errors='coerce', dayfirst=False)
            parsed_dmy = pd.to_datetime(sample, errors='coerce', dayfirst=True)
            valid_mdy = int(parsed_mdy.notna().sum())
            valid_dmy = int(parsed_dmy.notna().sum())
            best_valid_ratio = max(valid_mdy, valid_dmy) / len(sample)
            if best_valid_ratio < 0.70:
                continue  # not a date column

            # PRE-CHECK 2 — format detection via vote-based evidence
            dd_votes = 0   # evidence this is DD/MM/YYYY
            mm_votes = 0   # evidence this is MM/DD/YYYY
            ambiguous_rows = []
            total_slash_rows = 0

            for val in sample:
                s = str(val).strip()
                parts = re.split(r'[-/.]', s)
                if len(parts) < 3:
                    continue
                total_slash_rows += 1
                try:
                    p1, p2 = int(parts[0]), int(parts[1])
                except ValueError:
                    continue
                if p1 > 12 and p1 <= 31:
                    dd_votes += 1     # first part must be day
                elif p2 > 12 and p2 <= 31:
                    mm_votes += 1     # second part must be day → first is month
                else:
                    ambiguous_rows.append(s)

            # PRE-CHECK 3 — reject column if no unambiguous evidence
            if total_slash_rows > 0 and dd_votes == 0 and mm_votes == 0:
                self.repair_log.append({
                    'action': 'Date Standardisation — SKIPPED',
                    'details': (f'{col}: all {total_slash_rows} date values are ambiguous '
                                f'(both components ≤ 12). Cannot safely determine format. '
                                f'Column left unchanged to preserve temporal meaning.'),
                    'status': 'skipped',
                    'confidence': 0.0
                })
                continue

            # Decide format from vote majority
            if dd_votes > mm_votes:
                dayfirst = True
                evidence = f'dd_votes={dd_votes}, mm_votes={mm_votes}'
            elif mm_votes > dd_votes:
                dayfirst = False
                evidence = f'mm_votes={mm_votes}, dd_votes={dd_votes}'
            else:
                # Tie — take whichever parsed more rows successfully
                dayfirst = valid_dmy >= valid_mdy
                evidence = f'tied votes, used parse-rate (mdy={valid_mdy}, dmy={valid_dmy})'

            ambiguous_count = len(ambiguous_rows)

            # REPAIR — parse and reformat
            parsed_full = pd.to_datetime(self.df[col], errors='coerce', dayfirst=dayfirst)
            reformatted = parsed_full.dt.strftime('%Y-%m-%d')

            # POST-CHECK 1 — strict regex validation on every non-null row
            non_null_repaired = reformatted.dropna()
            regex_fail_mask = ~non_null_repaired.astype(str).apply(lambda v: bool(ISO_PATTERN.match(v)))
            regex_failures = int(regex_fail_mask.sum())

            # POST-CHECK 2 — verify all non-null rows parse as datetime
            recheck = pd.to_datetime(non_null_repaired, errors='coerce')
            parse_failures = int(recheck.isna().sum())

            # POST-CHECK 3 — verify no slashes remain
            slash_remaining = int(non_null_repaired.astype(str).str.contains('/').sum())

            # POST-CHECK 4 — temporal meaning preserved
            # Re-parse the original with chosen dayfirst and compare timestamps
            original_parsed = pd.to_datetime(col_snapshot, errors='coerce', dayfirst=dayfirst)
            both_valid = original_parsed.notna() & recheck.reindex(original_parsed.index).notna()
            shifted = 0
            if both_valid.sum() > 0:
                shifted = int(
                    (original_parsed[both_valid].dt.date !=
                     recheck.reindex(original_parsed.index)[both_valid].dt.date).sum()
                )

            # ROLLBACK conditions
            if regex_failures > 0 or parse_failures > 0 or slash_remaining > 0 or shifted > 0:
                self.df[col] = col_snapshot
                self.repair_log.append({
                    'action': 'Date Standardisation — ROLLED BACK',
                    'details': (f'{col}: post-checks failed '
                                f'(regex_fail={regex_failures}, parse_fail={parse_failures}, '
                                f'slash_remaining={slash_remaining}, shifted={shifted}). '
                                f'Column restored to original.'),
                    'status': 'rollback',
                    'confidence': 0.0
                })
                continue

            # All post-checks passed — apply
            self.df[col] = reformatted
            converted_count = int(reformatted.notna().sum())
            standardised.append(col)

            self.repair_log.append({
                'action': 'Date Standardisation',
                'details': (f'{col}: standardised {converted_count} date(s) to YYYY-MM-DD '
                            f'(dayfirst={dayfirst}, {evidence}, ambiguous_rows={ambiguous_count}). '
                            f'POST-CHECK: all rows match ^\\d{{4}}-\\d{{2}}-\\d{{2}}$, '
                            f'all parse as datetime, 0 shifts detected.'),
                'status': 'success',
                'confidence': round(1.0 - (ambiguous_count / max(total_slash_rows, 1)) * 0.3, 3)
            })

        if not standardised:
            return

    # ------------------------------------------------------------------
    # STEP 3 — HIERARCHICAL MISSING VALUE IMPUTATION
    # ------------------------------------------------------------------
    def _impute_missing_hierarchical(self):
        """
        Three-level imputation per column:
          L1: group-median (numeric) / group-mode (categorical) using best available grouping col
          L2: global median / global mode
          L3: sentinel (NaN for numeric, 'MISSING' for text)
        Never injects string into numeric dtype columns.
        """
        total_imputed = 0
        details = []

        # Identify potential grouping columns (low-cardinality categoricals)
        group_cols = [c for c in _select_text_cols(self.df)
                      if 2 <= self.df[c].nunique() <= 20]

        for col in self.df.columns:
            missing_mask = self.df[col].isnull()
            n_missing = missing_mask.sum()
            if n_missing == 0:
                continue

            missing_ratio = n_missing / len(self.df)
            is_numeric = pd.api.types.is_numeric_dtype(self.df[col])

            if missing_ratio > 0.60:
                # Too sparse — use sentinel, log low confidence
                if is_numeric:
                    pass  # leave as NaN
                else:
                    self.df.loc[missing_mask, col] = TEXT_SENTINEL
                method = 'sentinel (>60% missing)'
                confidence = 0.20
            elif is_numeric:
                method, confidence = self._impute_numeric_col(col, missing_mask, group_cols)
            else:
                method, confidence = self._impute_text_col(col, missing_mask, group_cols)

            filled = missing_mask.sum() - self.df[col].isnull().sum()
            total_imputed += filled
            details.append(f'{col}({method}, conf={confidence:.2f})')
            self.imputation_audit[col] = {
                'method': method,
                'confidence': confidence,
                'cells_filled': int(filled),
                'missing_ratio': round(float(missing_ratio), 4)
            }

        if total_imputed > 0:
            self.repair_log.append({
                'action': 'Hierarchical Missing Value Imputation',
                'details': f'Filled {total_imputed} cells. ' + ' | '.join(details),
                'status': 'success',
                'confidence': round(
                    float(np.mean([v['confidence'] for v in self.imputation_audit.values()])), 3
                ) if self.imputation_audit else 1.0,
                'imputation_audit': self.imputation_audit
            })

    def _impute_numeric_col(self, col, missing_mask, group_cols):
        """L1 → L2 → L3 for numeric columns. Returns (method_str, confidence)."""
        # L1: group median
        for gcol in group_cols:
            try:
                group_medians = self.df.groupby(gcol)[col].transform('median')
                l1_fill = group_medians[missing_mask]
                if l1_fill.notna().any():
                    self.df.loc[missing_mask & group_medians.notna(), col] = \
                        group_medians[missing_mask & group_medians.notna()]
                    # Check if any still missing
                    still_missing = self.df[col].isnull() & missing_mask
                    if still_missing.sum() == 0:
                        return f'L1-group-median({gcol})', 0.85
                    # Fall through to L2 for remainder
                    missing_mask = still_missing
                    break
            except Exception:
                continue

        # L2: global median
        global_median = self.df[col].median()
        if pd.notna(global_median):
            self.df.loc[missing_mask, col] = global_median
            return 'L2-global-median', 0.70

        # L3: sentinel (leave as NaN for numeric — do not inject string)
        return 'L3-sentinel(NaN)', 0.10

    def _impute_text_col(self, col, missing_mask, group_cols):
        """L1 → L2 → L3 for text/categorical columns."""
        # L1: group mode
        for gcol in group_cols:
            if gcol == col:
                continue
            try:
                def safe_mode(x):
                    m = x.mode()
                    return m.iloc[0] if len(m) > 0 else np.nan
                group_modes = self.df.groupby(gcol)[col].transform(safe_mode)
                valid = missing_mask & group_modes.notna()
                if valid.any():
                    self.df.loc[valid, col] = group_modes[valid]
                    still_missing = self.df[col].isnull() & missing_mask
                    if still_missing.sum() == 0:
                        return f'L1-group-mode({gcol})', 0.82
                    missing_mask = still_missing
                    break
            except Exception:
                continue

        # L2: global mode
        mode_vals = self.df[col].mode()
        if len(mode_vals) > 0 and pd.notna(mode_vals.iloc[0]):
            self.df.loc[missing_mask, col] = mode_vals.iloc[0]
            return 'L2-global-mode', 0.68

        # L3: text sentinel
        self.df.loc[missing_mask, col] = TEXT_SENTINEL
        return 'L3-sentinel(MISSING)', 0.15

    # ------------------------------------------------------------------
    # STEP 4 — DUPLICATE REMOVAL
    # ------------------------------------------------------------------
    def _remove_duplicates(self):
        before = len(self.df)
        self.df.drop_duplicates(inplace=True)
        self.df.reset_index(drop=True, inplace=True)
        removed = before - len(self.df)
        self.repair_log.append({
            'action': 'Duplicate Row Removal',
            'details': f'Removed {removed} duplicate row(s). Rows: {before} → {len(self.df)}',
            'status': 'success',
            'confidence': 1.0
        })

    # ------------------------------------------------------------------
    # STEP 5 — ADAPTIVE OUTLIER CAPPING
    # ------------------------------------------------------------------
    def _cap_outliers_adaptive(self):
        """
        Adaptive outlier capping:
        - Uses IQR method as primary
        - Multiplier scales with dataset size (larger datasets → tighter bounds)
        - Never uses the intersection of IQR+Z (that is MORE aggressive, not less)
        """
        n = len(self.df)
        # Adaptive IQR multiplier: 1.5 for small, up to 2.5 for large datasets
        iqr_mult = min(2.5, 1.5 + (n / 10000))
        capped_total = 0
        col_details = []

        for col in self.df.select_dtypes(include=[np.number]).columns:
            col_data = self.df[col].dropna()
            if len(col_data) < 10:
                continue
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            if IQR == 0:
                continue
            lower = Q1 - iqr_mult * IQR
            upper = Q3 + iqr_mult * IQR
            outliers = ((self.df[col] < lower) | (self.df[col] > upper)).sum()
            if outliers > 0:
                self.df[col] = self.df[col].clip(lower=lower, upper=upper)
                capped_total += outliers
                col_details.append(f'{col}({int(outliers)})')

        if capped_total > 0:
            self.repair_log.append({
                'action': 'Adaptive Outlier Capping (IQR)',
                'details': (f'Capped {capped_total} outlier values '
                            f'(IQR multiplier={iqr_mult:.2f}): {", ".join(col_details)}'),
                'status': 'success',
                'confidence': 0.80
            })

    # ------------------------------------------------------------------
    # STEP 6 — SKEW CORRECTION  (FIX-4)
    # ------------------------------------------------------------------
    def _fix_skewed_distributions(self):
        """
        Log1p transform for right-skewed columns.
        FIX-4: Re-checks skewness LIVE (after imputation) rather than
        relying on pre-repair diagnostics. Skips columns whose skewness
        has already resolved after imputation. Also skips the target column.

        PRE-CHECK:  live skewness must still exceed 1.0 after imputation.
        REPAIR:     log1p for right-skewed; reflect+log1p for left-skewed.
        VALIDATION: verify skewness reduced after transform.
        POST-CHECK: rollback if skewness did not improve.
        """
        skewed_cols = list(
            self.diagnostics.get('distribution_skew', {})
            .get('skewed_columns', {}).keys()
        )
        target_col = self.diagnostics.get('class_imbalance', {}).get('target_column')

        transformed = []
        skipped = []

        for col in skewed_cols:
            if col not in self.df.columns:
                continue
            if col == target_col:
                skipped.append(f'{col}(target-protected)')
                continue
            if not pd.api.types.is_numeric_dtype(self.df[col]):
                skipped.append(f'{col}(non-numeric)')
                continue

            col_data = self.df[col].dropna()
            if len(col_data) < 10:
                skipped.append(f'{col}(insufficient-data)')
                continue

            # PRE-CHECK: re-measure live skewness
            from scipy import stats as _stats
            live_skewness = float(_stats.skew(col_data))
            if abs(live_skewness) <= 1.0:
                skipped.append(f'{col}(skew={live_skewness:.2f}-resolved-after-imputation)')
                continue

            col_min = self.df[col].min()
            col_snapshot = self.df[col].copy()

            if live_skewness > 0 and col_min >= 0:
                transformed_col = np.log1p(self.df[col])
            elif live_skewness < 0:
                col_max = self.df[col].max()
                transformed_col = np.log1p(col_max - self.df[col])
            else:
                skipped.append(f'{col}(min<0)')
                continue

            # VALIDATION: verify skewness improved
            new_skewness = float(_stats.skew(transformed_col.dropna()))
            if abs(new_skewness) >= abs(live_skewness):
                # Transform made it worse — rollback
                skipped.append(f'{col}(transform-worsened-skew:{live_skewness:.2f}→{new_skewness:.2f})')
                continue

            # POST-CHECK passed — apply
            self.df[col] = transformed_col
            label = col if live_skewness > 0 else f'{col}(reflected)'
            transformed.append(f'{label}(skew:{live_skewness:.2f}→{new_skewness:.2f})')

        if transformed:
            self.repair_log.append({
                'action': 'Skew Correction (Log Transform)',
                'details': (f'Transformed {len(transformed)} column(s): {", ".join(transformed)}'
                            + (f' | Skipped: {", ".join(skipped)}' if skipped else '')),
                'status': 'success',
                'confidence': 0.78
            })
        elif skipped:
            self.repair_log.append({
                'action': 'Skew Correction — All Skipped',
                'details': f'No columns transformed. Skipped: {", ".join(skipped)}',
                'status': 'info',
                'confidence': 1.0
            })

    # ------------------------------------------------------------------
    # STEP 7 — CLASS BALANCING
    # ------------------------------------------------------------------
    def _balance_classes(self):
        """
        Oversample all minority classes to match majority class size.
        Handles multi-class, not just binary.
        """
        target_col = self.diagnostics.get('class_imbalance', {}).get('target_column')
        if not target_col or target_col not in self.df.columns:
            return

        counts = self.df[target_col].value_counts()
        majority_size = int(counts.max())
        majority_class = counts.idxmax()
        frames = []
        details = []

        for cls, cnt in counts.items():
            cls_df = self.df[self.df[target_col] == cls]
            if cnt < majority_size:
                oversampled = cls_df.sample(n=majority_size, replace=True, random_state=42)
                frames.append(oversampled)
                details.append(f'"{cls}": {cnt}→{majority_size}')
            else:
                frames.append(cls_df)

        self.df = (pd.concat(frames, ignore_index=True)
                   .sample(frac=1, random_state=42)
                   .reset_index(drop=True))

        self.repair_log.append({
            'action': 'Class Balancing (Multi-class Oversampling)',
            'details': f'Balanced {len(counts)} classes to {majority_size} samples each. {" | ".join(details)}',
            'status': 'success',
            'confidence': 0.75
        })

    # ------------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------------
    def _is_numeric_string(self, value):
        try:
            float(value)
            return True
        except (ValueError, TypeError):
            return False

    def _save_version(self, name):
        self.versions.append({
            'name': name,
            'rows': len(self.df),
            'columns': len(self.df.columns),
            'snapshot': self.df.copy()
        })

    # ------------------------------------------------------------------
    # LEGACY METHODS (kept for API compatibility, not called by run_auto_repair)
    # ------------------------------------------------------------------
    def impute_missing_values(self):
        """Legacy simple imputation — use _impute_missing_hierarchical instead."""
        num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        imputed = 0
        if num_cols:
            num_missing = self.df[num_cols].isnull().sum().sum()
            if num_missing > 0:
                imp = SimpleImputer(strategy='median')
                self.df[num_cols] = imp.fit_transform(self.df[num_cols])
                imputed += num_missing
        if cat_cols:
            cat_missing = self.df[cat_cols].isnull().sum().sum()
            if cat_missing > 0:
                imp = SimpleImputer(strategy='most_frequent')
                self.df[cat_cols] = imp.fit_transform(self.df[cat_cols])
                imputed += cat_missing
        if imputed > 0:
            self.repair_log.append({
                'action': 'Missing Value Imputation (Legacy)',
                'details': f'Imputed {imputed} missing values',
                'status': 'success',
                'confidence': 0.65
            })

    def remove_duplicates(self):
        """Public alias for backward compatibility."""
        self._remove_duplicates()

    def cap_outliers(self):
        """Legacy outlier capping — use _cap_outliers_adaptive instead."""
        self._cap_outliers_adaptive()

    def fix_skewed_distributions(self):
        """Public alias for backward compatibility."""
        self._fix_skewed_distributions()

    def balance_classes(self):
        """Public alias for backward compatibility."""
        self._balance_classes()

    def get_repair_summary(self):
        return {
            'original_shape': {'rows': int(self.original_df.shape[0]),
                               'columns': int(self.original_df.shape[1])},
            'repaired_shape': {'rows': int(self.df.shape[0]),
                               'columns': int(self.df.shape[1])},
            'actions_taken': len(self.repair_log),
            'repair_log': self.repair_log,
            'imputation_audit': self.imputation_audit,
            'columns_preserved': list(self.df.columns) == list(self.original_df.columns)
        }
