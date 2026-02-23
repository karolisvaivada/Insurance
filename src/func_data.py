"""
Comprehensive EDA, anomaly detection, contradiction checking, and ML utilities
for the Travel Insurance prediction project.

This module centralizes all helper functions used across the full workflow:
    • Data cleaning, validation, and duplication checks
    • Visual exploratory data analysis (distributions, employment segments, roles)
    • Numeric and binary anomaly detection (IQR, Z-score, mapping inconsistencies)
    • Logical contradiction detection using rule-based queries
    • Statistical hypothesis tests for proportions and means
    • Full machine-learning pipeline: preparation, model training, tuning, evaluation
    • ROC/Generalization diagnostics for baseline, tuned, and ensemble models
    • Weighted ensemble construction and interpretation
    • Parameter comparison utilities for transparency of tuning results

The goal of this module is to provide a unified, reusable, and clean API that
supports a full end-to-end analysis and modeling workflow for this dataset.
All functions follow PEP 8 naming conventions and produce consistent,
readable outputs and visualizations.
"""


from __future__ import annotations


from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Tuple


import numpy as np
import pandas as pd


import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns


import scipy.stats as st
from scipy import stats
from scipy.stats import chisquare, mstats, norm, t
import statsmodels.api as sm


from sklearn.model_selection import train_test_split, GridSearchCV, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    auc,
    classification_report,
)

__all__ = [
    "get_dynamic_colors",
    "check_df",
    "check_duplicates",
    "clean_insurance_df",
    "group_identical_rows",
    "remove_duplicates",
    "value_counts_to_dataframe",
    "plot_distrib",
    "plot_employment_segments",
    "plot_feature_roles",
    "detect_anomalies",
    "detect_binary_anomalies",
    "detect_contradictions",
    "z_test_proportions",
    "t_test_means",
    "prepare_data",
    "build_top_models",
    "train_models",
    "run_full_model_pipeline",
    "plot_baseline_vs_tuned_roc",
    "analyze_generalization",
    "build_weighted_ensemble",
    "evaluate_ensemble_model",
    "plot_ensemble_roc",
    "evaluate_ensemble_generalization",
    "compare_model_parameters",
    "explode_param_changes",
    "prepare_data_silent",
    "add_cross_features"
]



sns.set_theme(context="notebook", style="whitegrid")
sns.set_context("notebook")
plt.style.use("seaborn-v0_8-whitegrid")

def _safe_palette(n: int) -> List:
    """
    Internal: pick a perceptually-uniform palette sized to `n` categories.
    """
    if n <= 8:
        return sns.color_palette("Set2", n_colors=n)   
    if n <= 10:
        return sns.color_palette("tab10", n_colors=n)
    return [plt.get_cmap("viridis")(i / max(n - 1, 1)) for i in range(n)]

def get_dynamic_colors(df: pd.DataFrame, group_column: str) -> Dict:
    """
    Generate a color for each unique value in a grouping column.

    Parameters
    ----------
    df : pandas.DataFrame
        Data frame containing the grouping column.
    group_column : str
        Column with categorical groups.

    Returns
    -------
    dict
        Mapping of group value -> RGBA color.
    """
    unique_groups = list(pd.Series(df[group_column]).dropna().unique())
    palette = _safe_palette(len(unique_groups))
    return {group: palette[i] for i, group in enumerate(unique_groups)}

def check_df(dataframe: pd.DataFrame, head: int = 5, transpose: bool = True) -> None:
    """
    Print a compact, readable summary of a DataFrame.

    Parameters
    ----------
    dataframe : pandas.DataFrame
        Data frame to inspect.
    head : int, default 5
        Number of rows to show from head/tail.
    transpose : bool, default True
        If True, transpose quantile stats for readability.
    """
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    pd.set_option("display.width", 500)

    print("############## Shape ##############")
    print(dataframe.shape)
    print("############## Types ##############")
    print(dataframe.dtypes)
    print("############## Head ##############")
    print(dataframe.head(head))
    print("############## Tail ##############")
    print(dataframe.tail(head))
    print("############## NA ##############")
    print(dataframe.isnull().sum())
    print("############## Quantiles ##############")
    q = dataframe.describe([0, 0.05, 0.50, 0.95, 0.99, 1])
    print(q.T if transpose else q)

def check_duplicates(df: pd.DataFrame, drop: bool = False, show: bool = False) -> pd.DataFrame:
    """
    Check for duplicate rows in a DataFrame, optionally show or drop them.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to check for duplicates.
    drop : bool, optional (default=False)
        If True, duplicate rows will be dropped and the cleaned DataFrame returned.
    show : bool, optional (default=False)
        If True, print the duplicate rows (if any exist).

    Returns
    -------
    pd.DataFrame
        Original DataFrame or DataFrame without duplicates.
    """
    dup_count = df.duplicated().sum()
    print(f"🔍 Found {dup_count} duplicate rows.")

    if show and dup_count > 0:
        print("\nHere are the duplicate rows:")
        display(df[df.duplicated(keep=False)])

    if drop and dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print("✅ Duplicates removed. New DataFrame shape:", df.shape)

    return df.shape

def clean_insurance_df(
    df: pd.DataFrame,
    show_reports: bool = True,
    head_rows: int = 5,
    
):
    """
    Basic cleaning & reporting for Travel Insurance dataset:
      RETURNS: full cleaned DataFrame
    """

    cleaned = df.copy()
    if show_reports:
        print("Dataset cleaning/processing & summary report")
        print("-" * 70)
    unnamed_cols = [c for c in cleaned.columns if c.lower().startswith("unnamed")]
    if unnamed_cols:
        print(f"Removing unnamed columns: {unnamed_cols}")
        cleaned.drop(columns=unnamed_cols, inplace=True)
    else:
        print("No 'Unnamed' columns found.")
    print("\n Zero values per column:")
    zero_counts = {
        c: int((cleaned[c] == 0).sum()) if pd.api.types.is_numeric_dtype(cleaned[c])
           else int((cleaned[c].astype(str).str.strip() == "0").sum())
        for c in cleaned.columns
    }
    display(pd.Series(zero_counts))
    print("\n Missing values per column:")
    miss = cleaned.isna().sum()
    display(miss[miss > 0] if miss.sum() > 0 else " No missing values detected")
    dup_mask_all = cleaned.duplicated(keep=False)
    dup_extra = int(cleaned.duplicated().sum())
    dup_total = int(dup_mask_all.sum())
    print(f"\n Duplicate rows beyond first copy: {dup_extra}")
    print(f"Rows involved in duplicate clusters: {dup_total}")
    dup_col_mask = cleaned.T.duplicated()
    dup_col_names = cleaned.columns[dup_col_mask].tolist()
    if dup_col_names:
        print(f"\n Duplicate columns: {dup_col_names}")
    else:
        print("\n No duplicate columns found.")
    print("\n Unique values per column:")
    for col in cleaned.columns:
        print(f"{col} unique values: {cleaned[col].unique()}")
    print("\n Total unique count per column:")
    for col in cleaned.columns:
        print(f"{col} total unique values: {cleaned[col].nunique()}")
    def _find_yes_no_columns(df):
        yn_cols = []
        for col in df.columns:
            vals = df[col].dropna().astype(str).str.lower().unique()
            if set(vals).issubset({"yes", "no"}):
                yn_cols.append(col)
        return yn_cols
    yn_cols = _find_yes_no_columns(cleaned)
    if yn_cols:
        print(f"\n Encoding Yes/No to 1/0: {yn_cols}")
        for col in yn_cols:
            cleaned[col] = (
                cleaned[col].astype(str).str.strip().str.lower()
                       .map({"yes": 1, "no": 0})
                       .astype("Int64")
            )
    else:
        print("\nNo Yes/No columns detected for encoding.")
    print("\n DataFrame head:")
    display(cleaned.head(head_rows))
    

    return cleaned

def detect_contradictions(df, rules, max_examples=5):
    """
    Detect logical contradictions using user-defined query rules.
    
    Parameters:
        df (pd.DataFrame)
        rules (dict): {rule_name: query_string}
        max_examples (int): number of sample violating rows to display
        
    Returns:
        summary_df (pd.DataFrame) – contradictions summary table
    """

    results = []

    print("🔍 CONTRADICTION CHECK")
    print("------------------------------------------------------------")

    for rule_name, query in rules.items():
        print(f"\n Rule: {rule_name}")
        print(f" Query: {query}")

        try:
            violates = df.query(query)
        except Exception as e:
            print(f" Query failed: {e}")
            continue

        count = len(violates)
        pct = count / len(df) * 100

        print(f"➡ Violations: {count} rows  ({pct:.2f}%)")

        if count == 0:
            print("✔ No contradictions found for this rule.")
       

        results.append({
            "rule": rule_name,
            "query": query,
            "violations": count,
            "percentage": pct
        })

        plt.figure(figsize=(4, 3))
        sns.barplot(
            x=["Valid", "Contradiction"],
            y=[len(df)-count, count],
            palette=["#7fc97f", "#f0027f"]
        )
        plt.title(f"Rule: {rule_name}")
        plt.ylabel("Number of rows")
        plt.show()

    summary_df = pd.DataFrame(results)
    print("\n CONTRADICTION SUMMARY")
    display(summary_df)
    return None

def group_identical_rows(df: pd.DataFrame,
                         drop_unnamed: bool = True,
                         encode_yesno: bool = True,
                         show: bool = True) -> int:
    """
    Count fully identical customer profiles (rows that appear more than once).

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    drop_unnamed : bool, default True
        Remove columns starting with 'Unnamed'.
    encode_yesno : bool, default True
        Convert Yes/No columns to 1/0 for proper comparison.
    show : bool, default True
        Print diagnostic message.

    Returns
    -------
    int
        Number of *unique* repeated profiles.
    """

    df2 = df.copy()

    if drop_unnamed:
        unnamed = [c for c in df2.columns if c.lower().startswith("unnamed")]
        if unnamed:
            df2 = df2.drop(columns=unnamed)

    if encode_yesno:
        for col in df2.columns:
            col_str = df2[col].astype(str).str.strip().str.lower()
            if col_str.isin(["yes", "no"]).all():
                df2[col] = col_str.map({"yes": 1, "no": 0}).astype("Int64")

    grouped = (
        df2.value_counts()
           .reset_index(name="count")
           .sort_values("count", ascending=False)
    )

    repeated = grouped[grouped["count"] > 1]
    repeated_count = repeated.shape[0]

    if show:
        print(" Identical Customer Profile Summary")
        print("------------------------------------")
        print(f" Unique repeated profiles: {repeated_count}")

    return repeated_count

def safe_map_labels(values, mapper):
    """
    Safely map categorical values using a dictionary.

    Parameters
    ----------
    values : iterable
        Values to be mapped (e.g., index labels or categorical codes).
    mapper : dict
        Mapping dictionary {old_value: new_value}.

    Returns
    -------
    list
        List of mapped values; unmapped values are returned unchanged.
    """
    return [mapper[v] if v in mapper else v for v in values]

def plot_distrib(df):
    """
    Plot categorical distributions (pie charts) and numeric distributions (bar charts).

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.

    Returns
    -------
    None
    """
    pie_cols = {
        "Employment Type": ("Employment Type", {0: "Private Sector", 1: "Government Sector"}),
        "Frequent Flyer": ("FrequentFlyer", {0: "No", 1: "Yes"}),
        "Travelled Abroad": ("EverTravelledAbroad", {0: "No", 1: "Yes"}),
        "Purchased Travel Insurance": ("TravelInsurance", {0: "No", 1: "Yes"}),
        "ChronicDiseases": ("ChronicDiseases", {0: "No", 1: "Yes"}),
        "Graduate or Not": ("GraduateOrNot", {0: "No", 1: "Yes"}),
    }

    bar_cols = ["Age", "AnnualIncome", "FamilyMembers"]

 
    pies_per_row = 2
    n_pies = len(pie_cols)
    n_rows = max((n_pies + pies_per_row - 1) // pies_per_row, len(bar_cols))

    fig = plt.figure(figsize=(18, 4 * n_rows))
    gs = GridSpec(
        n_rows, 3, figure=fig,
        width_ratios=[1, 1, 2],   
        wspace=0.7, hspace=0.8
    )

    for p_idx, (title, (col, mapper)) in enumerate(pie_cols.items()):
        row = p_idx // pies_per_row
        col_pos = p_idx % pies_per_row
        if row >= n_rows:
            break  

        ax = fig.add_subplot(gs[row, col_pos])

        counts = df[col].value_counts().sort_index()
        labels = safe_map_labels(counts.index, mapper)

        wedges, _ = ax.pie(
            counts,
            startangle=90,
            colors=sns.color_palette("pastel")[:len(counts)]
        )

        legend_labels = [
            f"{lbl}: {cnt} ({cnt/len(df)*100:.1f}%)"
            for lbl, cnt in zip(labels, counts)
        ]
        
        ax.legend(
            wedges, legend_labels,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=8
        )
        ax.set_title(title, fontsize=11)

    for row_idx, col in enumerate(bar_cols):
        ax = fig.add_subplot(gs[row_idx, 2])

        counts = df[col].value_counts().sort_index()
        x = np.arange(len(counts))

        if col == "AnnualIncome":
            labels = [
                f"{v/1_000_000:.1f}M" if v >= 1_000_000 else f"{v/1000:.0f}k"
                for v in counts.index
            ]
        else:
            labels = counts.index.astype(str)

        bars = ax.bar(x, counts.values, color="#1f77b4")

        ax.set_xticks(x)
        ax.set_xticklabels(labels,
                           fontsize=9,
                           rotation=45 if col == "AnnualIncome" else 0)
        ax.set_ylabel("Count", fontsize=9)
        ax.set_title(f"Distribution of {col}", fontsize=12)

        max_val = counts.values.max() if len(counts) else 0
        offset = max_val * 0.01

      
        for bar, v in zip(bars, counts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + offset,
                str(v),
                ha='center', va='bottom',
                fontsize=8
            )

        ax.grid(False)

    plt.tight_layout()
    plt.show()

def plot_employment_segments(df, employment_vals=("Government Sector", "Private Sector")):
    """
    Horizontal grouped bar charts for binary/categorical features by Employment Type.
    Adds count + percentage labels aligned with bars.
    """

    features = ["GraduateOrNot", "FrequentFlyer", "EverTravelledAbroad", "TravelInsurance"]

    if "Employment Type" not in df.columns:
        raise KeyError("Column 'Employment Type' not found")
    for feat in features:
        if feat not in df.columns:
            raise KeyError(f"Column '{feat}' missing in DataFrame")

    n_rows = len(features)
    fig = plt.figure(figsize=(12, 3.8 * n_rows))

    gs = GridSpec(
        n_rows, 1,
        figure=fig,
        hspace=0.6
    )

    for i, feat in enumerate(features):
        ax = fig.add_subplot(gs[i, 0])

        agg = df.groupby("Employment Type")[feat].value_counts().unstack(fill_value=0)

        colors = ["#8da0cb", "#fc8d62"][:len(agg.columns)]
        agg_plot = agg.copy()
        agg_plot.plot(kind="barh", stacked=False, color=colors, ax=ax)

        ax.set_title(f"{feat} counts by Employment")
        ax.set_xlabel("Count")

        max_val = agg_plot.values.max()

        for container, (emp_label, row) in zip(ax.containers, agg_plot.iterrows()):
            total = row.sum()
            for rect, val in zip(container, row.values):
                if val > 0:
                    pct = val / total * 100

                    y = rect.get_y() + rect.get_height() / 2

                    ax.text(
                        rect.get_width() + max_val * 0.01,
                        y,
                        f"{val} ({pct:.1f}%)",
                        va="center",
                        ha="left",
                        fontsize=9
                    )

        ax.set_xlim(0, max_val * 1.25)

    plt.suptitle("Employment-segment charts (Counts + Percentages)", fontsize=15, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()

def plot_feature_roles(df, features=None, target="TravelInsurance", bins=20, figsize=(14, 10)):
    """
    Plot how features relate to the binary target (TravelInsurance).
    - Numeric features with many unique values: overlayed histograms (target=0 vs target=1).
    - Categorical / binary features (including numeric 0/1): grouped bar charts (counts by target).
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in DataFrame")

    if features is None:
        features = ["Age", "AnnualIncome", "FamilyMembers",
                    "EverTravelledAbroad", "FrequentFlyer",
                    "GraduateOrNot", "Employment Type", "ChronicDiseases"]

    
    features = [f for f in features if f in df.columns]

    n = len(features)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()

    for ax, feat in zip(axes, features):
        col = df[feat]
        is_numeric = pd.api.types.is_numeric_dtype(col)
    
        is_binary_like = is_numeric and col.dropna().nunique() <= 2

        if is_numeric and not is_binary_like:
            
            a0 = df[df[target] == 0][feat].dropna()
            a1 = df[df[target] == 1][feat].dropna()

            sns.histplot(a0, bins=bins, ax=ax, label=f"{target}=0",
                         stat="count", element="step", fill=True, alpha=0.4)
            sns.histplot(a1, bins=bins, ax=ax, label=f"{target}=1",
                         stat="count", element="step", fill=True, alpha=0.4)

            ax.set_title(f"{feat} distribution by {target}")
            ax.set_xlabel(feat)
            ax.set_ylabel("Count")
            ax.legend()
        else:
           
            ct = pd.crosstab(col.astype(str), df[target])
            ct.plot(kind="bar", ax=ax)
            ax.set_title(f"{feat} counts by {target}")
            ax.set_xlabel(feat)
            ax.set_ylabel("Count")

           
            max_height = ct.values.max() if ct.values.size else 0
            offset = max(1, max_height * 0.01)
            for p in ax.patches:
                h = p.get_height()
                if h > 0:
                    ax.text(p.get_x() + p.get_width() / 2,
                            h + offset,
                            int(h),
                            ha='center', va='bottom', fontsize=9)

    
    for j in range(len(features), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Feature role vs TravelInsurance", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()

def detect_anomalies(df, z_thresh=3):
    """
    Detect anomalies in 'AnnualIncome' and 'FamilyMembers' using:
    - IQR method (Tukey fences)
    - Z-score method

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    z_thresh : float, default=3
        |Z-score| above which values are flagged as outliers.

    Returns
    -------
    list
        A list of anomaly summaries for each numeric column.
    """

    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    numeric_cols = ["AnnualIncome", "FamilyMembers"]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    results = []

    for col in numeric_cols:
        data = df[col].dropna()

        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        iqr_outliers = data[(data < lower) | (data > upper)]

        mean = data.mean()
        std = data.std()
        z_scores = (data - mean) / std
        z_outliers = data[abs(z_scores) > z_thresh]

        results.append([
            col,
            len(iqr_outliers),
            len(z_outliers),
            float(lower),
            float(upper),
            float(data.min()),
            float(data.max())
        ])

        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        sns.boxplot(x=data, color='skyblue')
        plt.title(f"{col} – Boxplot (Outliers shown)")

        plt.subplot(1, 2, 2)
        sns.histplot(data, kde=True, color='steelblue')
        plt.axvline(lower, color='red', linestyle='--', label='IQR lower')
        plt.axvline(upper, color='red', linestyle='--', label='IQR upper')
        plt.title(f"{col} – Histogram")
        plt.legend()

        plt.tight_layout()
        plt.show()

    outlier_df = pd.DataFrame(
        results,
        columns=[
            "Feature",
            "IQR_Outliers",
            "ZScore_Outliers",
            "IQR_LowerBound",
            "IQR_UpperBound",
            "MinValue",
            "MaxValue"
        ]
    )

    return outlier_df

def detect_binary_anomalies(df, binary_cols):
    """
    Check binary columns for anomalies (invalid values, imbalance, mapping).
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    binary_cols : list
        Columns expected to be binary (0/1 or Yes/No).
    
    Returns
    -------
    dict
        Anomaly report with counts, proportions, invalid values,
        mappings, and optional group rates.
    """

    df = df.copy()
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]  
    
    report = {}

    def to_binary(series):
        if series.dropna().nunique() <= 2:
            vals = series.dropna().unique().tolist()
            if set(vals).issubset({0, 1}):
                return series.astype(int), None

        
        uniques = series.dropna().unique()
        mapping = {val: i for i, val in enumerate(uniques)}
        mapped = series.map(mapping)

        return mapped, mapping

    for col in binary_cols:

        if col not in df.columns:
            raise KeyError(f"Column {col} not found in DataFrame.")

        original = df[col]
        mapped, mapping = to_binary(original)

        invalid_values = [v for v in original.unique() if pd.isna(v)]
        counts = original.value_counts()
        proportions = original.value_counts(normalize=True)

        imbalanced = proportions.min() < 0.05

        if "Employment Type" in df.columns:
            group_rates = mapped.groupby(df["Employment Type"]).mean()
        else:
            group_rates = None

        report[col] = {
            "counts": counts.to_dict(),
            "proportions": proportions.to_dict(),
            "invalid_values": invalid_values,
            "mapping": mapping,
            "imbalanced": imbalanced,
            "group_rates": group_rates.to_dict() if group_rates is not None else None
        }

    return report

def z_test_proportions(df, group_col, outcome_col, group1_val, group2_val, alpha=0.05):
    """
    Perform a Z-test for the difference in proportions between two groups.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    group_col : str
        Column defining the two comparison groups.
    outcome_col : str
        Binary outcome column (0/1).
    group1_val : Any
        Value in `group_col` defining group 1.
    group2_val : Any
        Value in `group_col` defining group 2.
    alpha : float, default=0.05
        Significance level for hypothesis testing.

    Returns
    -------
    dict
        {
            "p1": proportion in group 1,
            "p2": proportion in group 2,
            "z_stat": Z-statistic,
            "p_value": P-value,
            "ci": (ci_low, ci_high)
        }
    """

    g1 = df[df[group_col] == group1_val][outcome_col]
    g2 = df[df[group_col] == group2_val][outcome_col]

    p1 = g1.mean()
    p2 = g2.mean()

    n1 = len(g1)
    n2 = len(g2)

    se = np.sqrt((p1*(1-p1)/n1) + (p2*(1-p2)/n2))

    z_stat = (p1 - p2) / se
    p_value = 1 - norm.cdf(z_stat)  

    ci_low  = (p1 - p2) - norm.ppf(0.975) * se
    ci_high = (p1 - p2) + norm.ppf(0.975) * se

    print(f"\n📊 Z-test for Proportions: {group_col} vs {outcome_col}")
    print(f"Group 1 ({group1_val}) proportion: {p1:.4f}")
    print(f"Group 2 ({group2_val}) proportion: {p2:.4f}")
    print(f"Z-statistic: {z_stat:.4f}")
    print(f"P-value (one-tailed): {p_value:.4f}")
    print(f"95% CI for difference in proportions: [{ci_low:.4f}, {ci_high:.4f}]")

    if p_value < alpha:
        print(" Reject H0: Significant difference in proportions.")
    else:
        print(" Fail to Reject H0: No significant difference.")

    return {
        "p1": p1, "p2": p2,
        "z_stat": z_stat, "p_value": p_value,
        "ci": (ci_low, ci_high)
    }

def t_test_means(df, group_col, outcome_col, group1_val, group2_val, alpha=0.05):

    """
    Perform a two-sample t-test comparing the means of two groups.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    group_col : str
        Column containing the group labels.
    outcome_col : str
        Numeric column whose means are compared.
    group1_val :
        Value in `group_col` defining group 1.
    group2_val :
        Value in `group_col` defining group 2.
    alpha : float, default 0.05
        Significance level for hypothesis testing.

    Returns
    -------
    dict
        Dictionary containing:
        - "mean1", "mean2" : group means
        - "t_stat" : t-statistic
        - "p_value" : two-tailed p-value
        - "ci_low", "ci_high" : 95% confidence interval
        - "df" : Welch-Satterthwaite degrees of freedom
    """
    g1 = df[df[group_col] == group1_val][outcome_col]
    g2 = df[df[group_col] == group2_val][outcome_col]

    n1, n2 = len(g1), len(g2)
    mean1, mean2 = g1.mean(), g2.mean()
    var1, var2 = g1.var(ddof=1), g2.var(ddof=1)

    se = np.sqrt(var1/n1 + var2/n2)

    t_stat = (mean1 - mean2) / se

    df_w = (var1/n1 + var2/n2)**2 / ((var1**2)/((n1**2)*(n1-1)) + (var2**2)/((n2**2)*(n2-1)))

    p_value = 2 * (1 - t.cdf(abs(t_stat), df=df_w))

    t_crit = t.ppf(0.975, df=df_w)
    ci_low  = (mean1 - mean2) - t_crit * se
    ci_high = (mean1 - mean2) + t_crit * se

    print(f"\n📊 T-test for Means: {group_col} vs {outcome_col}")
    print(f"Group 1 ({group1_val}) mean: {mean1:.4f}")
    print(f"Group 2 ({group2_val}) mean: {mean2:.4f}")
    print(f"T-statistic: {t_stat:.4f}")
    print(f"P-value (two-tailed): {p_value:.4f}")
    print(f"95% CI for difference in means: [{ci_low:.4f}, {ci_high:.4f}]")

    if p_value < alpha:
        print(" Reject H0: Significant difference in means.")
    else:
        print(" Fail to Reject H0: No significant difference.")

    return {
        "mean1": mean1, "mean2": mean2,
        "t_stat": t_stat, "p_value": p_value,
        "ci": (ci_low, ci_high),
        "df": df_w
    }

def remove_duplicates(df: pd.DataFrame):
    """
    Remove duplicate rows and convert boolean columns to integers.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to clean.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with duplicates removed and boolean columns
        converted to integers.
    """

    df_copy = df.copy()
    original_rows = df_copy.shape[0]
    dup_count = df_copy.duplicated().sum()

    df_clean = df_copy.drop_duplicates().copy()
    cleaned_rows = df_clean.shape[0]
    removed = original_rows - cleaned_rows

    print(f"Rows before cleaning: {original_rows}")
    print(f" Duplicate rows found: {dup_count}")
    print(f" Duplicate rows removed: {removed}")
    bool_cols = df_clean.select_dtypes(include=["bool"]).columns.tolist()
    if bool_cols:
        print(f" Converting boolean columns to integers: {bool_cols}")
        for col in bool_cols:
            df_clean[col] = df_clean[col].astype(int)
    else:
        print("No boolean columns detected.")

    print(f"✔ Final cleaned shape: {df_clean.shape}")
    print("✔ DataFrame cleaned and ready for ML models.\n")

    return df_clean

def prepare_data(df, target_col="TravelInsurance", test_size=0.20, random_state=42):
    """
    Full ML data-preparation pipeline:
    1) Remove duplicates
    2) Identify numerical & categorical columns
    3) Encode boolean/category columns
    4) Train-test split
    5) Print summary
    
    Returns:
        df_clean, X_train, X_test, y_train, y_test, num_cols, cat_cols
    """

    print("\n### DATA PREPARATION SUMMARY\n")

    print(" Removing duplicate rows...\n")

    before = df.shape[0]
    df_clean = df.drop_duplicates().copy()
    after = df_clean.shape[0]
    removed = before - after

    print(f"• Before:  {before} rows")
    print(f"• After:   {after} rows")
    print(f"• Removed: {removed} duplicate rows\n")
    num_cols = df_clean.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df_clean.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)
    if target_col in cat_cols:
        cat_cols.remove(target_col)

    print(" Feature Types:")
    print(f"• Numerical Columns  ({len(num_cols)}): {num_cols}")
    print(f"• Categorical Columns ({len(cat_cols)}): {cat_cols}\n")

    print(" Encoding categorical features...\n")

    bool_cols = [c for c in cat_cols if df_clean[c].dtype == "bool"]
    if bool_cols:
        print(f"• Boolean columns encoded → integers: {bool_cols}")
        df_clean[bool_cols] = df_clean[bool_cols].astype(int)

    obj_cols = [c for c in cat_cols if df_clean[c].dtype == "object"]
    if obj_cols:
        print(f"• One-hot encoding applied to: {obj_cols}")
        df_clean = pd.get_dummies(df_clean, columns=obj_cols, drop_first=True)

    num_cols = df_clean.select_dtypes(include=["int64", "float64"]).columns.tolist()
    num_cols.remove(target_col)
    cat_cols = []  

    print("\n Train/Test Split...\n")

    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print("📦 Split Summary:")
    print(f"• X_train: {X_train.shape}")
    print(f"• X_test:  {X_test.shape}")
    print(f"• y_train: {y_train.shape}")
    print(f"• y_test:  {y_test.shape}\n")

    print("🔍 Sample of Cleaned Training Data:")
    display(X_train.head())

    return df_clean, X_train, X_test, y_train, y_test, num_cols, cat_cols

def build_top_models():
    """
    Returns a dictionary of the top ML models for classification.
    No tuning here – purely base versions.
    """
    models = {
    "Logistic Regression": Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500))
    ]),

    "Random Forest": RandomForestClassifier(n_estimators=300),

    "Extra Trees": ExtraTreesClassifier(n_estimators=300),

    "Gradient Boosting": GradientBoostingClassifier(),

    "KNN": Pipeline([
        ("scale", StandardScaler()),
        ("clf", KNeighborsClassifier())
    ]),

    "SVM": Pipeline([
        ("scale", StandardScaler()),
        ("clf", SVC(probability=True))
    ]),

    "Naive Bayes": GaussianNB(),
}

    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            eval_metric="logloss",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5
        )
    except ImportError:
        print(" XGBoost not installed — skipping.")

    return models

def train_models(models, X_train, y_train):
    """
    Trains all models from the given dictionary.
    Returns a dictionary of trained models.
    """

    trained = {}

    for name, model in models.items():
        print(f"🚀 Training model: {name}")
        model.fit(X_train, y_train)
        trained[name] = model

    print("\n✅ All models trained successfully.\n")
    return trained

def run_full_model_pipeline(df, target_col="TravelInsurance"):
    """
    COMPLETE ML PIPELINE (NO PLOTS):
        1) prepare_data()
        2) train baseline models
        3) tune each model (GridSearchCV)
        4) evaluate baseline & tuned versions on TRAIN + TEST
        5) return results (models, performance tables, X_test, y_test)
    """

    print("\n\n==========================")
    print("  PREPARE DATA")
    print("==========================\n")

    df_clean, X_train, X_test, y_train, y_test, num_cols, cat_cols = prepare_data(
        df, target_col=target_col
    )

    print("\n\n==========================")
    print("  BASELINE MODELS")
    print("==========================\n")

    base_models = build_top_models()
    baseline_trained = train_models(base_models, X_train, y_train)

    
    baseline_scores = []
    for name, model in baseline_trained.items():
        y_pred_test = model.predict(X_test)
        y_proba_test = (
            model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        )

        baseline_scores.append({
            "Model": name,
            "Test Accuracy": accuracy_score(y_test, y_pred_test),
            "Test Precision": precision_score(y_test, y_pred_test),
            "Test Recall": recall_score(y_test, y_pred_test),
            "Test F1": f1_score(y_test, y_pred_test),
            "Test ROC-AUC": roc_auc_score(y_test, y_proba_test)
                if y_proba_test is not None else None
        })

    baseline_df = pd.DataFrame(baseline_scores).sort_values("Test ROC-AUC", ascending=False)
    print("\n BASELINE PERFORMANCE:")
    display(baseline_df)

    print("\n\n==========================")
    print(" TUNING MODELS")
    print("==========================\n")

    tuned_models = {}
    tuned_scores = []

    
    param_grids = {
        "Logistic Regression": {
            "clf__C": [0.01, 0.1, 1, 10],
            "clf__penalty": ["l2"]
        },
        "Random Forest": {
            "n_estimators": [200, 400],
            "max_depth": [5, 10, None]
        },
        "Extra Trees": {
            "n_estimators": [200, 400],
            "max_depth": [5, 10, None]
        },
        "Gradient Boosting": {
            "learning_rate": [0.01, 0.05, 0.1],
            "n_estimators": [200, 300]
        },
        "KNN": {
            "clf__n_neighbors": [3, 5, 7, 11]
        },
        "SVM": {
            "clf__C": [0.1, 1, 10],
            "clf__kernel": ["rbf", "linear"]
        },
        "Naive Bayes": {},   
        "XGBoost": {
            "n_estimators": [200, 400],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.1]
        }
    }

    for name, model in base_models.items():
        print(f"🔍 Tuning {name}...")

        if name not in param_grids or len(param_grids[name]) == 0:
            print("➡️ No parameters to tune — using baseline version.")
            tuned_models[name] = baseline_trained[name]
            continue

        from sklearn.model_selection import StratifiedKFold, GridSearchCV

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        grid = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        cv=cv,
        scoring="f1",          # or 'roc_auc' for imbalanced data
        n_jobs=-1
    )
        grid.fit(X_train, y_train)      
        tuned_models[name] = grid.best_estimator_

        print(f"   Best ROC-AUC: {grid.best_score_:.4f}")
        print(f"   Best Params:  {grid.best_params_}")

    print("\n\n========================")
    print(" EVALUATE TUNED MODELS (TRAIN + TEST)")
    print("==========================\n")

    for name, model in tuned_models.items():

        
        y_pred_test = model.predict(X_test)
        y_proba_test = (
            model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        )

        
        y_pred_train = model.predict(X_train)
        y_proba_train = (
            model.predict_proba(X_train)[:, 1] if hasattr(model, "predict_proba") else None
        )

        tuned_scores.append({
            "Model": name,

            "Test Accuracy": accuracy_score(y_test, y_pred_test),
            "Test Precision": precision_score(y_test, y_pred_test),
            "Test Recall": recall_score(y_test, y_pred_test),
            "Test F1": f1_score(y_test, y_pred_test),
            "Test ROC-AUC": roc_auc_score(y_test, y_proba_test)
                if y_proba_test is not None else None,

            "Train Accuracy": accuracy_score(y_train, y_pred_train),
            "Train Precision": precision_score(y_train, y_pred_train),
            "Train Recall": recall_score(y_train, y_pred_train),
            "Train F1": f1_score(y_train, y_pred_train),
            "Train ROC-AUC": roc_auc_score(y_train, y_proba_train)
                if y_proba_train is not None else None
        })

    tuned_df = pd.DataFrame(tuned_scores)


    tuned_df = analyze_generalization(tuned_df,
                                  train_col="Train ROC-AUC",
                                  test_col="Test ROC-AUC")

    print("\n🔥 TUNED PERFORMANCE (TRAIN vs TEST + GENERALIZATION):")
    display(tuned_df)


    
    return {
    "baseline_models": baseline_trained,
    "tuned_models": tuned_models,
    "baseline_scores": baseline_df,
    "tuned_scores": tuned_df,
    "X_train": X_train,
    "y_train": y_train,
    "X_test": X_test,
    "y_test": y_test
    }

def plot_baseline_vs_tuned_roc(baseline_models, tuned_models, X_test, y_test):
    """
    Plots two separate ROC curve graphs:
      1) Baseline models
      2) Tuned models
    """
    plt.figure(figsize=(16, 6))
    plt.subplot(1, 2, 1)
    plt.title("Baseline Models ROC Curves")

    for name, model in baseline_models.items():
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            continue

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} ({auc_score:.3f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.title("Tuned Models ROC Curves")

    for name, model in tuned_models.items():
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            continue

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} ({auc_score:.3f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(fontsize=8)
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def analyze_generalization(df,
                           train_col="Train ROC-AUC",
                           test_col="Test ROC-AUC"):
    """
    Adds generalization diagnostics with realistic thresholds.

    New columns:
        - GenGap_ROC
        - GenScore
        - Generalization Status
    """

    df = df.copy()

    df["GenGap_ROC"] = df[train_col] - df[test_col]
    df["GenScore"] = df[test_col] - df["GenGap_ROC"].abs()

    def _label(row):
        train = row[train_col]
        test = row[test_col]
        gap = row["GenGap_ROC"]

        # 1) Weak models: both train & test low
        if test < 0.65 and train < 0.70:
            return "UNDERFIT / WEAK"

        # 2) Good generalization (realistic condition)
        if test >= 0.70 and abs(gap) <= 0.10:
            return "GOOD GENERALIZATION"

        # 3) Borderline
        if test >= 0.65 and abs(gap) <= 0.15:
            return "BORDERLINE"

        # 4) Overfit (train much higher than test)
        if gap > 0.15:
            return "HIGH OVERFIT"
        if gap > 0.10:
            return "OVERFIT"

        # Default case
        return "BORDERLINE"

    df["Generalization Status"] = df.apply(_label, axis=1)
    return df.sort_values("GenScore", ascending=False)

def build_weighted_ensemble(tuned_models, weights=None):
    """
    Build a weighted soft-voting ensemble from tuned models.

    Parameters
    ----------
    tuned_models : dict
        Dictionary of tuned models returned by your pipeline.
    weights : list or None
        Optional list of weights. If None, automatic weighting is used
        (based on each model's Test ROC-AUC inside tuned_scores if available).

    Returns
    -------
    ensemble : sklearn VotingClassifier
        A soft-voting weighted ensemble model.
    selected_models : dict
        Models included in the ensemble (for transparency).
    """

   
  
    selected = {
        "gbm": tuned_models.get("Gradient Boosting"),
        "xgb": tuned_models.get("XGBoost"),
        "svm": tuned_models.get("SVM"),
        "lr": tuned_models.get("Logistic Regression"),
    }

    
    selected = {name: model for name, model in selected.items() if model is not None}

   
    if weights is None:
       
        weights = []
        for name in selected.keys():
            if name in ("gbm", "xgb"):
                weights.append(3)
            elif name == "svm":
                weights.append(2)
            else:
                weights.append(1)

   
    ensemble = VotingClassifier(
        estimators=[(name, model) for name, model in selected.items()],
        voting="soft",
        weights=weights
    )

    return ensemble, selected

def evaluate_ensemble_model(ensemble, X_test, y_test):
    """
    Evaluate the ensemble: accuracy + ROC-AUC + predictions.
    """
    y_pred = ensemble.predict(X_test)
    y_proba = ensemble.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    metrics = {
        "Ensemble Accuracy": acc,
        "Ensemble ROC-AUC": auc
    }

    return metrics, y_pred, y_proba

def plot_ensemble_roc(ensemble, X_test, y_test):
    """
    Plot ROC curve for the ensemble model.
    """
    y_proba = ensemble.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label="Ensemble Model", linewidth=3)
    plt.plot([0, 1], [0, 1], "k--")
    plt.title("Ensemble ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(True)
    plt.show()

def evaluate_ensemble_generalization(ensemble, X_train, y_train, X_test, y_test):
    """
    Evaluate ensemble model generalization using ROC-AUC metrics.

    Computes:
    - Train ROC-AUC
    - Test ROC-AUC
    - GenGap (train–test gap)
    - GenScore (test adjusted for gap)
    - Generalization status label

    Returns
    -------
    dict
        Dictionary containing ROC-AUC results and generalization status.
    """

    y_pred_train = ensemble.predict(X_train)
    y_proba_train = ensemble.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, y_proba_train)

  
    y_pred_test = ensemble.predict(X_test)
    y_proba_test = ensemble.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, y_proba_test)

  
    gen_gap = train_auc - test_auc
    gen_score = test_auc - abs(gen_gap)

    
    if test_auc < 0.65 and train_auc < 0.70:
        status = "UNDERFIT / WEAK"
    elif test_auc >= 0.70 and abs(gen_gap) <= 0.10:
        status = "GOOD GENERALIZATION"
    elif test_auc >= 0.65 and abs(gen_gap) <= 0.15:
        status = "BORDERLINE"
    elif gen_gap > 0.15:
        status = "HIGH OVERFIT"
    elif gen_gap > 0.10:
        status = "OVERFIT"
    else:
        status = "BORDERLINE"

   
    results = {
        "Train ROC-AUC": train_auc,
        "Test ROC-AUC": test_auc,
        "GenGap": gen_gap,
        "GenScore": gen_score,
        "Generalization Status": status
    }

    return results

def compare_model_parameters(baseline_models, tuned_models):
    """
    Creates a comparison table of baseline vs tuned model parameters.

    Returns:
        DataFrame with:
        - model name
        - baseline params
        - tuned params
        - changed parameters only
    """

    rows = []

    for name in baseline_models.keys():
        base = baseline_models[name]
        tuned = tuned_models[name]

        try:
            base_params = base.get_params()
            tuned_params = tuned.get_params()
        except:
            base_params = {}
            tuned_params = {}

        
        changed = {}
        for p in tuned_params.keys():
            if p in base_params and base_params[p] != tuned_params[p]:
                changed[p] = {
                    "baseline": base_params[p],
                    "tuned": tuned_params[p]
                }

        rows.append({
            "Model": name,
            "Baseline Params": base_params,
            "Tuned Params": tuned_params,
            "Changed Params Only": changed
        })

    return pd.DataFrame(rows)

def explode_param_changes(param_df):
    """
    Expand changed model parameters into a flat table.

    Returns a DataFrame with one row per changed parameter.
    """

    rows = []

    for _, row in param_df.iterrows():
        model = row["Model"]
        changed = row["Changed Params Only"]

        for p, vals in changed.items():
            rows.append({
                "Model": model,
                "Parameter": p,
                "Baseline": vals["baseline"],
                "Tuned": vals["tuned"]
            })

    return pd.DataFrame(rows)

def add_cross_features(df):
    """
    Create engineered cross-features that combine income, age, behavior,
    and categorical attributes to strengthen predictive signal for the
    TravelInsurance model.

    Returns
    -------
    pd.DataFrame
        Original dataframe with new engineered feature columns added.
    """

    
    df = df.copy()

    df["HighIncome"] = (df["AnnualIncome"] > 1_300_000).astype(int)
    df["VeryHighIncome"] = (df["AnnualIncome"] > 1_500_000).astype(int)
    df["IncomePerFamilyMember"] = df["AnnualIncome"] / df["FamilyMembers"]
    df["Income_Age_Interaction"] = df["AnnualIncome"] * df["Age"]
    df["Age25_34"] = df["Age"].between(25, 34).astype(int)

    df["AgeBucket"] = pd.cut(
        df["Age"],
        bins=[24, 27, 30, 34],
        labels=["25-27", "28-30", "31-34"],
        include_lowest=True
    )

    df["AgeBucket"] = df["AgeBucket"].astype(str)
    df["FrequentFlyer_Abroad"] = df["FrequentFlyer"] * df["EverTravelledAbroad"]
    df["Flyer_Graduate"] = df["FrequentFlyer"] * df["GraduateOrNot"]
    df["Chronic_Flyer"] = df["ChronicDiseases"] * df["FrequentFlyer"]
    df["Chronic_Abroad"] = df["ChronicDiseases"] * df["EverTravelledAbroad"]

    if "Employment Type_Private Sector/Self Employed" in df.columns:
        df["Private_Graduate"] = (
            df["Employment Type_Private Sector/Self Employed"] * df["GraduateOrNot"]
        )
        df["Private_HighIncome"] = (
            df["Employment Type_Private Sector/Self Employed"] * df["HighIncome"]
        )
    else:
        df["Private_Graduate"] = 0
        df["Private_HighIncome"] = 0

    df["HighIncome_Age25_34"] = df["HighIncome"] * df["Age25_34"]

    return df
