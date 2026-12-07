import os

import logging

import knime.extension as knext
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

LOGGER = logging.getLogger(__name__)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ICONS_PATH = os.path.join(CURRENT_DIR, "..", "icons")


@knext.node(
    name="VIF & TOL",  
    node_type=knext.NodeType.MANIPULATOR,
    icon_path=os.path.join(ICONS_PATH, "viftol.png"),
    category="/",
)
@knext.input_table(
    name="Input Data",
    description="Any input table. Select numeric columns to compute VIF/TOL.",
)
@knext.output_table(
    name="VIF/TOL Table",
    description="Feature-level VIF and TOL (1/VIF).",
)
class VIFNode:
    r"""Computes Variance Inflation Factor (VIF) and Tolerance (TOL) for selected numeric predictors.

    This node evaluates multicollinearity among independent variables in a linear regression context.
    For each selected numeric variable, it fits an auxiliary Ordinary Least Squares (OLS) regression
    against all other predictors (including an intercept) and computes:

    - **VIF:** 1 / (1 - R^2), measuring how much the variance of an estimated regression coefficient increases due to collinearity.
    - **TOL (Tolerance):** 1 / VIF = 1 - R^2, representing the proportion of variance in the predictor not explained by the remaining predictors.

    **Interpretation Guidelines:**
    - **VIF < 5 (TOL > 0.2):** Low to moderate multicollinearity (generally acceptable).
    - **5 <= VIF < 10:** Moderate to high multicollinearity; warrants further investigation.
    - **VIF >= 10 (TOL <= 0.1):** Severe multicollinearity that may destabilize coefficient estimates.

    *Note:* Missing values are dropped listwise prior to calculation, and constant (zero-variance) columns are automatically excluded.
    """
    selected_columns = knext.MultiColumnParameter(
        label="Columns for VIF/TOL",
        description="Select predictors. If empty, all numeric columns are used.",
        port_index=0,
    )

    def configure(self, configure_context, input_schema_1):
        return knext.Schema.from_columns(
            [
                knext.Column(knext.string(), "Feature"),
                knext.Column(knext.double(), "VIF"),
                knext.Column(knext.double(), "TOL"),
            ]
        )

    def execute(self, exec_context, input_1):
        df = input_1.to_pandas()

        chosen = list(self.selected_columns) if self.selected_columns else []
        if len(chosen) == 0:
            chosen = df.select_dtypes(include=["number"]).columns.tolist()

        if len(chosen) < 2:
            raise ValueError(
                "VIF/TOL requires at least 2 numeric columns. "
                "Select ≥2 columns (or ensure the input has ≥2 numeric columns)."
            )

        X = df[chosen].copy().dropna()

        if X.shape[0] < 2:
            raise ValueError("Not enough rows after removing missing values (dropna).")

        # remove constant columns (variance 0)
        constant_cols = X.nunique(dropna=True)[lambda s: s <= 1].index.tolist()
        if constant_cols:
            X = X.drop(columns=constant_cols)

        if X.shape[1] < 2:
            raise ValueError(
                "After removing constant columns, fewer than 2 columns remain. "
                "Select different columns."
            )

        X_const = sm.add_constant(X, has_constant="add")

        rows = []
        for i, col in enumerate(X_const.columns):
            if col == "const":
                continue
            try:
                vif = float(variance_inflation_factor(X_const.values, i))
            except Exception:
                vif = float("inf")
            tol = 1.0 / vif if np.isfinite(vif) and vif != 0 else 0.0
            rows.append((col, vif, tol))

        out = pd.DataFrame(rows, columns=["Feature", "VIF", "TOL"])
        return knext.Table.from_pandas(out)


@knext.node(
    name="Eigenvalues & Condition Index (CN)",
    node_type=knext.NodeType.MANIPULATOR,
    icon_path=os.path.join(ICONS_PATH, "eigenvalues.png"),
    category="/",
)
@knext.input_table(
    name="Input Data",
    description="Select ONLY the predictor variables (independent variables).",
)
@knext.output_table(
    name="Eigenvalues/CN Table",
    description="Standard collinearity diagnostics (Dimension, Eigenvalue, Condition Index).",
)
class EigenvaluesCNNode:
    r"""Computes Eigenvalues and Condition Indices (CN) to diagnose multicollinearity in predictor matrices.

    This node performs spectral collinearity diagnostics on the scaled design matrix of independent variables
    (including an intercept term), aligned with standard statistical software methodologies (such as IBM SPSS).

    **Methodology:**
    1. Prepends a constant intercept column of ones to the selected numeric predictors (after listwise deletion of missing values).
    2. Scales each column to unit length (Euclidean norm).
    3. Computes the eigenvalues of the scaled cross-product matrix X'X, sorted in descending order.
    4. Calculates the **Condition Index** for each dimension i as CN_i = sqrt(max_eigenvalue / eigenvalue_i).

    **Interpretation Guidelines:**
    - **CN < 15:** No serious collinearity issues.
    - **15 <= CN <= 30:** Moderate multicollinearity.
    - **CN > 30:** Strong/severe multicollinearity indicating near-linear dependencies among predictors.
    """
    selected_columns = knext.MultiColumnParameter(
        label="Predictor Columns",
        description="Select the independent variables. DO NOT select the target (sales).",
        port_index=0,
    )

    def configure(self, configure_context, input_schema_1):
        
        return knext.Schema.from_columns(
            [
                knext.Column(knext.int64(), "Dimension"),
                knext.Column(knext.double(), "Eigenvalue"),
                knext.Column(knext.double(), "Condition_Index"),
            ]
        )

    def execute(self, exec_context, input_1):
        df = input_1.to_pandas()
        
        
        chosen = list(self.selected_columns) if self.selected_columns else df.select_dtypes(include=[np.number]).columns.tolist()
        X = df[chosen].copy().dropna()



        X.insert(0, 'Intercept', 1.0)


        X_vals = X.values
        norms = np.sqrt(np.sum(X_vals**2, axis=0))
        X_scaled = X_vals / norms


        xtx = np.dot(X_scaled.T, X_scaled)
        eigvals = np.linalg.eigvals(xtx)
        

        eigvals = np.sort(eigvals)[::-1]


        max_eig = eigvals[0]
        cond_index = np.sqrt(max_eig / eigvals)

        out = pd.DataFrame({
            "Dimension": [i + 1 for i in range(len(eigvals))],
            "Eigenvalue": eigvals.astype(float),
            "Condition_Index": cond_index.astype(float)
        })

        return knext.Table.from_pandas(out)

@knext.node(
    name="DFFITS (Influence Diagnostics)",
    node_type=knext.NodeType.MANIPULATOR,
    icon_path=os.path.join(ICONS_PATH, "dffits.png"),
    category="/",
)
@knext.input_table(
    name="Input Data",
    description="Any input table. Select target and predictor columns for OLS and DFFITS computation.",
)
@knext.output_table(
    name="DFFITS Table",
    description="Observation-level DFFITS, threshold and flag (sorted by absolute DFFITS).",
)
class DFFITSNode:
    r"""Fits an OLS regression model and computes DFFITS influence diagnostics for each observation.

    DFFITS measures how much the predicted value for observation i changes when that specific
    observation is excluded from the Ordinary Least Squares (OLS) model fit, scaled by the standard error
    of the prediction.

    **Outputs & Thresholds:**
    - **DFFITS_Score:** Signed DFFITS value for each observation.
    - **Abs_DFFITS:** Absolute magnitude |DFFITS_i| (results are sorted descending by this column).
    - **Critical_Threshold:** Size-adjusted cutoff computed as 2 * sqrt(p / n), where p is the number of model parameters (including intercept) and n is the sample size.
    - **Influence_Status:** Flags observations exceeding the critical threshold as High Influence, and others as Normal.
    """
    target_column = knext.ColumnParameter(
        label="Target (dependent variable)",
        description="Select the dependent variable (numeric).",
        port_index=0,
    )

    feature_columns = knext.MultiColumnParameter(
        label="Predictors (independent variables)",
        description="Select predictor columns. If empty, all numeric columns except target are used.",
        port_index=0,
    )

    def configure(self, configure_context, input_schema_1):
        return knext.Schema.from_columns(
            [
                knext.Column(knext.string(), "Row_Index"),
                knext.Column(knext.double(), "DFFITS_Score"),
                knext.Column(knext.double(), "Abs_DFFITS"),
                knext.Column(knext.double(), "Critical_Threshold"),
                knext.Column(knext.string(), "Influence_Status"),
            ]
        )

    def execute(self, exec_context, input_1):
        df = input_1.to_pandas()

        out_columns = [
            "Row_Index",
            "DFFITS_Score",
            "Abs_DFFITS",
            "Critical_Threshold",
            "Influence_Status",
        ]

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        target = self.target_column
        if target is None or target not in df.columns:
            if not numeric_cols:
                raise ValueError("No numeric columns available to use as target.")
            target = numeric_cols[0]

        raw_features = list(self.feature_columns) if self.feature_columns else []
        features = [
            col for col in raw_features
            if col is not None and col in df.columns and col != target
        ]

        if not features:
            features = [col for col in numeric_cols if col != target]

        selected_cols = [target] + features
        data = df[selected_cols].copy()

        for col in selected_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        data = data.dropna()

        if data.empty:
            return knext.Table.from_pandas(pd.DataFrame(columns=out_columns))

        y = data[target]

        if features:
            X = data[features]
        else:
            X = pd.DataFrame(index=data.index)

        X_const = sm.add_constant(X, has_constant="add")

        model = sm.OLS(y, X_const).fit()
        influence = model.get_influence()
        dffits_values = influence.dffits[0]

        n = len(data)
        p = X_const.shape[1]
        threshold = 2 * np.sqrt(p / n) if n > 0 else np.nan

        out = pd.DataFrame({
            "Row_Index": data.index.astype(str),
            "DFFITS_Score": dffits_values,
            "Abs_DFFITS": np.abs(dffits_values),
            "Critical_Threshold": threshold,
        })

        out["Influence_Status"] = np.where(
            out["Abs_DFFITS"] > threshold,
            "High Influence",
            "Normal"
        )

        out = out.sort_values("Abs_DFFITS", ascending=False).reset_index(drop=True)

        return knext.Table.from_pandas(out)



@knext.node(
    name="DFBETAS (Influence Diagnostics)",
    node_type=knext.NodeType.MANIPULATOR,
    icon_path=os.path.join(ICONS_PATH, "dfbetas.png"),
    category="/",
)
@knext.input_table(
    name="Input Data",
    description="Any input table. Select target and predictor columns for OLS and DFBETAS computation.",
)
@knext.output_table(
    name="DFBETAS Table",
    description="Observation-parameter DFBETA values, threshold and flag (sorted by absolute DFBETA).",
)
class DFBETASNode:
    r"""Fits an OLS regression model and computes DFBETAS influence diagnostics for each observation and parameter.

    DFBETAS measures the standardized difference in each estimated regression coefficient
    (including the intercept) when observation i is omitted from the Ordinary Least Squares (OLS) estimation.
    The output is reshaped into a long format pairing every observation (Original_Row_ID) with each model parameter (Variable_Name).

    **Outputs & Thresholds:**
    - **DFBETA_Value:** Signed standardized change in the parameter estimate.
    - **Abs_DFBETA:** Absolute magnitude |DFBETA_ij| (results are sorted descending by this column).
    - **Threshold_Limit:** Size-adjusted cutoff computed as 2 / sqrt(n), where n is the number of valid observations.
    - **Influence_Flag:** Flags observation-parameter pairs exceeding the threshold as HIGH, and others as Normal.
    """

    target_column = knext.ColumnParameter(
        label="Target (dependent variable)",
        description="Select the dependent variable (numeric).",
        port_index=0,
    )

    feature_columns = knext.MultiColumnParameter(
        label="Predictors (independent variables)",
        description="Select predictor columns. If empty, all numeric columns except target are used.",
        port_index=0,
    )

    def configure(self, configure_context, input_schema_1):
        return knext.Schema.from_columns(
            [
                knext.Column(knext.string(), "Original_Row_ID"),
                knext.Column(knext.string(), "Variable_Name"),
                knext.Column(knext.double(), "DFBETA_Value"),
                knext.Column(knext.double(), "Abs_DFBETA"),
                knext.Column(knext.double(), "Threshold_Limit"),
                knext.Column(knext.string(), "Influence_Flag"),
            ]
        )

    def execute(self, exec_context, input_1):
        df = input_1.to_pandas()

        out_columns = [
            "Original_Row_ID",
            "Variable_Name",
            "DFBETA_Value",
            "Abs_DFBETA",
            "Threshold_Limit",
            "Influence_Flag",
        ]

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        target = self.target_column
        if target is None or target not in df.columns:
            if not numeric_cols:
                raise ValueError("No numeric columns available to use as target.")
            target = numeric_cols[0]

        raw_features = list(self.feature_columns) if self.feature_columns else []
        features = [
            col for col in raw_features
            if col is not None and col in df.columns and col != target
        ]

        if not features:
            features = [col for col in numeric_cols if col != target]

        selected_cols = [target] + features
        data = df[selected_cols].copy()

        for col in selected_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        data = data.dropna()

        if data.empty:
            return knext.Table.from_pandas(pd.DataFrame(columns=out_columns))

        if len(features) == 0:
            raise ValueError("At least one predictor column is required for DFBETAS.")

        if data.shape[0] < len(features) + 2:
            raise ValueError("Insufficient data points for the number of predictors.")

        y = data[target]
        X = data[features]

        X_const = sm.add_constant(X, has_constant="add")
        model = sm.OLS(y, X_const).fit()

        influence = model.get_influence()
        dfbetas_matrix = influence.dfbetas
        param_names = list(model.params.index)

        dfbetas_df = pd.DataFrame(dfbetas_matrix, columns=param_names)
        dfbetas_df.insert(0, "Original_Row_ID", data.index.astype(str))

        out = dfbetas_df.melt(
            id_vars="Original_Row_ID",
            var_name="Variable_Name",
            value_name="DFBETA_Value"
        )

        n = len(data)
        calc_threshold = 2 / np.sqrt(n)

        out["Abs_DFBETA"] = out["DFBETA_Value"].abs()
        out["Threshold_Limit"] = calc_threshold
        out["Influence_Flag"] = np.where(
            out["Abs_DFBETA"] > calc_threshold,
            "HIGH",
            "Normal"
        )

        out = out.sort_values("Abs_DFBETA", ascending=False).reset_index(drop=True)

        return knext.Table.from_pandas(out)

