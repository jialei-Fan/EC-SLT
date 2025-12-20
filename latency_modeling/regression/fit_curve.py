import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
def remove_outliers_iqr(df, column="latency", k=0.5):
    """
    Remove outliers using IQR method.
    """
    q1 = df[column].quantile(0.1)
    q3 = df[column].quantile(0.9)
    iqr = q3 - q1

    lower = q1
    upper = q3

    return df[(df[column] >= lower) & (df[column] <= upper)]

def fit_curve(csv_path, fig_path, json_path, title, degree=2):
    """
    Fit latency = f(T) using polynomial regression.
    CSV must contain columns: [T, latency]
    """

    df = pd.read_csv(csv_path)
    # df = remove_outliers_iqr(df, column="latency", k=1.5)
    # ===== 原始变量 =====
    X = df[["T"]].values
    y = df["latency"].values

    # ===== 多项式回归 =====
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("lr", LinearRegression(fit_intercept=True))
    ])

    model.fit(X, y)
    y_pred = model.predict(X)

    # ===== 模型评估 =====
    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    mae = mean_absolute_error(y, y_pred)

    # ===== 生成回归曲线 =====
    t = np.linspace(df["T"].min(), df["T"].max(), 200).reshape(-1, 1)
    y_curve = model.predict(t)

    plt.figure(figsize=(6, 4))
    plt.scatter(
        df["T"],
        df["latency"] * 1000,
        s=15,
        alpha=0.7,
        label="Measured"
    )
    plt.plot(
        t,
        y_curve * 1000,
        linewidth=2,
        label="Regression"
    )

    plt.xlabel("Temporal length T")
    plt.ylabel("Latency (ms)")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()

    # ===== 自动生成回归方程 =====
    poly = model.named_steps["poly"]
    lr = model.named_steps["lr"]

    feature_names = poly.get_feature_names_out(["T"])

    equation_terms = []
    for coef, name in zip(lr.coef_, feature_names):
        if abs(coef) > 1e-10:
            equation_terms.append(f"{coef:.3e}·{name}")

    equation = (
        "latency = "
        + f"{lr.intercept_:.3e}"
        + (" + " + " + ".join(equation_terms) if equation_terms else "")
    )

    # ===== 保存结果 =====
    result = {
        "model": "Polynomial Regression (Temporal)",
        "degree": degree,
        "equation": equation,
        "metrics": {
            "r2": float(r2),
            "mse": float(mse),
            "mae": float(mae)
        }
    }

    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    print(equation)
from pathlib import Path

def main():
    # ===== 直接写死路径 =====
    save_root = Path("latency_modeling/results/cuda")

    raw_dir = save_root / "raw"
    fig_dir = save_root / "figures"
    reg_dir = save_root / "regression"

    raw_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    reg_dir.mkdir(parents=True, exist_ok=True)

    stage_name = "sign_embedding"
    device = "cuda"

    csv_path = raw_dir / f"{stage_name}.csv"
    fig_path = fig_dir / f"{stage_name}_T_regression.png"
    json_path = reg_dir / f"{stage_name}_regression.json"

    title = f"{stage_name} Latency Regression ({device.upper()})"
    degree = 2

    fit_curve(
        csv_path=csv_path,
        fig_path=fig_path,
        json_path=json_path,
        title=title,
        degree=degree
    )

if __name__ == "__main__":
    main()