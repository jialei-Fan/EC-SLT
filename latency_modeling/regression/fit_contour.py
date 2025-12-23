import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def fit_contour(csv_path, fig_path, json_path, title, degree=2):
    df = pd.read_csv(csv_path)

    # 原始变量
    X = df[["T", "HW"]].values
    y = df["latency"].values

    # 多项式回归（自动包含 T, HW, T^2, T*HW, HW^2）
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=True)),
        ("lr", LinearRegression())
    ])

    model.fit(X, y)
    y_pred = model.predict(X)

    # ===== 模型评估 =====
    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    mae = mean_absolute_error(y, y_pred)

    # ===== 生成“模型图”（预测平面）=====
    t = np.linspace(df["T"].min(), df["T"].max(), 80)
    hw = np.linspace(df["HW"].min(), df["HW"].max(), 100)
    Tm, HWm = np.meshgrid(t, hw)

    Z = model.predict(np.c_[Tm.ravel(), HWm.ravel()])
    Z = Z.reshape(Tm.shape)

    plt.figure(figsize=(7, 5))
    cs = plt.contourf(Tm, HWm, Z, levels=30)
    plt.colorbar(cs, label="Predicted latency (s)")
    plt.scatter(df["T"], df["HW"], c="red", s=3, label="Measured")
    plt.xlabel("T")
    plt.ylabel("HW")
    plt.title(title)
    plt.legend()
    plt.savefig(fig_path)
    plt.close()

    # # ===== 自动生成“方程字符串” =====
    # poly = model.named_steps["poly"]
    # lr = model.named_steps["lr"]
    # feature_names = poly.get_feature_names_out(["T", "HW"])

    # equation_terms = []
    # for coef, name in zip(lr.coef_, feature_names):
    #     if abs(coef) > 1e-8:
    #         equation_terms.append(f"{coef:.3e}·{name}")

    # equation = "latency = " + f"{lr.intercept_:.3e} + " + " + ".join(equation_terms)

    # # ===== 保存结果 =====
    # result = {
    #     "model": "Polynomial Regression",
    #     "degree": degree,
    #     "equation": equation,
    #     "metrics": {
    #         "r2": float(r2),
    #         "mse": float(mse),
    #         "mae": float(mae)
    #     }
    # }

    # with open(json_path, "w") as f:
    #     json.dump(result, f, indent=2)

    # print(equation)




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

    stage_name = "resnet"
    device = "cuda"

    csv_path = raw_dir / f"{stage_name}.csv"
    fig_path = fig_dir / f"{stage_name}.png"
    json_path = reg_dir / f"{stage_name}_regression1.json"

    title = f"{stage_name} Latency Regression ({device.upper()})"
    degree = 2

    fit_contour(
        csv_path=csv_path,
        fig_path=fig_path,
        json_path=json_path,
        title=title,
        degree=degree
    )

if __name__ == "__main__":
    main()
