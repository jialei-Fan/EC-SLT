import pandas as pd
from tqdm import tqdm
from pathlib import Path
import sys
import importlib.util
from .timer import measure_latency
import matplotlib.pyplot as plt
def sweep_T_HW(module_fn, T_list, resolution_list, device, stage_name, save_root=None):
    results = []

    pbar = tqdm(
        total=len(T_list) * len(resolution_list),
        desc=f"{stage_name} latency sweep ({device})"
    )

    for T in T_list:
        for H, W in resolution_list:
            HW = H * W

            forward_fn = module_fn(T, H, W, device)
            latency = measure_latency(forward_fn, device)

            results.append({
                "stage": stage_name,
                "T": T,
                "H": H,
                "W": W,
                "HW": HW,
                "latency": latency
            })

            pbar.set_postfix({"T": T, "HW": HW, "lat(ms)": f"{latency*1000:.2f}"})
            pbar.update(1)

    pbar.close()
    df = pd.DataFrame(results)
    
    # 如果提供了 save_root，则生成回归图像和方程
    if save_root is not None:
        # 动态导入 fit_contour，避免相对导入问题
        try:
            # 尝试相对导入
            from ..regression.fit_contour import fit_contour
        except (ValueError, ImportError):
            # 如果相对导入失败，使用绝对导入
            benchmark_dir = Path(__file__).resolve().parent
            latency_modeling_dir = benchmark_dir.parent
            regression_dir = latency_modeling_dir / "regression"
            fit_contour_path = regression_dir / "fit_contour.py"
            
            spec = importlib.util.spec_from_file_location("fit_contour", fit_contour_path)
            fit_contour_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fit_contour_module)
            fit_contour = fit_contour_module.fit_contour
        
        csv_path = Path(save_root) / "raw" / f"{stage_name}.csv"
        fig_path = Path(save_root) / "figures" / f"{stage_name}_contour.png"
        json_path = Path(save_root) / "regression" / f"{stage_name}_regression.json"
        
        # 确保目录存在
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 保存 CSV（如果还没有保存）
        df.to_csv(csv_path, index=False)
        
        # 生成回归图像和方程
        title = f"{stage_name} Latency Contour ({device.upper()})"
        fit_contour(str(csv_path), str(fig_path), str(json_path), title)
        print(f"[{stage_name}] 回归图像已保存: {fig_path}")
        print(f"[{stage_name}] 回归方程已保存: {json_path}")
    
    return df
def sweep_T_only(
    module_fn,
    T_list,
    device,
    stage_name,
    save_root=None,
):
    """
    Sweep latency w.r.t temporal length T only.
    Used for temporal-only stages such as temporal_conv.
    """

    results = []

    pbar = tqdm(
        total=len(T_list),
        desc=f"{stage_name} latency sweep ({device})"
    )

    for T in T_list:
        forward_fn = module_fn(T, device)
        latency = measure_latency(forward_fn, device)

        results.append({
            "stage": stage_name,
            "T": T,
            "latency": latency
        })

        pbar.set_postfix({
            "T": T,
            "lat(ms)": f"{latency * 1000:.3f}"
        })
        pbar.update(1)

    pbar.close()

    df = pd.DataFrame(results)

    # ================= 回归 & 保存 =================
    if save_root is not None:
        save_root = Path(save_root)

        # ---- 动态导入 fit_curve（与 sweep_T_HW 风格一致）----
        try:
            from ..regression.fit_curve import fit_curve
        except (ValueError, ImportError):
            benchmark_dir = Path(__file__).resolve().parent
            latency_modeling_dir = benchmark_dir.parent
            regression_dir = latency_modeling_dir / "regression"
            fit_curve_path = regression_dir / "fit_curve.py"

            spec = importlib.util.spec_from_file_location(
                "fit_curve", fit_curve_path
            )
            fit_curve_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fit_curve_module)
            fit_curve = fit_curve_module.fit_curve

        raw_dir = save_root / "raw"
        fig_dir = save_root / "figures"
        reg_dir = save_root / "regression"

        raw_dir.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)
        reg_dir.mkdir(parents=True, exist_ok=True)

        csv_path = raw_dir / f"{stage_name}.csv"
        fig_path = fig_dir / f"{stage_name}_T_regression.png"
        json_path = reg_dir / f"{stage_name}_regression.json"

        # 保存 CSV
        df.to_csv(csv_path, index=False)

        # ---- 使用 fit_curve 做 1D temporal 回归 ----
        title = f"{stage_name} Latency Regression ({device.upper()})"
        fit_curve(
            str(csv_path),
            str(fig_path),
            str(json_path),
            title
        )

        print(f"[{stage_name}] CSV saved to: {csv_path}")
        print(f"[{stage_name}] Regression figure saved to: {fig_path}")
        print(f"[{stage_name}] Regression equation saved to: {json_path}")

    return df
