"""
utils/gpu_check.py
------------------
Перевіряє наявність та стан GPU перед запуском.
Запускай окремо щоб переконатись що CUDA працює.

Usage:
    python utils/gpu_check.py
"""

import sys


def check_gpu() -> dict:
    """Повна перевірка GPU та CUDA."""
    results = {}

    # ── PyTorch ──────────────────────────────────────────────
    try:
        import torch
        results["pytorch_version"]   = torch.__version__
        results["cuda_available"]    = torch.cuda.is_available()
        results["cuda_version"]      = torch.version.cuda

        if torch.cuda.is_available():
            results["gpu_count"]   = torch.cuda.device_count()
            results["gpu_name"]    = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            results["vram_total"]  = props.total_memory // 1024 // 1024
            results["cuda_cores"]  = props.multi_processor_count
            results["compute_cap"] = f"{props.major}.{props.minor}"

            # Benchmark: простий тензорний тест
            x = torch.randn(1000, 1000, device="cuda")
            y = torch.mm(x, x.T)
            del x, y
            torch.cuda.empty_cache()
            results["gpu_compute_test"] = "✅ PASSED"
        else:
            results["gpu_compute_test"] = "❌ GPU недоступний"

    except ImportError:
        results["error"] = "❌ PyTorch не встановлений! pip install torch"
        return results

    # ── Mixed Precision ───────────────────────────────────────
    if torch.cuda.is_available():
        try:
            from torch.cuda.amp import autocast, GradScaler
            scaler = GradScaler()
            with autocast():
                x = torch.randn(100, 100, device="cuda")
                y = torch.mm(x, x.T)
            results["mixed_precision"] = "✅ FP16 підтримується"
        except Exception as e:
            results["mixed_precision"] = f"⚠️  {e}"

    # ── cuDNN ─────────────────────────────────────────────────
    if torch.cuda.is_available():
        results["cudnn_version"]   = torch.backends.cudnn.version()
        results["cudnn_enabled"]   = torch.backends.cudnn.enabled
        results["cudnn_benchmark"] = torch.backends.cudnn.benchmark

    return results


def print_report(results: dict) -> None:
    """Виводить красивий звіт."""
    print("\n" + "="*55)
    print("  🖥️  GPU VERIFICATION REPORT")
    print("="*55)

    icons = {
        "pytorch_version":   ("🔵 PyTorch Version",    ""),
        "cuda_available":    ("🔵 CUDA Available",      ""),
        "cuda_version":      ("🔵 CUDA Version",        ""),
        "gpu_count":         ("🟢 GPU Count",           ""),
        "gpu_name":          ("🟢 GPU Name",            ""),
        "vram_total":        ("🟢 VRAM Total",          "MB"),
        "cuda_cores":        ("🟢 SM Count",            ""),
        "compute_cap":       ("🟢 Compute Capability",  ""),
        "gpu_compute_test":  ("🧪 Compute Test",        ""),
        "mixed_precision":   ("🧪 Mixed Precision",     ""),
        "cudnn_version":     ("🔵 cuDNN Version",       ""),
        "cudnn_enabled":     ("🔵 cuDNN Enabled",       ""),
    }

    for key, (label, unit) in icons.items():
        if key in results:
            val = results[key]
            suffix = f" {unit}" if unit else ""
            print(f"  {label:<30} {val}{suffix}")

    if "error" in results:
        print(f"\n  ❌ ERROR: {results['error']}")

    print("="*55)

    # ── Рекомендації ───────────────────────────────────────────
    print("\n  📋 РЕКОМЕНДАЦІЇ ДЛЯ RTX 3050 (4GB):")
    print("  • batch_size = 256")
    print("  • mixed_precision = True (FP16)")
    print("  • buffer_size = 500_000")
    print("  • torch.backends.cudnn.benchmark = True")
    print()


def setup_optimal_gpu_settings() -> str:
    """
    Налаштовує оптимальні параметри GPU і повертає device string.
    Викликати один раз на початку тренування.
    """
    import torch

    if not torch.cuda.is_available():
        print("⚠️  GPU недоступний, використовую CPU")
        return "cpu"

    # cuDNN auto-tuner — оптимізує convolutional операції
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False  # Трохи швидше

    # Детермінований режим (вмикай для reproducibility під час debug)
    # torch.backends.cudnn.deterministic = True
    # torch.manual_seed(42)

    device = "cuda"
    print(f"✅ GPU налаштований: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory // 1024 // 1024} MB")

    return device


if __name__ == "__main__":
    results = check_gpu()
    print_report(results)

    if results.get("cuda_available"):
        print("✅ Все готово! GPU працює коректно.\n")
        sys.exit(0)
    else:
        print("❌ GPU не знайдений. Перевір драйвери та PyTorch CUDA.\n")
        print("Встанови PyTorch з CUDA:")
        print("pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121\n")
        sys.exit(1)