"""Запуск трёх пунктов лабораторной по порядку."""
import p1_scaling
import p2_clustering
import p3_experiments

if __name__ == "__main__":
    for module in [p1_scaling, p2_clustering, p3_experiments]:
        print(f"\n--- {module.__name__} ---", flush=True)
        module.main()
