"""Запуск всех пунктов лабораторной №4 по порядку."""
import p1_split
import p2_scaling
import p3_train
import p4_test
import p5_experiments

if __name__ == "__main__":
    for module in [p1_split, p2_scaling, p3_train, p4_test, p5_experiments]:
        print(f"\n--- {module.__name__} ---", flush=True)
        module.main()
