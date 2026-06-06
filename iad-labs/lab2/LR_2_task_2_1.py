"""ЛР-2, завдання 2.2.1: SVM з поліноміальним ядром (degree=8)."""
from svm_kernel_utils import run_kernel_svm

# degree=8 як у методичці; 800 записів/клас — щоб встигало на CPU
run_kernel_svm(kernel="poly", degree=8, max_per_class=800)
