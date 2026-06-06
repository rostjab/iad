"""ЛР-2, завдання 2.2.2: SVM з гаусовим (RBF) ядром."""
from svm_kernel_utils import run_kernel_svm

run_kernel_svm(kernel="rbf", max_per_class=1500)
