import os
import sys
import warnings

import numpy as np
import torch
import tensorflow as tf
from scipy.io import loadmat, savemat

tf.compat.v1.disable_eager_execution()

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
NSMA_DIR = os.path.join(CODE_DIR, "NSMA")
if NSMA_DIR not in sys.path:
    sys.path.append(NSMA_DIR)

from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.utils.transforms import normalize
from functions.function import Function
from gpytorch.mlls import ExactMarginalLogLikelihood
from sklearn.preprocessing import MinMaxScaler
from test_problems import get_problems
from wrappers.biobjective_problem import BiObjectiveProblem
from wrappers.moo_algorithm import MOOAlgorithm

warnings.filterwarnings("ignore")


class ProxyFunction(Function):
    def __init__(self, botorch_fun):
        super().__init__()
        self._obj_f = botorch_fun
        self._bounds = botorch_fun.bounds.to(dtype=torch.float64)

    def eval(self, x: torch.Tensor):
        return self._obj_f(x).unsqueeze(-1)

    def dim(self):
        return self._obj_f.dim


def initialize_singletaskGP(train_x, train_obj, bounds, state_dict=None):
    train_x_norm = normalize(train_x, bounds)
    train_obj_scaled = torch.tensor(MinMaxScaler().fit_transform(train_obj.numpy()), dtype=torch.float64)
    model = SingleTaskGP(train_x_norm, train_obj_scaled)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    if state_dict is not None:
        model.load_state_dict(state_dict)
    return mll, model


if __name__ == "__main__":
    batch_sizes_list = [5, 10, 20]
    start_run, end_run = 0, 10
    function_names = [
        "Ackley", "DixonPrice", "Griewank", "Levy", "Michalewicz",
        "Rastrigin", "Rosenbrock", "StyblinskiTang", "SumSquares", "Schwefel"
    ]
    dimensions = [30, 50, 100]
    tasks = [(fun_name, dim) for fun_name in function_names for dim in dimensions]

    for batch_size in batch_sizes_list:
        algo_name = f"NSMA_q={batch_size}"
        pop_size = 100

        for fun_name, dim in tasks:
            print(f"\n测试: 算法: {algo_name} | 函数: {fun_name} | 维度: {dim}")

            num_initial = 2 * dim
            max_evaluation = 10 * dim
            max_iteration = (max_evaluation - num_initial) // batch_size
            fmin_record = np.zeros((max_iteration + 1, end_run - start_run))

            initial_data = loadmat(f'initial_data/initial_{fun_name}_{dim}D.mat')
            initial_x = torch.from_numpy(initial_data["initial_x"]).to(dtype=torch.float64)
            if initial_x.ndim != 3 or initial_x.shape[2] < end_run:
                raise ValueError(
                    f"初始数据尺寸不正确: initial_data/initial_{fun_name}_{dim}D.mat, "
                    f"shape={tuple(initial_x.shape)}"
                )

            for run in range(start_run, end_run):
                botorch_fun = get_problems(fun_name, dim)
                fun_proxy = ProxyFunction(botorch_fun)
                train_x = initial_x[:, :, run].clone()
                train_y = botorch_fun(train_x).unsqueeze(-1).to(dtype=torch.float64)
                current_best_y = train_y.max()
                evaluation = train_x.shape[0]
                iteration = 0
                run_history = [-current_best_y.item()]
                mll, model = initialize_singletaskGP(train_x, train_y, fun_proxy._bounds)

                while evaluation < max_evaluation:
                    fit_gpytorch_mll(mll)
                    multiobj_prob = BiObjectiveProblem(dim, model, np.zeros(dim), np.ones(dim))

                    train_rand_x = torch.rand(pop_size, dim, dtype=torch.float64)
                    train_rand_x = train_rand_x * (fun_proxy._bounds[1] - fun_proxy._bounds[0]) + fun_proxy._bounds[0]
                    train_rand_x_norm = normalize(train_rand_x, fun_proxy._bounds).numpy()
                    train_multiobj = np.array([
                        multiobj_prob.evaluate_functions(train_rand_x_norm[i]) for i in range(pop_size)
                    ])

                    multiobj_alg = MOOAlgorithm(alg_name="nsma", max_it=20, pop_size=pop_size)
                    new_opt_x, new_opt_obj = multiobj_alg.optimize(
                        selection_type="X",
                        train_x=train_rand_x_norm,
                        train_multiobj=train_multiobj,
                        MOO_prob=multiobj_prob,
                        batch_size=batch_size,
                        fun=fun_proxy,
                    )
                    if new_opt_x is not None:
                        train_x = torch.cat([train_x, new_opt_x])
                        train_y = torch.cat([train_y, new_opt_obj])

                    current_best_y = train_y.max()
                    evaluation = train_x.shape[0]
                    iteration += 1
                    run_history.append(-current_best_y.item())
                    print(f"{algo_name} on {dim}-D {fun_name}, Iter: {iteration}, Eval: {evaluation}/{max_evaluation}, Best: {-current_best_y.item():.4g}")
                    mll, model = initialize_singletaskGP(
                        train_x, train_y, fun_proxy._bounds, model.state_dict()
                    )

                if len(run_history) != max_iteration + 1:
                    raise RuntimeError(
                        f"NSMA 运行长度不匹配: {fun_name} {dim}D q={batch_size}, "
                        f"得到 {len(run_history)} 条记录，应为 {max_iteration + 1} 条。"
                    )
                fmin_record[:, run - start_run] = np.asarray(run_history)
                print(f"--> Run {run + 1} 结束.")

            savemat(f'result_NSMA/NSMA_{fun_name}_{dim}D_q{batch_size}.mat',
                    {'fmin_record': fmin_record})
            print(f"--> {end_run - start_run} 次运行结果保存至 "
                  f"result_NSMA/NSMA_{fun_name}_{dim}D_q{batch_size}.mat")
