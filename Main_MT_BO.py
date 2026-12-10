import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize,Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import ExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from test_problems import get_problems
from gpytorch.kernels.matern_kernel import MaternKernel
from scipy.stats import qmc
import warnings
warnings.filterwarnings("ignore")

fun_name = 'Rosenbrock'
num_vari = 30
num_initial = 2*num_vari
max_evaluation = 10*num_vari
batch_size = 5
obj_fun = get_problems(fun_name,num_vari)
bounds = obj_fun.bounds
sampler = qmc.LatinHypercube(d=num_vari)
train_x = torch.from_numpy(sampler.random(n=num_initial))*(bounds[1,:]-bounds[0,:]) + bounds[0,:]
train_y = obj_fun(train_x).unsqueeze(-1)
fmin = train_y.max()
iteration = 0
evaluation = train_x.shape[0]
print(f'MT-BO on {num_vari}-D {fun_name}, batch size: {batch_size}, iterations: {iteration}, evaluations: {evaluation}, fmin: {-fmin:0.2f}')

while evaluation < max_evaluation:
    best_idx = torch.argmax(train_y.squeeze())
    non_best_indices = torch.where(train_y.squeeze() != fmin)[0]
    random_indices = torch.randperm(len(non_best_indices))[:batch_size-1]
    target_indices = torch.cat([best_idx.reshape(1),non_best_indices[random_indices]])
    new_x = torch.zeros(batch_size,num_vari).to(bounds)
    for i in range(batch_size):
        center_idx = target_indices[i]
        center_x = train_x[center_idx]
        distances = torch.norm(train_x-center_x,dim=1)
        _,neighbor_indices = torch.topk(distances,2*num_vari,largest=False)
        local_train_x = train_x[neighbor_indices]
        local_train_y = train_y[neighbor_indices]

        model = SingleTaskGP(train_X=local_train_x,
                            train_Y=local_train_y,
                            train_Yvar=torch.full_like(local_train_y,1e-6),
                            covar_module=MaternKernel(nu=2.5),
                            input_transform=Normalize(d=num_vari),
                            outcome_transform=Standardize(m=1)
                            )
        mll = ExactMarginalLogLikelihood(model.likelihood,model)
        fit_gpytorch_mll(mll)
        local_bounds = torch.stack([local_train_x.min(dim=0).values,local_train_x.max(dim=0).values])
        acq_fun = ExpectedImprovement(model=model,best_f=train_y[center_idx].item())
        candidate,acq_EI = optimize_acqf(acq_function=acq_fun,
                                        bounds=local_bounds,
                                        q=1,
                                        num_restarts=20,
                                        raw_samples=1024
                                        )
        new_x[i,:] = candidate.squeeze(0)
    new_x = torch.max(torch.min(new_x,bounds[1,:]),bounds[0,:])
    new_y = obj_fun(new_x).unsqueeze(-1)
    train_x = torch.cat([train_x,new_x])
    train_y = torch.cat([train_y,new_y])
    fmin = train_y.max()
    evaluation = train_x.shape[0]
    iteration = iteration + 1
    print(f'MT-BO on {num_vari}-D {fun_name}, batch size: {batch_size}, iterations: {iteration}, evaluations: {evaluation}, fmin: {-fmin:0.2f}')
