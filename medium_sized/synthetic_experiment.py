import numpy as np
import matplotlib.pyplot as plt
import copy
import os
import torch
import torch.nn.functional as F
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic Experiment Arguments")
    parser.add_argument('--w_lr', type=float, default=0.1, help='Learning rate for w')
    parser.add_argument('--x_lr', type=float, default=0.1, help='Learning rate for x')
    parser.add_argument('--w_momentum', type=float, default=0.9, help='Momentum for w optimizer')
    parser.add_argument('--x_momentum', type=float, default=0.9, help='Momentum for x optimizer')
    parser.add_argument('--lmbd', type=float, default=10.0, help='Lambda regularization parameter')
    parser.add_argument('--epochs', type=int, default=1000000, help='Number of epochs')
    parser.add_argument('--iterations', type=int, default=10, help='Number of inner iterations')
    parser.add_argument('--B', type=float, default=10.0, help='Restart threshold B')
    parser.add_argument('--B0', type=float, default=1.0, help='Initial restart threshold B0')
    parser.add_argument('--c', type=float, default=0.99, help='Decay factor for B')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    parser.add_argument('--epsilon', type=float, default=1e-1, help='Stationarity tolerance for hypergradient norm')
    # kappa_y range arguments (log-spaced)
    parser.add_argument('--kappa_min', type=float, default=1.0, help='Minimum kappa_y value')
    parser.add_argument('--kappa_max', type=float, default=1e3, help='Maximum kappa_y value')
    parser.add_argument('--kappa_num', type=int, default=10, help='Number of kappa_y values')
    parser.add_argument('--output_dir', type=str, default='figures', help='Directory to save results')
    return parser.parse_args()

# Ensure args is defined
if 'args' not in locals():
    args = parse_args()

np.random.seed(args.seed)
torch.manual_seed(args.seed)

# Build kappa_y and eps ranges from CLI args (log-spaced)
if 'kappa_y_values' not in locals():
    if args.kappa_num > 1:
        kappa_y_values = np.logspace(np.log10(args.kappa_min), np.log10(args.kappa_max), args.kappa_num)
    else:
        kappa_y_values = np.array([args.kappa_min])

if 'n' not in locals():
    n = 100  # Example dimension for H

if 'm' not in locals():
    m = 50  # Example dimension for J

# Define the functions f(x, w) and g(x, w)
def f(x):
    return 0.5 * np.linalg.norm(x)**2

def g(w, x, H, J):
    return 0.5 * x.T @ H @ x + x.T @ J @ w

def to_torch_matrix(array_like):
    return torch.as_tensor(array_like, dtype=torch.float32)

def compute_hypergradient_norm(H, J, w):
    H = to_torch_matrix(H)
    J = to_torch_matrix(J)
    w = torch.as_tensor(w, dtype=torch.float32)
    x_star = -torch.linalg.solve(H, J @ w)
    # For F(w) = 1/2 ||x*(w)||^2 and x*(w) = -H^{-1}Jw,
    # the exact hypergradient is -(J^T H^{-T} x*). The norm is unchanged
    # by the sign, but we keep the mathematically correct expression.
    hyper_gradient = -J.T @ torch.linalg.solve(H.T, x_star)
    return torch.linalg.norm(hyper_gradient).item()

# Define the F2BA algorithm
def F2BA_synthetic(H, J, args, w0=None, x0=None, epsilon=None, max_epochs=None, kappa_y=None):
    H = to_torch_matrix(H)
    J = to_torch_matrix(J)
    n = H.shape[0]
    m = J.shape[1]
    max_epochs = args.epochs if max_epochs is None else max_epochs

    # use provided initial states if given to ensure same initialization across algorithms
    if x0 is None:
        x = torch.zeros(n, requires_grad=True)
    else:
        x = torch.as_tensor(x0, dtype=torch.float32).clone().requires_grad_(True)

    if w0 is None:
        w = torch.randn(m, requires_grad=True)
    else:
        w = torch.as_tensor(w0, dtype=torch.float32).clone().requires_grad_(True)

    xhat = copy.deepcopy(x)

    # scale outer stepsize inversely with kappa_y if provided
    if kappa_y is None or kappa_y == 0:
        outer_lr = args.w_lr
    else:
        outer_lr = float(args.w_lr) / float(kappa_y)
    outer_opt = torch.optim.SGD([w], lr=outer_lr)
    inner_opt = torch.optim.SGD([x, xhat], lr=args.x_lr, momentum=args.x_momentum, nesterov=(args.x_momentum != 0.0))

    for epoch in range(max_epochs):
        xhat.data = x.data.clone()
        for _ in range(args.iterations):
            inner_opt.zero_grad()
            gx = H @ xhat + J @ w
            fx = H @ x + J @ w
            xhat.grad = gx
            x.grad = x / args.lmbd + fx
            inner_opt.step()

        outer_opt.zero_grad()
        w.grad = args.lmbd * J.T @ (x - xhat)
        outer_opt.step()

        # compute and print hypergradient norm at this outer iteration
        hg_norm = compute_hypergradient_norm(H, J, w.detach())
        print(f"[F2BA] epoch {epoch+1}/{max_epochs}, hypergradient_norm={hg_norm:.6e}")

        if epsilon is not None and hg_norm <= epsilon:
            print(f"[F2BA] stopping at epoch {epoch+1} with hypergradient_norm={hg_norm:.6e}")
            return epoch + 1, w.detach().numpy()

    return max_epochs, w.detach().numpy()

# Define the AccF2BA algorithm
def AccF2BA_synthetic(H, J, args, w0=None, x0=None, epsilon=None, max_epochs=None, kappa_y=None):
    H = to_torch_matrix(H)
    J = to_torch_matrix(J)
    n = H.shape[0]
    m = J.shape[1]
    max_epochs = args.epochs if max_epochs is None else max_epochs

    # use provided initial states if given to ensure same initialization across algorithms
    if x0 is None:
        x = torch.zeros(n, requires_grad=True)
    else:
        x = torch.as_tensor(x0, dtype=torch.float32).clone().requires_grad_(True)

    if w0 is None:
        w = torch.randn(m, requires_grad=True)
    else:
        w = torch.as_tensor(w0, dtype=torch.float32).clone().requires_grad_(True)

    xhat = copy.deepcopy(x)
    
    # scale outer stepsize inversely with kappa_y if provided
    if kappa_y is None or kappa_y == 0:
        outer_lr = args.w_lr
    else:
        outer_lr = float(args.w_lr) / float(kappa_y)
    outer_opt = torch.optim.SGD([w], lr=outer_lr, momentum=args.w_momentum, nesterov=(args.w_momentum != 0.0))
    inner_opt = torch.optim.SGD([x, xhat], lr=args.x_lr, momentum=args.x_momentum, nesterov=(args.x_momentum != 0.0))

    cnt = 0
    B = args.B
    B0 = args.B0
    c = args.c
    total_moved_dist = 0.0

    for epoch in range(max_epochs):
        xhat.data = x.data.clone()
        for _ in range(args.iterations):
            inner_opt.zero_grad()
            gx = H @ xhat + J @ w
            fx = H @ x + J @ w
            xhat.grad = gx
            x.grad = x / args.lmbd + fx
            inner_opt.step()

        outer_opt.zero_grad()
        w_pre = copy.deepcopy(w)
        w.grad = args.lmbd * J.T @ (x - xhat)
        outer_opt.step()

        cnt += 1
        total_moved_dist += torch.linalg.norm(w - w_pre).pow(2).item()
        if cnt * total_moved_dist > max(B, B0)**2:
            cnt = 0
            B *= c
            total_moved_dist = 0.0
            state = outer_opt.state.get(w)
            if state is not None and 'momentum_buffer' in state:
                state['momentum_buffer'].zero_()

        # compute and print hypergradient norm at this outer iteration
        hg_norm = compute_hypergradient_norm(H, J, w.detach())
        print(f"[AccF2BA] epoch {epoch+1}/{max_epochs}, hypergradient_norm={hg_norm:.6e}")

        if epsilon is not None and hg_norm <= epsilon:
            print(f"[AccF2BA] stopping at epoch {epoch+1} with hypergradient_norm={hg_norm:.6e}")
            return epoch + 1, w.detach().numpy()

    return max_epochs, w.detach().numpy()

# Function to control the condition number of H
def control_condition_number(H, kappa_y):
    # Create a diagonal H whose eigenvalues are evenly spaced in [1/kappa_y, 1]
    # so the condition number is approximately kappa_y.
    n = H.shape[0]
    eigvals = np.linspace(1.0 / kappa_y, 1.0, n)
    return np.diag(eigvals)


def control_J_spectral_norm(J, target_lipschitz=1.0):
    spectral_norm = np.linalg.norm(J, ord=2)
    if spectral_norm == 0:
        return J
    return (target_lipschitz / spectral_norm) * J


def save_iteration_results(output_dir, kappa_y_values, iteration_counts):
    os.makedirs(output_dir, exist_ok=True)
    fname = os.path.join(output_dir, f"iteration_counts_kmax{args.kappa_max:g}_eps{args.epsilon:g}.npz")
    np.savez(
        fname,
        kappa_y_values=np.asarray(kappa_y_values),
        epsilon=np.asarray(args.epsilon),
        **{key: np.asarray(values) for key, values in iteration_counts.items()},
    )


def plot_iteration_results(output_dir, kappa_y_values, iteration_counts):
    font_size = 24
    plt.rc('font' , size = font_size)
    plt.figure()
    # Plot in order: F2BA, F2BA+, AccF2BA, AccF2BA+
    plt.loglog(kappa_y_values, iteration_counts["F2BA_no_momentum"], marker='s', markersize=12, linewidth=3, color='C2', label='F2BA')
    plt.loglog(kappa_y_values, iteration_counts["F2BA_with_momentum"], marker='o', markersize=12, linewidth=3, color='C0', label='F2BA+')
    plt.loglog(kappa_y_values, iteration_counts["AccF2BA_no_momentum"], marker='d', markersize=12, linewidth=3, color='C3', label='AccF2BA')
    plt.loglog(kappa_y_values, iteration_counts["AccF2BA_with_momentum"], marker='x', markersize=12, linewidth=3, color='C1', label='AccF2BA+')
    plt.xlabel('Condition Number $\\kappa_y$')
    plt.ylabel('#Total Iterations')
    # plt.title('Comparison of Algorithms: Iterations vs Condition Number')
    plt.legend()
    plt.grid(True, which="both", linestyle='--', linewidth=0.5)
    os.makedirs(output_dir, exist_ok=True)
    outfile_base = os.path.join(output_dir, f"iterations_vs_kappa_kmax{args.kappa_max:g}_eps{args.epsilon:g}")
    plt.savefig(outfile_base + ".png", dpi=300, bbox_inches='tight')
    plt.savefig(outfile_base + ".pdf", bbox_inches='tight')
    plt.show()

# Initialize results for all algorithms
iteration_counts = {
    "F2BA_no_momentum": [],
    "F2BA_with_momentum": [],
    "AccF2BA_no_momentum": [],
    "AccF2BA_with_momentum": []
}

# Define epsilon for stationary point
epsilon = args.epsilon

# Compare algorithms for iterations to epsilon-stationarity
for kappa_y in kappa_y_values:
    H = control_condition_number(np.eye(n), kappa_y)
    J = control_J_spectral_norm(np.random.randn(n, m), target_lipschitz=1.0)

    # create shared initial states so all algorithms start the same
    w0 = np.random.randn(m).astype(np.float32)

    # x0 be all one vector to ensure non-trivial initial point for x, which is more likely to show differences in convergence behavior
    x0 = np.random.randn(n).astype(np.float32)

    # F2BA without momentum
    args.x_momentum = 0.0
    args.w_momentum = 0.0
    num_iterations, _ = F2BA_synthetic(H, J, args, w0=w0, x0=x0, epsilon=epsilon, kappa_y=kappa_y)
    iteration_counts["F2BA_no_momentum"].append(num_iterations)

    # F2BA with momentum
    args.x_momentum = 0.9
    args.w_momentum = 0.0
    num_iterations, _ = F2BA_synthetic(H, J, args, w0=w0, x0=x0, epsilon=epsilon, kappa_y=kappa_y)
    iteration_counts["F2BA_with_momentum"].append(num_iterations)


    # AccF2BA without momentum
    args.x_momentum = 0.0
    args.w_momentum = 0.9
    num_iterations, _ = AccF2BA_synthetic(H, J, args, w0=w0, x0=x0, epsilon=epsilon, kappa_y=kappa_y)
    iteration_counts["AccF2BA_no_momentum"].append(num_iterations)

    # AccF2BA with momentum
    args.x_momentum = 0.9
    args.w_momentum = 0.9
    num_iterations, _ = AccF2BA_synthetic(H, J, args, w0=w0, x0=x0, epsilon=epsilon, kappa_y=kappa_y)
    iteration_counts["AccF2BA_with_momentum"].append(num_iterations)

# Save results separately from the plot code.
out_dir = args.output_dir if hasattr(args, 'output_dir') else "figures"
save_iteration_results(out_dir, kappa_y_values, iteration_counts)
plot_iteration_results(out_dir, kappa_y_values, iteration_counts)