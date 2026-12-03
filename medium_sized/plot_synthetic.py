import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NPZ_FILES = [
    os.path.join(BASE_DIR, 'figures', 'iteration_counts_kmax100_eps0.01.npz'),
    os.path.join(BASE_DIR, 'figures', 'iteration_counts_kmax1000_eps0.1.npz'),
]
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, 'figures')

PLOT_ORDER = [
    ('F2BA_no_momentum', r'F$^2$BA', 'C2', 's'),
    ('F2BA_with_momentum', r'F$^2$BA$^+$', 'C0', 'o'),
    ('AccF2BA_no_momentum', r'AccF$^2$BA', 'C3', 'd'),
    ('AccF2BA_with_momentum', r'AccF$^2$BA$^+$', 'C1', 'x'),
]


def parse_args():
    parser = argparse.ArgumentParser(description='Plot synthetic iteration counts versus condition number')
    parser.add_argument(
        '--npz',
        nargs=2,
        default=DEFAULT_NPZ_FILES,
        metavar=('NPZ_1', 'NPZ_2'),
        help='Two iteration-count NPZ files to compare',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help='Directory where the comparison plot is saved',
    )
    return parser.parse_args()


def format_epsilon_label(epsilon_value):
    epsilon_scalar = float(np.asarray(epsilon_value).item())
    return rf'$\epsilon = {epsilon_scalar:g}$'


def load_iteration_data(npz_path):
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f'Expected {npz_path} to exist. Run the synthetic experiment first.')
    data = np.load(npz_path, allow_pickle=True)
    if 'kappa_y_values' not in data:
        raise KeyError(f"{npz_path} does not contain 'kappa_y_values'")
    return data['kappa_y_values'], data


def plot_panel(ax, npz_path, title):
    x_values, data = load_iteration_data(npz_path)
    for key, label, color, marker in PLOT_ORDER:
        if key not in data:
            raise KeyError(f"{npz_path} does not contain expected key '{key}'")
        ax.loglog(x_values, data[key], marker=marker, markersize=12, linewidth=3, color=color, label=label)

    ax.set_xlabel('Condition Number $\\kappa_y$')
    ax.set_ylabel('#Total Iterations')
    ax.set_title(title)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)


def main(npz_files=None, output_dir=None):
    npz_files = list(DEFAULT_NPZ_FILES if npz_files is None else npz_files)
    if len(npz_files) != 2:
        raise ValueError('Expected exactly two NPZ files for the side-by-side synthetic plot')

    output_dir = DEFAULT_OUTPUT_DIR if output_dir is None else output_dir
    os.makedirs(output_dir, exist_ok=True)

    font_size = 24
    plt.rc('font', size=font_size)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    plot_panel(ax1, npz_files[0], r'$\epsilon=0.01$')
    plot_panel(ax2, npz_files[1], r'$\epsilon=0.1$')

    handles, labels = ax2.get_legend_handles_labels()
    # Force legend into a single row
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.03), ncol=len(labels), fontsize=font_size, frameon=False)

    plt.subplots_adjust(wspace=0.35, bottom=0.22, top=0.88)

    out_base = os.path.join(output_dir, 'iterations_vs_condition_number')
    plt.savefig(out_base + '.png', dpi=300, bbox_inches='tight')
    plt.savefig(out_base + '.pdf', bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    args = parse_args()
    main(args.npz, args.output_dir)