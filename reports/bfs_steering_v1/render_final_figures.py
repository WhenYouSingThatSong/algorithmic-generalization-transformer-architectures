"""Render existing pilot tables only; no model execution or selection."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))

def main():
    rows = read('STEERING_RESULTS.csv')
    probes = read('STEERING_PROBES.csv')
    groups = list('DABC')
    plt.rcParams.update({'font.size': 10, 'savefig.dpi': 180})
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=True)
    styles = {
        'no_steering': ('No steering', '#222222', '-', 'o'),
        'positive': ('Positive', '#0072B2', '-', 's'),
        'negative': ('Negative', '#D55E00', '--', '^'),
        'shuffled_labels': ('Shuffled labels', '#CC79A7', ':', 'x'),
        'matched_canonical_patch': ('Canonical patch (oracle)', '#009E73', '--', 'd'),
    }
    def curve(group, control, conditions):
        return np.array([np.mean([float(r['target_valid_count']) / int(r['graphs'])
                    for r in rows if r['group'] == group and r['control'] == control
                    and r['condition'] in conditions and int(r['loop']) == loop])
                    for loop in range(4, 13)])
    for j, group in enumerate(groups):
        for i, (title, conditions) in enumerate([
                ('Dirty recovery', ['invalid', 'pending']),
                ('Clean retention', ['canonical', 'alternative'])]):
            ax = axes[i, j]
            rand = np.stack([curve(group, f'random_{k}', conditions) for k in range(3)])
            ax.fill_between(range(4, 13), rand.min(0), rand.max(0), color='#999999', alpha=.22)
            ax.plot(range(4, 13), rand.mean(0), color='#888888', linestyle=':', label='Random: mean / range of 3')
            for control, (label, color, style, marker) in styles.items():
                ax.plot(range(4, 13), curve(group, control, conditions), label=label,
                        color=color, linestyle=style, marker=marker, markersize=3, linewidth=1.6)
            ax.set(title=f'4L384 {group} | {title}', xlabel='Absolute loop', ylim=(-.03, 1.03))
            ax.set_xticks([4, 6, 8, 10, 12])
            ax.grid(alpha=.2)
    axes[0, 0].set_ylabel('Target semantic validity')
    axes[1, 0].set_ylabel('Target semantic validity')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(.5, .01), frameon=False)
    fig.suptitle('Held-out pilot: n=128, seed42, 128 paired graphs per model\nLoop4 injection; identical target schedule across states and controls', y=.98)
    fig.tight_layout(rect=(0, .11, 1, .92))
    fig.savefig(ROOT / 'STEERING_RECOVERY_RETENTION.png')
    plt.close(fig)

    sites = ['parent_read', 'layer_0', 'layer_1', 'layer_2', 'layer_3', 'z', 'hidden_feedback']
    names = ['Parent read', 'Layer 0 output', 'Layer 1 output', 'Layer 2 output', 'Layer 3 output', 'Local z', 'Hidden feedback']
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.5), layout='constrained')
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#eeeeee')
    for j, group in enumerate(groups):
        a = np.full((len(sites), 2), np.nan)
        for si, site in enumerate(sites):
            for li, loop in enumerate((5, 6)):
                selected = [r for r in probes if r['group'] == group
                    and r['split'] == 'development_selection' and r['stratum'] == 'all'
                    and r['method'] == 'linear_probe' and r['site'] == site and int(r['loop']) == loop]
                if selected and selected[0]['balanced_accuracy'] != 'NA':
                    a[si, li] = float(selected[0]['balanced_accuracy'])
        im = axes[j].imshow(a, vmin=0, vmax=1, cmap=cmap, aspect='auto')
        axes[j].set_xticks([0, 1], ['Loop5', 'Loop6'])
        axes[j].set_yticks(range(len(sites)), names if j == 0 else [''] * len(sites))
        axes[j].set_title(f'4L384 {group}')
        for si in range(len(sites)):
            for li in range(2):
                val = a[si, li]
                axes[j].text(li, si, 'NA' if np.isnan(val) else f'{val:.2f}', ha='center', va='center',
                             color='black' if np.isnan(val) or val > .65 else 'white')
    fig.colorbar(im, ax=list(axes), shrink=.7, label='Development balanced accuracy')
    fig.suptitle('Layer / loop probe audit (predictive accuracy, not causal effect)\nA/B hidden absent; hidden input Loop5 excluded. Input-bit baseline at Loop5 = 100%.')
    fig.savefig(ROOT / 'STEERING_LAYER_LOOP_HEATMAP.png')
    plt.close(fig)
    print('FIGURES_RENDERED', flush=True)

if __name__ == '__main__':
    main()
