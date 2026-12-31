"""Recreate the four supplementary plots from measured ABFuse results.

Usage from the project root:
    python tools/plot_supplementary_results.py --output-dir output/pdf/supplement_plots

The exported plot_data.json is self-contained. A copied script can regenerate
all figures without the repository using --data plot_data.json. Requires
Matplotlib, NumPy and Pillow. No detector inference or training is performed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
COLORS = dict(lidar='#7f7f7f', reference='#1f77b4', unguided='#e69f00',
              guided='#009e73', average='#4682b4', gated='#006666',
              cost='#ff7f50', fusion='#247c7d', rest='#d5d5d5')
PANELS = [('camera_dim', '(a) Camera Dim'), ('camera_blur', '(b) Camera Blur'),
          ('lidar_dropout', '(c) LiDAR Dropout'), ('lidar_noise', '(d) LiDAR Noise')]


def load_data(project):
    sources = [
        'results/sensor_reliability_20261120/comparison.json',
        'results/sensor_reliability_20261120/latency.json',
        'results/gated_studies_20261113/kitti_component_and_width.json',
        'results/nuscenes_average_absence_20261122/comparison.json',
    ]
    values = [json.loads((project / name).read_text()) for name in sources]
    sensor, timing, components, camera = values
    assert sensor['status'] == timing['status'] == camera['status'] == 'complete'
    assert sensor['validation_samples'] == 3769 and camera['validation_samples'] == 6019
    rows = {(x['arm'], x['condition'], x['severity']): x for x in sensor['results']}
    data = dict(severities=[0, .25, .5, .75], sensor={}, timing=timing,
                sources={name: hashlib.sha256((project / name).read_bytes()).hexdigest()
                         for name in sources},
                notes=[
                    'Camera-corruption LiDAR baselines reuse the clean LiDAR score; camera changes do not affect LiDAR-only inputs.',
                    'Rest of Detector is detector median minus fusion median, not a separately timed phase.',
                    'Concat/add timing controls use fresh fusion weights; accuracy is not compared.',
                    'Averaged absence zeros camera content and retains trained fusion; gated absence selects the native LiDAR bypass.',
                    'All values are single-seed validation results.'])
    for condition, _ in PANELS:
        data['sensor'][condition] = {}
        for arm in ('lidar', 'reference', 'unguided', 'guided'):
            sequence = [rows[(arm, 'clean', 0.)]]
            for severity in (.25, .5, .75):
                key = (arm, condition, severity)
                sequence.append(rows[(arm, 'clean', 0.)] if arm == 'lidar'
                                and condition.startswith('camera_') else rows[key])
            data['sensor'][condition][arm] = {
                '3d': [x['moderate_3d_ap40'] for x in sequence],
                'bev': [x['moderate_bev_ap40'] for x in sequence]}
    runs = components['runs']
    data['component_ablation'] = dict(
        average=[runs[name]['selected_metrics']['moderate_3d_ap40'] for name in
                 ('kitti_average_no_dropout', 'kitti_average_dropout')],
        gated=[runs['kitti_gate_no_dropout']['selected_metrics']['moderate_3d_ap40'],
               components['gated_reference']['selected_metrics']['moderate_3d_ap40']])
    data['camera_ablation'] = camera
    assert round(data['camera_ablation']['results'][-1]['averaged']['mAP'], 2) == 63.62
    return data


def setup_style(font_dir):
    candidates = [font_dir] if font_dir else [Path('/System/Library/Fonts/Supplemental')]
    for directory in candidates:
        if directory and directory.exists():
            for path in directory.glob('Times New Roman*.ttf'):
                font_manager.fontManager.addfont(path)
    names = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in ('Times New Roman', 'Nimbus Roman', 'DejaVu Serif')
                   if name in names), 'DejaVu Serif')
    plt.rcParams.update({
        'font.family': family, 'font.size': 11, 'font.weight': 'bold',
        'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
        'axes.titlesize': 12, 'axes.labelsize': 11.5, 'axes.linewidth': .6,
        'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5,
        'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'xtick.major.width': .6, 'ytick.major.width': .6,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'legend.fontsize': 10.5, 'legend.framealpha': 1,
        'legend.edgecolor': '#d0d0d0', 'legend.fancybox': True,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'mathtext.fontset': 'stix',
    })
    return family


def grid(ax, axis='both'):
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, linestyle='--', linewidth=.45, color='#bdbdbd', alpha=.85)


def severity_axis(ax, bottom=False):
    ax.set_xlim(-.04, .79)
    ax.set_xticks([0, .25, .5, .75])
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    if bottom:
        ax.set_xlabel('Corruption Severity')
    grid(ax)


def legend(fig, handles, labels, y, ncol=2):
    item = fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.52, y),
                      ncol=ncol, columnspacing=1.5, handlelength=2,
                      borderpad=.45, labelspacing=.4)
    item.get_frame().set_linewidth(.5)
    return item


def robustness(data):
    fig, axes = plt.subplots(2, 2, figsize=(6.15, 6.75))
    fig.subplots_adjust(left=.14, right=.88, bottom=.09, top=.79,
                        wspace=.22, hspace=.31)
    fig.suptitle('Robustness to Sensor Corruptions on KITTI Moderate',
                 y=.98, fontsize=14, fontweight='bold')
    handles = None
    for i, ((condition, title), ax) in enumerate(zip(PANELS, axes.flat)):
        rows = data['sensor'][condition]
        args = dict(lw=1.4, markersize=6, markeredgewidth=1.15)
        l3, = ax.plot(data['severities'], rows['lidar']['3d'], '-x',
                      color=COLORS['lidar'], **args)
        g3, = ax.plot(data['severities'], rows['reference']['3d'], '-s',
                      color=COLORS['reference'], **args)
        lb, = ax.plot(data['severities'], rows['lidar']['bev'], '--x',
                      color=COLORS['lidar'], **args)
        gb, = ax.plot(data['severities'], rows['reference']['bev'], '--s',
                      color=COLORS['reference'], markerfacecolor='white', **args)
        handles = (l3, g3, lb, gb)
        ax.set_title(title, pad=4)
        ax.set_ylim((35, 60) if i < 2 else (10, 60))
        ax.set_yticks(np.arange(35, 61, 5) if i < 2 else np.arange(10, 61, 10))
        if i % 2 == 0:
            ax.set_ylabel('AP40 (%)')
        severity_axis(ax, bottom=i >= 2)
    legend(fig, handles, ['LiDAR-only (3D)', 'Gated ref. (3D)',
                          'LiDAR-only (BEV)', 'Gated ref. (BEV)'], .928)
    return fig


def pilot(data):
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.85))
    fig.subplots_adjust(left=.15, right=.89, bottom=.09, top=.79,
                        wspace=.21, hspace=.30)
    fig.suptitle('Sensor Corruption Robustness on KITTI Validation (3D AP40)',
                 y=.98, fontsize=12.5, fontweight='bold')
    handles = None
    for i, ((condition, title), ax) in enumerate(zip(PANELS, axes.flat)):
        rows = data['sensor'][condition]
        current = []
        for arm, marker, line in [('lidar', 'x', '--'), ('reference', 's', '-'),
                                  ('unguided', '^', '-'), ('guided', 'o', '-')]:
            current.append(ax.plot(data['severities'], rows[arm]['3d'],
                                   marker=marker, linestyle=line, color=COLORS[arm],
                                   markersize=5.5, lw=1.05, markeredgewidth=.8)[0])
        handles = current
        ax.set_title(title, pad=3)
        if i < 2:
            ax.set_ylim(38, 43)
            ax.set_yticks(np.arange(38, 44))
        elif i == 2:
            ax.set_ylim(20, 44)
            ax.set_yticks([20, 25, 30, 35, 40, 44])
        else:
            ax.set_ylim(10, 44)
            ax.set_yticks([10, 15, 20, 25, 30, 35, 40, 44])
        if i % 2 == 0:
            ax.set_ylabel('3D AP40 (%)')
        severity_axis(ax)
        if i >= 2:
            ax.set_xlabel('Severity')
    legend(fig, handles, ['LiDAR-only', 'Gated reference',
                          'Unguided pilot', 'Guided pilot'], .928)
    return fig


def latency(data):
    fig = plt.figure(figsize=(6.5, 7.35))
    fig.suptitle('Computational Cost & Inference Latency on NVIDIA RTX 4090',
                 y=.98, fontsize=13.5, fontweight='bold')
    upper = fig.add_axes([.24, .55, .56, .285])
    lower = fig.add_axes([.24, .09, .56, .285])
    arms = ['full_attention', 'gated_b8', 'average_b8', 'add', 'concat']
    labels = ['Full attn.', 'Gated B8', 'Average B8', 'Add', 'Concat']
    records = [data['timing']['arms'][arm] for arm in arms]
    y = np.arange(5)
    params = [r['fusion_parameters'] / 1e6 for r in records]
    flops = [r['counted_GFLOPs'] for r in records]
    upper.barh(y - .2, params, height=.39, color=COLORS['reference'], label='Params (M)')
    upper.barh(y + .2, flops, height=.39, color=COLORS['cost'], label='GFLOPs')
    for ys, values in [(y - .2, params), (y + .2, flops)]:
        for pos, value in zip(ys, values):
            upper.text(value + .18, pos, f'{value:.2f}', va='center', fontsize=10.5)
    upper.set_title('(a) Computational Cost', y=1.20, pad=0, fontsize=13)
    upper.legend(loc='lower center', bbox_to_anchor=(.5, 1.015), ncol=2,
                 borderpad=.35, columnspacing=1.6)
    upper.set_xlabel('Params (M) / GFLOPs')
    fusion = np.array([r['fusion_latency']['median_ms'] for r in records])
    total = np.array([r['detector_latency']['median_ms'] for r in records])
    rest = total - fusion
    p10 = np.array([r['detector_latency']['p10_ms'] for r in records])
    p90 = np.array([r['detector_latency']['p90_ms'] for r in records])
    lower.barh(y, fusion, height=.78, color=COLORS['fusion'], label='Fusion (ms)')
    lower.barh(y, rest, left=fusion, height=.78, color=COLORS['rest'],
               label='Rest of Detector*')
    lower.errorbar(total, y, xerr=[total - p10, p90 - total], fmt='none',
                   ecolor='#444444', elinewidth=.8, capsize=3, capthick=.8)
    for i, (f, remain, t, lo, hi) in enumerate(zip(fusion, rest, total, p10, p90)):
        lower.text(f / 2, i, f'{f:.2f}', ha='center', va='center', color='white')
        lower.text(f + remain / 2, i, f'{remain:.2f}', ha='center', va='center')
        lower.text(16.7, i - .12, f'{t:.2f} ms', ha='left', va='center',
                   fontsize=10.5, clip_on=False)
        lower.text(16.7, i + .22, f'[{lo:.2f}, {hi:.2f}]', ha='left', va='center',
                   fontsize=8, clip_on=False)
    lower.set_title('(b) Inference Latency Breakdown (ms)', y=1.20, pad=0, fontsize=13)
    lower.legend(loc='lower center', bbox_to_anchor=(.5, 1.015), ncol=2,
                 borderpad=.35, columnspacing=1.4)
    lower.set_xlabel('Latency (ms)')
    fig.text(.53, .025, '*Detector median minus fusion median; not separately timed.',
             ha='center', fontsize=8)
    for ax in (upper, lower):
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 16.9)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.tick_params(axis='y', length=0)
        ax.spines[['top', 'right']].set_visible(False)
        grid(ax, axis='x')
    return fig


def ablation(data):
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 6.3))
    fig.subplots_adjust(left=.18, right=.91, bottom=.09, top=.86, hspace=.38)
    handles = []
    width = .36
    for i, (ax, categories) in enumerate(zip(axes,
            [('Dropout Off', 'Dropout On'), ('Correct', 'Black', 'Shuffled', 'Explicitly Missing')])):
        if i == 0:
            values = data['component_ablation']
            title = '(a) KITTI Component Ablation (Moderate 3D AP40 %)'
            limits, ticks = (40.5, 42.5), np.arange(40.5, 42.51, .5)
        else:
            rows = data['camera_ablation']['results']
            values = dict(average=[r['averaged']['mAP'] for r in rows],
                          gated=[r['gated']['mAP'] for r in rows])
            title = '(b) nuScenes Camera Input Robustness (mAP %)'
            limits, ticks = (60, 66), np.arange(60, 67)
        x = np.arange(len(categories))
        current = []
        for arm, offset in [('average', -width / 2), ('gated', width / 2)]:
            bars = ax.bar(x + offset, values[arm], width=width, color=COLORS[arm])
            ax.bar_label(bars, labels=[f'{v:.2f}' for v in values[arm]],
                         padding=3, fontsize=10)
            current.append(bars)
        handles = current
        ax.set_xticks(x, categories)
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.set_ylabel('3D AP40 (%)' if i == 0 else 'mAP (%)')
        ax.set_title(title, fontsize=11.7, pad=5)
        ax.tick_params(axis='x', labelsize=10)
        grid(ax, axis='y')
    legend(fig, handles, ['Averaged Bottleneck', 'Gated Bottleneck'], .975)
    return fig


def save(fig, output, name, dpi):
    # Fixed page boundaries preserve matching margins across PNG/JPG/PDF.
    fig.savefig(output / f'{name}.pdf', metadata={'Author': '', 'Title': name})
    fig.savefig(output / f'{name}.png', dpi=dpi)
    fig.savefig(output / f'{name}.jpg', dpi=dpi,
                pil_kwargs={'quality': 98, 'subsampling': 0})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PROJECT)
    parser.add_argument('--data', type=Path, help='Use the exported standalone plot_data.json')
    parser.add_argument('--font-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()
    if args.dpi < 150:
        parser.error('Use at least 150 DPI for paper figures')
    data = json.loads(args.data.read_text()) if args.data else load_data(args.project_root)
    font = setup_style(args.font_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'plot_data.json').write_text(json.dumps(data, indent=2) + '\n')
    for name, draw in [
            ('image_robustness_to_sensor_corruptions', robustness),
            ('image_computational_cost_inference_latency', latency),
            ('image_sensor_corruption_result', pilot),
            ('image_averaged_gated_bottleneck_comparison', ablation)]:
        save(draw(data), args.output_dir, name, args.dpi)
    print(f'Created four PDF/PNG/JPG plots using {font} at {args.dpi} DPI.')


if __name__ == '__main__':
    main()
