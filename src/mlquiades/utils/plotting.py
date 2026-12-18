import os
import html
import markdown
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from pathlib import Path
import seaborn.objects as so
import matplotlib.pyplot as plt
from sklearn import metrics as skm
import matplotlib.patches as mpatches
from sklearn.metrics import ConfusionMatrixDisplay

LEFT_IN = 0.9
RIGHT_IN = 1.6
GROUP_IN = 1.5
TOP_IN = 0.4
BOTTOM_IN = 2.2
DPI = 100

MODEL_NAMES = {'nn_hb': 'nn', 'ridge_classification': 'ridge',
               'svm': 'svm2', 'svm_l1': 'svm1'}

REG_COLUMNS = ['model', 'tissue', 'spearman', 'rmse', 'n']
REG_LABELS = {'rmse': 'RMSE', 'mae': 'MAE', 'pearson': 'Pearson r',
              'spearman': 'Spearman ρ'}

CLS_COLUMNS = ['model', 'tissue', 'acc', 'rocauc', 'f1', 'n_0', 'n_1']
PLOT_METRICS = {'classification': ['acc', 'f1'], 'regression': ['spearman', 'rmse']}

MODEL_NAMES = {'nn_hb': 'nn', 'ridge_classification': 'ridge', 'ridge_regression': 'ridge',
               'svm': 'svm2', 'svm_l1': 'svm1', 'lasso': 'lasso',
               'baseline_mean': 'baseline', 'baseline_majority': 'baseline'}
def tissue_order(tissues):
    '''
    Fixed tissue order used by every plot: all_tissues first, then alphabetical.
    Pass the same list (e.g. tissue_order(metadata['tissue'])) to every plot so
    they all have the same slots, even if a tissue has no test samples.
    '''
    rest = sorted(set(tissues) - {'all_tissues'})
    return ['all_tissues'] + rest


def _tissue_figure(n_tissues, n_rows=1, row_in=3.5, hspace_in=0.6):
    '''
    Figure whose axes span exactly n_tissues slots with fixed margins.
    Returns fig and a list of axes (one per row, sharing x).
    '''
    width = LEFT_IN + n_tissues * GROUP_IN + RIGHT_IN
    height = TOP_IN + n_rows * row_in + (n_rows - 1) * hspace_in + BOTTOM_IN
    fig, axes = plt.subplots(n_rows, 1, figsize=(width, height), sharex=True,
                             squeeze=False)
    fig.subplots_adjust(left=LEFT_IN / width, right=1 - RIGHT_IN / width,
                        bottom=BOTTOM_IN / height, top=1 - TOP_IN / height,
                        hspace=hspace_in / row_in)
    axes = list(axes[:, 0])
    for ax in axes:
        ax.set_xlim(-0.5, n_tissues - 0.5)
        # dotted separators between tissue groups
        for i in range(1, n_tissues):
            ax.axvline(i - 0.5, color='black', linestyle='dotted', linewidth=1)
    return fig, axes


def _bar_offsets(n_bars, total=0.8):
    '''x offsets (relative to the group center) and width for n bars.'''
    w = total / n_bars
    return -total / 2 + w * (np.arange(n_bars) + 0.5), w


def _tissue_ticklabels(ax, tissues):
    '''Tissue names under the group centers (used when there are no model labels).'''
    ax.set_xticks(np.arange(len(tissues)))
    ax.set_xticklabels(tissues, rotation=45, ha='right', rotation_mode='anchor',
                       fontsize=9)


def _tissue_textlabels(ax, tissues, y=-0.18):
    '''Tissue names on a second row, below the model names.'''
    for i, tissue in enumerate(tissues):
        ax.text(i, y, tissue, transform=ax.get_xaxis_transform(), rotation=45,
                ha='right', va='top', rotation_mode='anchor', fontsize=9)


def plot_split(df, output_dir, tissues=None):
    '''
    Plot the split for training, validation and testing data with respect to the
    number of sensitive and resistant cancer cell lines in each tissue type.
    '''
    if tissues is None:
        tissues = tissue_order(df['tissue'])
    variables = list(df['variable'].unique())
    colors = sns.color_palette('icefire')
    offsets, w = _bar_offsets(len(variables), total=0.7)

    fig, axes = _tissue_figure(len(tissues), n_rows=3, row_in=3)
    ymax = df['value'].max()

    for ax, split, title in zip(axes, ['train', 'val', 'test'], ['TRAIN', 'VAL', 'TEST']):
        d = df[df['train_val_test'] == split]
        for k, var in enumerate(variables):
            vals = (d[d['variable'] == var].set_index('tissue')['value']
                    .reindex(tissues).to_numpy(dtype=float))
            x = np.arange(len(tissues)) + offsets[k]
            p = ax.bar(x, np.nan_to_num(vals), w, color=colors[k], label=var)
            ax.bar_label(p, labels=['' if np.isnan(v) else str(int(v)) for v in vals],
                         fontsize=8)
        ax.set_title(title)
        ax.set_ylim(0, ymax * 1.15)
        ax.set_ylabel('# of cell lines')
    axes[0].legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    _tissue_ticklabels(axes[-1], tissues)
    axes[-1].set_xlabel('')

    fig.savefig(output_dir + '/data_split.png', dpi=DPI)
    plt.close(fig)

    return


def plot_split_tissue(df, output_dir, tissue='breast'):
    '''
    Plot the number of sensitive and resistant cell lines in the training,
    validation and testing splits for a single tissue type, side by side.
    '''
    df = df[df['tissue'] == tissue]
    variables = list(df['variable'].unique())
    colors = sns.color_palette('icefire')
    x = np.arange(len(variables))
    ymax = df['value'].max()

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5), sharey=True)

    for ax, split in zip(axes, ['train', 'val', 'test']):
        vals = (df[df['train_val_test'] == split].set_index('variable')['value']
                .reindex(variables).to_numpy(dtype=float))
        p = ax.bar(x, np.nan_to_num(vals), 0.6, color=colors[:len(variables)])
        ax.bar_label(p, labels=['' if np.isnan(v) else str(int(v)) for v in vals],
                     fontsize=8)
        ax.set_title(split.upper())
        ax.set_xticks(x, variables, rotation=30, ha='right')

    axes[0].set_ylim(0, ymax * 1.15)
    axes[0].set_ylabel('# of cell lines')
    fig.suptitle(tissue)
    fig.tight_layout()

    fig.savefig(f'{output_dir}/data_split_{tissue}.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def plot_combined_rocauc(
        evaluation_df, feature_selection, output_dir, breast=False, tissues=None):
    '''
    Creates barplot of ROC AUC scores across all models. Tissues where ROC AUC
    is undefined (only one class in the testing dataset) are left blank. Saves
    as png.
    '''
    evaluation_df = evaluation_df.copy()
    evaluation_df.columns = ['model', 'tissue', 'acc', 'rocauc', 'n_0', 'n_1']
    if breast==True:
        evaluation_df = evaluation_df[evaluation_df['tissue']=='breast']
    evaluation_df['model'] = evaluation_df['model'].replace(MODEL_NAMES)
    evaluation_df['rocauc'] = pd.to_numeric(evaluation_df['rocauc'], errors='coerce')
    if tissues is None:
        tissues = tissue_order(evaluation_df['tissue'])
    model_names = sorted(evaluation_df['model'].unique())
    offsets, w = _bar_offsets(len(model_names))
    colors = sns.color_palette()

    fig, (ax,) = _tissue_figure(len(tissues))
    for k, model in enumerate(model_names):
        d = evaluation_df[evaluation_df['model'] == model]
        vals = d.set_index('tissue')['rocauc'].reindex(tissues).to_numpy(dtype=float)
        ax.bar(np.arange(len(tissues)) + offsets[k], vals, w, color=colors[k],
               label=model)   # NaN bars are simply not drawn
    ax.axhline(0.5, color='black', linestyle='dotted', linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel('ROC AUC')
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    _tissue_ticklabels(ax, tissues)

    if breast:
        fig.savefig(output_dir + '/plt_rocauc_breast_' + feature_selection + '.png', dpi=DPI)
    else:
        fig.savefig(output_dir + '/plt_rocauc_all_' + feature_selection + '.png', dpi=DPI)
    plt.close(fig)

    df__ = (evaluation_df.dropna(subset=['rocauc'])
            .drop(columns=['acc', 'n_0', 'n_1'])
            .melt(id_vars=['model', 'tissue']))
    df__ = df__[['model', 'variable', 'value', 'tissue']]
    if breast:
        df__.to_csv(output_dir + '/evaluation_df_breast_rocauc.csv', index=False)
    else:
        df__.to_csv(output_dir + '/evaluation_df_rocauc.csv', index=False)


def plot_combined_f1(
        evaluation_df, feature_selection, output_dir, breast=False, tissues=None):
    '''
    Creates barplot of F1scores across all models. Tissues where ROC AUC
    is undefined (only one class in the testing dataset) are left blank. Saves
    as png.
    '''
    evaluation_df = evaluation_df.copy()
    evaluation_df.columns = ['model', 'tissue', 'acc', 'rocauc', 'f1', 'n_0', 'n_1']
    if breast==True:
        evaluation_df = evaluation_df[evaluation_df['tissue']=='breast']
    evaluation_df['model'] = evaluation_df['model'].replace(MODEL_NAMES)
    evaluation_df['f1'] = pd.to_numeric(evaluation_df['f1'], errors='coerce')
    if tissues is None:
        tissues = tissue_order(evaluation_df['tissue'])
    model_names = sorted(evaluation_df['model'].unique())
    offsets, w = _bar_offsets(len(model_names))
    colors = sns.color_palette()

    fig, (ax,) = _tissue_figure(len(tissues))
    for k, model in enumerate(model_names):
        d = evaluation_df[evaluation_df['model'] == model]
        vals = d.set_index('tissue')['f1'].reindex(tissues).to_numpy(dtype=float)
        ax.bar(np.arange(len(tissues)) + offsets[k], vals, w, color=colors[k],
               label=model)   # NaN bars are simply not drawn
    ax.axhline(0.5, color='black', linestyle='dotted', linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel('f1')
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    _tissue_ticklabels(ax, tissues)

    if breast:
        fig.savefig(output_dir + '/plt_f1_breast_' + feature_selection + '.png', dpi=DPI)
    else:
        fig.savefig(output_dir + '/plt_f1_all_' + feature_selection + '.png', dpi=DPI)
    plt.close(fig)

    df__ = (evaluation_df.dropna(subset=['f1'])
            .drop(columns=['acc', 'n_0', 'n_1'])
            .melt(id_vars=['model', 'tissue']))
    df__ = df__[['model', 'variable', 'value', 'tissue']]
    if breast:
        df__.to_csv(output_dir + '/evaluation_df_breast_f1.csv', index=False)
    else:
        df__.to_csv(output_dir + '/evaluation_df_f1.csv', index=False)


def plot_combined_acc(
        evaluation_df, feature_selection, output_dir, breast=False, tissues=None):
    '''
    Creates barplot of acc scores across all models. Saves as png.
    '''
    evaluation_df = evaluation_df.copy()
    evaluation_df.columns = ['model', 'tissue', 'acc', 'rocauc', 'f1', 'n_0', 'n_1']
    if breast==True:
        evaluation_df = evaluation_df[evaluation_df['tissue']=='breast']
    evaluation_df['model'] = evaluation_df['model'].replace(MODEL_NAMES)
    if tissues is None:
        tissues = tissue_order(evaluation_df['tissue'])
    df__ = evaluation_df
    df__['n_0_plus_n_1'] = (df__['n_0'] + df__['n_1'])

    df__.loc[df__['n_0_plus_n_1']==0, 'n_0'] = -1
    df__.loc[df__['n_0_plus_n_1']==0, 'n_1'] = -1

    df__['acc_class0'] = df__['acc'] * (df__['n_0']/(df__['n_0']+df__['n_1']))
    df__['acc_class1'] = df__['acc'] * (df__['n_1']/(df__['n_0']+df__['n_1']))

    df__.loc[df__['n_0_plus_n_1']==0, 'acc_class0'] = 0
    df__.loc[df__['n_0_plus_n_1']==0, 'acc_class1'] = 0

    df__.loc[df__['n_0_plus_n_1']==0, 'n_0'] = 0
    df__.loc[df__['n_0_plus_n_1']==0, 'n_1'] = 0

    df__ = df__.drop(columns=['acc', 'n_0_plus_n_1', 'rocauc'])

    model_names = sorted(df__['model'].unique())
    offsets, w = _bar_offsets(len(model_names))

    fig, (ax,) = _tissue_figure(len(tissues))

    x_all, labels_all = [], []
    for k, model in enumerate(model_names):
        d = df__[df__['model'] == model].set_index('tissue').reindex(tissues)
        x = np.arange(len(tissues)) + offsets[k]
        bottom = np.zeros(len(tissues))
        for count, (label, col) in enumerate([('sensitive', 'acc_class0'),
                                              ('resistant', 'acc_class1')]):
            vals = np.nan_to_num(d[col].to_numpy(dtype=float))
            n = d['n_' + str(count)].to_numpy(dtype=float)
            p = ax.bar(x, vals, w * 0.9, bottom=bottom, color=f'C{count}',
                       label=label if k == 0 else None)
            ax.bar_label(p, labels=[str(int(v)) if v > 0 else '' for v in n],
                         label_type='center', fontsize=7)
            bottom += vals
        x_all.extend(x)
        labels_all.extend([model] * len(tissues))

    # row 1: model names under each bar; row 2: tissue names under each group
    order = np.argsort(x_all)
    ax.set_xticks(np.array(x_all)[order])
    ax.set_xticklabels(np.array(labels_all)[order], rotation=90, fontsize=8)
    ax.tick_params(axis='x', length=0)
    _tissue_textlabels(ax, tissues)

    ax.set_ylim(0, 1)
    ax.set_ylabel('accuracy')
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))

    if breast==True:
        fig.savefig(output_dir + '/plt_accuracy_breast_' + feature_selection + '.png', dpi=DPI)
        df__.to_csv(output_dir + '/evaluation_df_breast_acc.csv', index=False)
    else:
        fig.savefig(output_dir + '/plt_accuracy_all_' + feature_selection + '.png', dpi=DPI)
        df__.to_csv(output_dir + '/evaluation_df_acc.csv', index=False)
    plt.close(fig)


def plot_confusion_matrix(
        y_test, y_pred, output_dir, model_name, nn=False):
    '''
    Plots confusion matrix and saves as png.
    '''
    if not nn:
        ConfusionMatrixDisplay.from_predictions(
            np.array([y_test.astype(np.float32)]).T,
            (y_pred).astype(int), display_labels=[0,1])
        plt.savefig(output_dir + '/confusion/plt_confusion_' + model_name + '.png')
        plt.close()
    else:
        ConfusionMatrixDisplay.from_predictions(
            np.array([y_test.astype(np.float32)]).T,
            (y_pred>=.5).astype(int), display_labels=[0,1])
        plt.savefig(output_dir + '/confusion/plt_confusion_' + model_name + '.png')
        plt.close()
METRIC_TITLES = {'acc': 'Accuracy', 'rocauc': 'ROCAUC', 'rmse': 'RMSE',
                 'mae': 'MAE', 'pearson': 'Pearson r', 'spearman': 'Spearman ρ'}
PNG_NAMES = {'acc': 'accuracy'}   # plot_combined_acc saves plt_accuracy_*.png


def stitch_pngs(output_dir, data_type, metrics=('acc', 'rocauc')):
    '''
    Puts resulting pngs from all feature selection methods into md and html reports.
    Images are shown at their natural size (no scaling) so tissue columns line up.
    Feature selections whose plots were not produced are skipped.
    '''
    report_str = ['# Report', '', '## Data Distribution', '']
    report_str.append('![data split](data_split.png)')

    feature_selections = ['drug', 'drug_cosmic', 'pearson']
    for metric in metrics:
        png_metric = PNG_NAMES.get(metric, metric)
        for feature_select in feature_selections:
            png = f'{feature_select}_{data_type}/plt_{png_metric}_all_{feature_select}.png'
            if not os.path.isfile(os.path.join(output_dir, png)):
                continue
            report_str.extend(['', f'## Evaluation - {METRIC_TITLES.get(metric, metric)} '
                                   f'({feature_select})', ''])
            if metric == 'rocauc':
                report_str.extend(['### (for tissues that contain both classes in the testing dataset)', ''])
            report_str.append(f'![{metric} all]({png})')

    md = '\n'.join(report_str) + '\n'
    with open(f'{output_dir}/report_{data_type}.md', 'w') as f:
        f.write(md)
    html = markdown.markdown(md)
    # keep images at natural size so every plot uses the same pixel scale
    html = ('<html><head><style>img { max-width: none; display: block; }'
            '</style></head><body>' + html + '</body></html>')
    with open(f'{output_dir}/report_{data_type}.html', 'w') as f:
        f.write(html)


def comparison_plt(output_dir, metrics=('acc', 'rocauc')):
    '''
    Make breast-only comparison plots for each metric across all models and
    feature selection methods.
    '''
    dfs = []
    for d in sorted(os.listdir(output_dir)):
        path = os.path.join(output_dir, d, 'evaluation_df.csv')
        if '.' in d or not os.path.isfile(path):
            continue
        df = pd.read_csv(path)
        df = df[df['tissue'] == 'breast'].copy()
        df['fts'] = d.replace('drug_cosmic', 'drugcosmic').replace('drug', 'drug')
        dfs.append(df)
    if not dfs:
        return
    df_all = pd.concat(dfs, ignore_index=True)
    df_all['features0'] = df_all['fts'].str.split('_').str[0]
    df_all['features'] = df_all['fts'].str.split('_', n=1).str[1]

    for metric in metrics:
        if metric not in df_all.columns:
            continue
        title = METRIC_TITLES.get(metric, metric.upper())
        fig = plt.figure(figsize=(8, 5))
        (
            so.Plot(df_all, 'features0', metric, color='features', marker='model')
            .add(so.Dots(pointsize=10), so.Jitter(.9))
            .label(title=f'Model {title} Comparison', x='Feature Selection Method', y=title)
            .on(fig)
            .plot()
        )
        if fig.legends:
            legend = fig.legends[0]
            legend.set_loc('center left')
            legend.set_bbox_to_anchor((1.0, 0.5), transform=fig.transFigure)
        fig.savefig(f'{output_dir}/comparison_{metric}.png', bbox_inches='tight', dpi=300)
        plt.close(fig)


def stitch_pngs_breast_only(output_dir, img_width=700, metrics=('acc', 'rocauc')):
    '''
    Puts the breast-only pngs into md and html reports.
    In the html, every image is shown at the same width (img_width px).
    '''
    report_str = ['# Report - Breast Only', '', '## Data Distribution', '']
    report_str.append('![data split](data_split_breast.png)')
    if os.path.isfile(f'{output_dir}/breast_ic50.png'):
        report_str.extend(['', '## Drug Response (IC50)', ''])
        report_str.append('![breast ic50](breast_ic50.png)')
    for metric in metrics:
        if not os.path.isfile(f'{output_dir}/comparison_{metric}.png'):
            continue
        report_str.extend(['', f'## Evaluation - {METRIC_TITLES.get(metric, metric)}', ''])
        report_str.append(f'![{metric}](comparison_{metric}.png)')

    pred_pngs = [d for d in sorted(os.listdir(output_dir))
                 if os.path.isfile(os.path.join(output_dir, d, 'breast_predictions.png'))]
    if pred_pngs:
        for d in pred_pngs:
            report_str.extend(['', f'### {d}', '',
                               f'![predictions {d}]({d}/breast_predictions.png)'])

    pred_pngs = [d for d in sorted(os.listdir(output_dir))
                 if os.path.isfile(os.path.join(output_dir, d, 'breast_predictions.png'))]
    if pred_pngs:
        report_str.extend(['', '## Test Predictions', '',
                           'Breast test cell lines for each model (classification: '
                           'correct or incorrect; regression: predicted vs actual IC50). '
                           'Training and validation cell lines in gray.'])
        for d in pred_pngs:
            report_str.extend(['', f'### {d}', '',
                               f'![predictions {d}]({d}/breast_predictions.png)'])

    md = '\n'.join(report_str) + '\n'
    with open(output_dir + '/report_breast.md', 'w') as f:
        f.write(md)

    html = markdown.markdown(md)
    html = ('<html><head><style>'
            f'img {{ width: {img_width}px; height: auto; display: block; }}'
            '</style></head><body>' + html + '</body></html>')
    with open(output_dir + '/report_breast.html', 'w') as f:
        f.write(html)

def regression_metrics(y_true, y_pred):
    '''Metrics for one tissue (or all tissues). Correlations need >= 3 samples.'''
    y_true, y_pred = np.ravel(y_true).astype(float), np.ravel(y_pred).astype(float)
    n = len(y_true)
    enough = n >= 3 and np.std(y_true) > 0 and np.std(y_pred) > 0
    return {
        'rmse': np.sqrt(skm.mean_squared_error(y_true, y_pred)),
        'mae': skm.mean_absolute_error(y_true, y_pred),
        'pearson': stats.pearsonr(y_true, y_pred)[0] if enough else np.nan,
        'spearman': stats.spearmanr(y_true, y_pred)[0] if enough else np.nan,
        'n': n}


def plot_combined_regression(
        evaluation_df, feature_selection, output_dir, metric='spearman',
        breast=False, tissues=None):
    '''
    Barplot of one regression metric per tissue across all models, in the same
    layout as plot_combined_rocauc. Undefined values (too few samples) are blank.
    '''
    evaluation_df = evaluation_df.copy()
    evaluation_df.columns = REG_COLUMNS
    if breast:
        evaluation_df = evaluation_df[evaluation_df['tissue'] == 'breast']
    evaluation_df['model'] = evaluation_df['model'].replace(MODEL_NAMES)
    evaluation_df[metric] = pd.to_numeric(evaluation_df[metric], errors='coerce')
    if tissues is None:
        tissues = tissue_order(evaluation_df['tissue'])
    model_names = sorted(evaluation_df['model'].unique())
    offsets, w = _bar_offsets(len(model_names))
    colors = sns.color_palette()

    fig, (ax,) = _tissue_figure(len(tissues))
    for k, model in enumerate(model_names):
        d = evaluation_df[evaluation_df['model'] == model]
        vals = d.set_index('tissue')[metric].reindex(tissues).to_numpy(dtype=float)
        ax.bar(np.arange(len(tissues)) + offsets[k], vals, w, color=colors[k], label=model)

    if metric in ('r2', 'pearson', 'spearman'):
        ax.axhline(0, color='black', linewidth=1)
        lo = np.nanmin(evaluation_df[metric].to_numpy(dtype=float), initial=0)
        ax.set_ylim(min(-0.2, lo * 1.1), 1)   # R² can go well below 0
    else:
        ax.set_ylim(0, None)
    ax.set_ylabel(REG_LABELS[metric])
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    _tissue_ticklabels(ax, tissues)

    tag = 'breast' if breast else 'all'
    fig.savefig(f'{output_dir}/plt_{metric}_{tag}_{feature_selection}.png', dpi=DPI)
    plt.close(fig)

    evaluation_df.to_csv(f'{output_dir}/evaluation_df_{tag}_regression.csv', index=False)


def plot_pred_vs_true(y_true, preds, tissue, output_dir, feature_selection):
    '''
    Predicted vs true scatter, one panel per model, colored by tissue.
    preds: dict {model_name: y_pred}. Replaces the confusion matrix for regression.
    '''
    y_true = np.ravel(np.asarray(y_true, dtype=float))
    tissue = np.asarray(tissue)
    names = sorted(preds)
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.4),
                             sharex=True, sharey=True, squeeze=False)
    lims = [np.nanmin(y_true), np.nanmax(y_true)]
    palette = dict(zip(sorted(set(tissue)), sns.color_palette('tab20', len(set(tissue)))))

    for ax, name in zip(axes[0], names):
        y_pred = np.ravel(np.asarray(preds[name], dtype=float))
        for t, c in palette.items():
            m = tissue == t
            ax.scatter(y_true[m], y_pred[m], s=12, color=c, label=t, alpha=0.8)
        ax.plot(lims, lims, color='black', linestyle='dotted', linewidth=1)
        r = regression_metrics(y_true, y_pred)
        ax.set_title(f"{MODEL_NAMES.get(name, name)}\nρ={r['spearman']:.2f}  RMSE={r['rmse']:.2f}",
                     fontsize=9)
        ax.set_xlabel('true')
    axes[0][0].set_ylabel('predicted')
    axes[0][-1].legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{output_dir}/plt_pred_vs_true_{feature_selection}.png', dpi=DPI,
                bbox_inches='tight')
    plt.close(fig)


def plot_label_distribution(metadata, y, output_dir, tissues=None):
    '''
    Regression replacement for plot_split: distribution of the continuous label
    per tissue, split by train/val/test, with sample counts.
    '''
    df = metadata[['tissue', 'train_val_test']].copy()
    df['label'] = np.ravel(np.asarray(y, dtype=float))
    if tissues is None:
        tissues = tissue_order(df['tissue'])[1:]   # no 'all_tissues' row in metadata
    fig, ax = plt.subplots(figsize=(LEFT_IN + len(tissues) * GROUP_IN + RIGHT_IN, 4.5))
    sns.boxplot(data=df, x='tissue', y='label', hue='train_val_test', order=tissues,
                hue_order=['train', 'val', 'test'], palette='icefire', fliersize=2, ax=ax)
    counts = df.groupby(['tissue', 'train_val_test']).size().unstack(fill_value=0)
    ax.set_xticks(range(len(tissues)))
    ax.set_xticklabels(
        [f"{t}\n({'/'.join(str(counts.loc[t].get(s, 0)) for s in ['train', 'val', 'test'])})"
         if t in counts.index else t for t in tissues],
        rotation=45, ha='right', rotation_mode='anchor', fontsize=8)
    ax.set_xlabel('tissue (n train/val/test)')
    ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(output_dir + '/data_split.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)