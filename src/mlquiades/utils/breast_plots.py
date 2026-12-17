'''
Breast-only IC50 plots: breast cell lines ranked by IC50 and shaped by BRCA
status, coloured by response, by data split, and by whether each model
predicted the test cell lines correctly.
'''
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from .plotting import DPI, MODEL_NAMES

BRCA_MARKERS = {'WT': 's', 'ND': 'o', 'nan': 'o', 'MU': '^'}
_BRIGHT = sns.color_palette('bright')
RESPONSE_COLORS = {'sensitive': _BRIGHT[0], 'resistant': _BRIGHT[1]}
SPLIT_COLORS = {'train': _BRIGHT[0], 'val': _BRIGHT[1], 'test': _BRIGHT[2]}
PRED_COLORS = {'correct': _BRIGHT[0], 'incorrect': _BRIGHT[3],
               'train/val (not predicted)': '#b0b0b0'}


def _norm_name(names):
    '''Same normalisation as main.norm_cell_line: lower case, letters and digits only.'''
    return pd.Series(names, dtype=str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)


def breast_ic50_table(metadata, brca_path=None):
    '''
    Breast cell lines from metadata (needs 'cell line', 'tissue', 'label',
    'train_val_test', 'ln_ic50'), ranked by IC50, with BRCA status from the
    metadata tsv ('cell line' and 'brca' columns). Cell lines missing from the
    tsv get brca 'nan'.
    '''
    b = metadata[metadata['tissue'] == 'breast'].copy()
    b['key'] = _norm_name(b['cell line']).to_numpy()
    b['brca'] = 'nan'
    if brca_path and os.path.isfile(brca_path):
        meta = pd.read_csv(brca_path, sep='\t')
        meta['key'] = _norm_name(meta['cell line']).to_numpy()
        brca = meta.drop_duplicates('key').set_index('key')['brca']
        b['brca'] = b['key'].map(brca).fillna('nan').astype(str)
    b['response'] = np.where(b['label'] == 1, 'resistant', 'sensitive')
    b = b.sort_values('ln_ic50', kind='stable').reset_index(drop=True)
    b['rank'] = np.arange(len(b))
    return b


def ic50_threshold(metadata):
    '''
    IC50 cut-off between the classes, taken as the midpoint between the highest
    sensitive and the lowest resistant IC50 over all tissues. None if the
    classes overlap (then the labels were not set by one IC50 cut-off).
    '''
    sens = metadata.loc[metadata['label'] == -1, 'ln_ic50']
    res = metadata.loc[metadata['label'] == 1, 'ln_ic50']
    if len(sens) == 0 or len(res) == 0 or sens.max() >= res.min():
        return None
    return (sens.max() + res.min()) / 2


def _ranked_scatter(ax, b, hue, palette, hue_title, title, threshold):
    styles = [s for s in BRCA_MARKERS if s in set(b['brca'])]
    sns.scatterplot(data=b, x='rank', y='ln_ic50', hue=hue, palette=palette,
                    hue_order=[h for h in palette if h in set(b[hue])],
                    style='brca', style_order=styles, markers=BRCA_MARKERS,
                    s=45, edgecolor='none', ax=ax)
    if threshold is not None:
        ax.hlines(threshold, b['rank'].min(), b['rank'].max(), colors='#00ff00',
                  linestyles='dashed')
    ax.set_xlabel('ranked breast cancer cell line', fontsize=16)
    ax.set_ylabel('IC50', fontsize=16)
    if title:
        ax.set_title(title, fontsize=16)
    handles, labels = ax.get_legend_handles_labels()
    labels = [hue_title if l == hue else l for l in labels]
    ax.legend(handles, labels, loc='upper left')


def plot_breast_ic50(metadata, output_dir, brca_path=None):
    '''
    Two panels of breast cell lines ranked by IC50, shaped by BRCA status:
    coloured by response (sensitive/resistant) and by data split.
    Saves breast_ic50.png.
    '''
    b = breast_ic50_table(metadata, brca_path)
    if b.empty:
        return
    threshold = ic50_threshold(metadata)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    _ranked_scatter(axes[0], b, 'response', RESPONSE_COLORS, 'response',
                    'Drug Response', threshold)
    _ranked_scatter(axes[1], b, 'train_val_test', SPLIT_COLORS, 'data split',
                    'Data Split', threshold)
    fig.savefig(output_dir + '/breast_ic50.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def plot_breast_predictions(metadata, metadata_test, output_dir, feature_label,
                            brca_path=None):
    '''
    One panel per model: breast cell lines ranked by IC50, shaped by BRCA
    status. Test cell lines are coloured by whether the model predicted their
    class correctly; training and validation cell lines are gray.
    metadata_test needs '<model>_ypred' columns (NN outputs are probabilities,
    thresholded at 0.5; the others are -1/1 labels). Saves
    breast_predictions.png in output_dir.
    '''
    b = breast_ic50_table(metadata, brca_path)
    if b.empty:
        return
    threshold = ic50_threshold(metadata)
    t = metadata_test[metadata_test['tissue'] == 'breast'].copy()
    t['key'] = _norm_name(t['cell line']).to_numpy()
    t = t.drop_duplicates('key').set_index('key')
    models = [c[:-len('_ypred')] for c in metadata_test.columns if c.endswith('_ypred')]

    ncols = 2
    nrows = int(np.ceil((len(models) + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 5.5 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax, model in zip(axes, models):
        pred = b['key'].map(t[model + '_ypred'])
        if model == 'nn_hb':
            pred_class = np.where(pred >= .5, 1, -1)
        else:
            pred_class = np.where(pred > 0, 1, -1)
        is_test = b['train_val_test'].eq('test') & pred.notna()
        d = b.copy()
        d['prediction'] = np.where(~is_test, 'train/val (not predicted)',
                                   np.where(pred_class == d['label'], 'correct', 'incorrect'))
        n_test = int(is_test.sum())
        n_ok = int((d['prediction'] == 'correct').sum())
        name = MODEL_NAMES.get(model, model)
        _ranked_scatter(ax, d, 'prediction', PRED_COLORS, 'test prediction',
                        f'{name}: {n_ok}/{n_test} test cell lines correct', threshold)
        ax.get_legend().remove()
    # one shared legend in the first empty panel
    handles, labels = axes[0].get_legend_handles_labels()
    labels = ['test prediction' if l == 'prediction' else l for l in labels]
    for ax in axes[len(models):]:
        ax.axis('off')
    axes[len(models)].legend(handles, labels, loc='center', fontsize=13, frameon=False)
    fig.suptitle(f'Breast test predictions ({feature_label})', fontsize=18)
    fig.tight_layout()
    fig.savefig(output_dir + '/breast_predictions.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def plot_breast_regression(metadata, metadata_test, output_dir, feature_label,
                           brca_path=None):
    '''
    Regression version of plot_breast_predictions: one panel per model, breast
    cell lines ranked by actual IC50 and shaped by BRCA status. For each test
    cell line the actual IC50 (filled) and the predicted IC50 (open) are joined
    by a line whose length is the error, labelled with |predicted - actual|;
    the title gives the RMSE over the breast test cell lines.
    Training and validation cell lines are gray. metadata_test needs
    '<model>_ypred' columns on the IC50 scale. Saves breast_predictions.png.
    '''
    b = breast_ic50_table(metadata, brca_path)
    if b.empty:
        return
    threshold = ic50_threshold(metadata)
    t = metadata_test[metadata_test['tissue'] == 'breast'].copy()
    t['key'] = _norm_name(t['cell line']).to_numpy()
    t = t.drop_duplicates('key').set_index('key')
    models = [c[:-len('_ypred')] for c in metadata_test.columns if c.endswith('_ypred')]
    c_actual, c_pred = _BRIGHT[0], _BRIGHT[3]

    ncols = 2
    nrows = int(np.ceil((len(models) + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 5.5 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax, model in zip(axes, models):
        d = b.copy()
        d['pred'] = d['key'].map(t[model + '_ypred']).astype(float)
        is_test = d['train_val_test'].eq('test') & d['pred'].notna()
        rest, test = d[~is_test], d[is_test]
        for brca, m in BRCA_MARKERS.items():
            r = rest[rest['brca'] == brca]
            ax.scatter(r['rank'], r['ln_ic50'], marker=m, s=45, color='#b0b0b0', linewidths=0)
            s = test[test['brca'] == brca]
            ax.scatter(s['rank'], s['ln_ic50'], marker=m, s=55, color=c_actual, linewidths=0, zorder=3)
            ax.scatter(s['rank'], s['pred'], marker=m, s=55, facecolors='none',
                       edgecolors=c_pred, linewidths=1.5, zorder=3)
        ax.vlines(test['rank'], test['ln_ic50'], test['pred'], colors=c_pred, linewidth=1.2, zorder=2)
        err = (test['pred'] - test['ln_ic50']).abs()
        for x, y0, y1, e in zip(test['rank'], test['ln_ic50'], test['pred'], err):
            ax.annotate(f'{e:.1f}', (x, (y0 + y1) / 2), xytext=(4, 0), textcoords='offset points',
                        fontsize=8, color=c_pred, va='center')
        if threshold is not None:
            ax.hlines(threshold, d['rank'].min(), d['rank'].max(), colors='#00ff00',
                      linestyles='dashed')
        name = MODEL_NAMES.get(model, model)
        if len(err):
            rmse = np.sqrt((err ** 2).mean())
            score = f'RMSE {rmse:.1f} ({len(err)} test cell lines)'
        else:
            score = 'no test cell lines'
        ax.set_title(f'{name}: {score}', fontsize=16)
        ax.set_xlabel('ranked breast cancer cell line', fontsize=16)
        ax.set_ylabel('IC50', fontsize=16)

    # one shared legend in the first empty panel
    from matplotlib.lines import Line2D
    present = [s for s in BRCA_MARKERS if s in set(b['brca'])]
    handles = [Line2D([], [], linestyle='none', label='IC50'),
               Line2D([], [], marker='s', linestyle='none', color=c_actual, label='actual (test)'),
               Line2D([], [], marker='s', linestyle='none', markerfacecolor='none',
                      markeredgecolor=c_pred, label='predicted (test)'),
               Line2D([], [], color=c_pred, label='|predicted - actual|'),
               Line2D([], [], marker='s', linestyle='none', color='#b0b0b0',
                      label='train/val (not predicted)'),
               Line2D([], [], linestyle='none', label='brca')]
    handles += [Line2D([], [], marker=BRCA_MARKERS[s], linestyle='none', color='#333333', label=s)
                for s in present]
    for ax in axes[len(models):]:
        ax.axis('off')
    axes[len(models)].legend(handles=handles, loc='center', fontsize=13, frameon=False)
    fig.suptitle(f'Breast test predictions ({feature_label})', fontsize=18)
    fig.tight_layout()
    fig.savefig(output_dir + '/breast_predictions.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)
