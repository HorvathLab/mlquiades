import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler
from . import *

def pearson(
        X_train_, X_val_, X_test, pearson_train):
    '''
    Performs Pearson correlation between every feature and the y-label values
    in the training data only. Maintains features that have a rho value of greater
    than or equal to .3.
    '''
    f = X_train_.apply(lambda c: stats.pearsonr(c.to_numpy(), pearson_train.to_numpy().\
            reshape((pearson_train.shape[0],))), axis=0)
    f=f.transpose()
    f.columns = ['rho','pvalue']
    f = pd.DataFrame(f).sort_values(by='rho', ascending=False)
    genes = f.index[f.rho.abs()>=.3]

    X_train_ = X_train_.loc[:, X_train_.columns.isin(genes)]
    X_val_ = X_val_.loc[:, X_val_.columns.isin(genes)]
    X_test = X_test.loc[:, X_test.columns.isin(genes)]

    return X_train_, X_val_, X_test

def gene_of(col):
    '''
    Gene a feature column belongs to: the text before the first '_', after
    skipping an 'snv_var_'/'snv_ref_' prefix, so SNV columns named
    snv_var_<gene>_... are matched on <gene> instead of 'snv'. Columns already
    named gene-first (<gene>_snv_var_...) are unaffected.
    '''
    col = str(col)
    for p in ('snv_var_', 'snv_ref_'):
        if col.startswith(p):
            col = col[len(p):]
    return col.split('_')[0]

def drug_genes(
        data_dir, df, genes_file):
    '''
    Reads in file containing cdk4- and cdk6-related genes. Maintains only
    features that are in that list.
    '''
    genes = pd.read_csv(data_dir + genes_file, header=None).iloc[:,0].to_list()
    genes = [x.lower() for x in genes]
    x = pd.DataFrame([gene_of(x) for x in df.columns])
    x = df.columns[x.isin(['label', 'cell line', 'tissue'] + genes)[0]]
    df = df.loc[:, x]

    return df, genes

def drug_cosmic_genes(
        data_dir, df, drug_genes_filename, cosmic_genes_filename):
    '''
    Reads in files containing drug- and COSMIC/cancer-related genes. Maintains
    only features that are in that list.
    '''
    cosmic_genes = pd.read_csv(data_dir + cosmic_genes_filename, sep='\t')
    cosmic_genes = cosmic_genes['Gene Symbol'].unique()
    cosmic_genes = [x.lower() for x in cosmic_genes]
    df_, genes = drug_genes(data_dir, df, drug_genes_filename)
    df_genes = pd.DataFrame(genes + cosmic_genes)
    genes = df_genes.iloc[:, 0].unique().tolist()
    x = pd.DataFrame([gene_of(x) for x in df.columns])
    x = df.columns[x.isin(['label', 'cell line', 'tissue'] + genes)[0]]
    df = df.loc[:, x]
    
    return df

def split_data(
        output_dir, df, task='classification'):
    '''
    Splits data into training, validation and testing datasets. [Splitting
    intentionally includes data from both classes (-1 and 1). Since there is
    a class imbalance and 100 of the samples are sensitive, the split is
    60-20-20 for the samples in that class. The remaining samples are also
    split 60-20-20 within each tissue type.]
    '''
    #first separate breast cancer cell lines that are her2-/hr+ since palbociclib is useful for those
    df_herneghrpos = df[df['her_neg_hr_pos']==1]
    df_not_herneghrpos = df[df['her_neg_hr_pos']!=1]
    
    # isolate the data that pertains to the sensitive class
    df_sensitive = df_not_herneghrpos[df_not_herneghrpos['label']==-1]
    breast_sensitive = df_sensitive[df_sensitive['tissue']=='breast']
    df_sensitive = df_sensitive[df_sensitive['tissue']!='breast']
    X_train_sensitive, X_valtest_sensitive, y_train_sensitive, y_valtest_sensitive = train_test_split(
        df_sensitive, df_sensitive['label'], test_size=.4)
    X_val_sensitive, X_test_sensitive, y_val_sensitive, y_test_sensitive = train_test_split(
        X_valtest_sensitive, y_valtest_sensitive, test_size=.5)
    
    # isolate the data that pertains to the resistant class
    X_train_resistant = pd.DataFrame()
    X_val_resistant = pd.DataFrame()
    X_test_resistant = pd.DataFrame()
    y_train_resistant = pd.DataFrame()
    y_val_resistant = pd.DataFrame()
    y_test_resistant = pd.DataFrame()
    leftover_resistant = pd.DataFrame()
    df_resistant = df_not_herneghrpos[df_not_herneghrpos['label']==1]
    breast_resistant = df_resistant[df_resistant['tissue']=='breast']
    df_resistant = df_resistant[df_resistant['tissue']!='breast']
    
    # breast cancer samples - split so that you have both classes in train, val and test (if possible)
    X_train_sensitive_b = pd.DataFrame()
    X_val_sensitive_b = pd.DataFrame()
    X_test_sensitive_b = df_herneghrpos[df_herneghrpos['label']==-1]
    y_train_sensitive_b = pd.DataFrame()
    y_val_sensitive_b = pd.DataFrame()
    y_test_sensitive_b = df_herneghrpos[df_herneghrpos['label']==-1]['label']
    X_train_resistant_b = pd.DataFrame()
    X_val_resistant_b = pd.DataFrame()
    X_test_resistant_b = df_herneghrpos[df_herneghrpos['label']==1]
    y_train_resistant_b = pd.DataFrame()
    y_val_resistant_b = pd.DataFrame()
    y_test_resistant_b = df_herneghrpos[df_herneghrpos['label']==1]['label']
    
    if len(breast_sensitive)>0:
        X_train_sensitive_b, X_val_sensitive_b, y_train_sensitive_b, y_val_sensitive_b = train_test_split(
            breast_sensitive, breast_sensitive['label'], test_size=.25)
        # X_val_sensitive_b, X_test_sensitive_b, y_val_sensitive_b, y_test_sensitive_b = train_test_split(
        #     X_valtest_sensitive_b, y_valtest_sensitive_b, test_size=.5)
    if len(breast_resistant)>0:
        X_train_resistant_b, X_val_resistant_b, y_train_resistant_b, y_val_resistant_b = train_test_split(
            breast_resistant, breast_resistant['label'], test_size=.25)
        # X_val_resistant_b, X_test_resistant_b, y_val_resistant_b, y_test_resistant_b = train_test_split(
        #     X_valtest_resistant_b, y_valtest_resistant_b, test_size=.5
    
    for tissue in df_resistant['tissue'].unique():
        df_resistant_tissue = df_resistant[df_resistant['tissue']==tissue]
        if df_resistant_tissue.shape[0]>3:
            X_train_tissue, X_valtest_tissue, y_train_tissue, y_valtest_tissue = train_test_split(
                df_resistant_tissue, df_resistant_tissue['label'], test_size=.4)
            X_val_tissue, X_test_tissue, y_val_tissue, y_test_tissue = train_test_split(
                X_valtest_tissue, y_valtest_tissue, test_size=.5)
            X_train_resistant = pd.concat([X_train_resistant, X_train_tissue])
            X_val_resistant = pd.concat([X_val_resistant, X_val_tissue])
            X_test_resistant = pd.concat([X_test_resistant, X_test_tissue])
            y_train_resistant = pd.concat([y_train_resistant, y_train_tissue])
            y_val_resistant = pd.concat([y_val_resistant, y_val_tissue])
            y_test_resistant = pd.concat([y_test_resistant, y_test_tissue])
        else:
            leftover_resistant = pd.concat([leftover_resistant, df_resistant_tissue])
    if leftover_resistant.shape[0]>=3:
        X_train_leftover, X_valtest_leftover, y_train_leftover, y_valtest_leftover = train_test_split(
            leftover_resistant, leftover_resistant['label'], test_size=.4)
        X_val_leftover, X_test_leftover, y_val_leftover, y_test_leftover = train_test_split(
            X_valtest_leftover, y_valtest_leftover, test_size=.5)
    elif leftover_resistant.shape[0]>0:
        # too few to split three ways: put them all in training
        X_train_leftover = leftover_resistant
        y_train_leftover = leftover_resistant['label']
        X_val_leftover = X_test_leftover = pd.DataFrame()
        y_val_leftover = y_test_leftover = pd.Series(dtype=float)

    if leftover_resistant.shape[0]<1:
        X_train_ = pd.concat([
            X_train_sensitive, X_train_resistant,
            X_train_resistant_b, X_train_sensitive_b])
        X_val_ = pd.concat([
            X_val_sensitive, X_val_resistant,
            X_val_sensitive_b, X_val_resistant_b])
        X_test = pd.concat([
            X_test_sensitive, X_test_resistant,
            X_test_sensitive_b, X_test_resistant_b])
        y_train_ = pd.concat([
            y_train_sensitive, y_train_resistant,
            y_train_sensitive_b, y_train_resistant_b])
        y_val_ = pd.concat([
            y_val_sensitive, y_val_resistant,
            y_val_sensitive_b, y_val_resistant_b])
        y_test = pd.concat([
            y_test_sensitive, y_test_resistant,
            y_test_sensitive_b, y_test_resistant_b])
    else:
        X_train_ = pd.concat([
            X_train_sensitive, X_train_resistant, 
            X_train_resistant_b, X_train_sensitive_b,
            X_train_leftover])
        X_val_ = pd.concat([
            X_val_sensitive, X_val_resistant,
            X_val_sensitive_b, X_val_resistant_b,
            X_val_leftover])
        X_test = pd.concat([
            X_test_sensitive, X_test_resistant,
            X_test_sensitive_b, X_test_resistant_b,
            X_test_leftover])
        y_train_ = pd.concat([
            y_train_sensitive, y_train_resistant,
            y_train_sensitive_b, y_train_resistant_b,
            y_train_leftover])
        y_val_ = pd.concat([
            y_val_sensitive, y_val_resistant,
            y_val_sensitive_b, y_val_resistant_b,
            y_val_leftover])
        y_test = pd.concat([
            y_test_sensitive, y_test_resistant,
            y_test_sensitive_b, y_test_resistant_b,
            y_test_leftover])
    if task == 'regression':
        # split was done on the binary class; the model targets are the continuous values
        y_train_, y_val_, y_test = (
            d[['for_pearson_calculation']].rename(columns={'for_pearson_calculation': 'label'})
            for d in (X_train_, X_val_, X_test))

    metadata_train = X_train_[['label', 'cell line', 'tissue']].copy()
    metadata_val = X_val_[['label', 'cell line', 'tissue']].copy()
    metadata_test = X_test[['label', 'cell line', 'tissue']].copy()
    # keep IC50 for the breast IC50 plots
    metadata_train['ln_ic50'] = X_train_['for_pearson_calculation'].to_numpy()
    metadata_val['ln_ic50'] = X_val_['for_pearson_calculation'].to_numpy()
    metadata_test['ln_ic50'] = X_test['for_pearson_calculation'].to_numpy()
    metadata_train['train_val_test'] = 'train'
    metadata_val['train_val_test'] = 'val'
    metadata_test['train_val_test'] = 'test'
    pearson_train = X_train_['for_pearson_calculation']

    drop_cols = ['label', 'cell line', 'tissue', 'for_pearson_calculation',
                 'her_neg_hr_pos']
    X_train_ = X_train_.drop(columns=drop_cols, errors='ignore')
    X_val_ = X_val_.drop(columns=drop_cols, errors='ignore')
    X_test = X_test.drop(columns=drop_cols, errors='ignore')
    
    metadata = pd.concat([metadata_train, metadata_val, metadata_test])
    grouped = []
    for type in ['train', 'val', 'test']:
        for tissue in metadata['tissue'].unique():
            meta_sub = metadata[metadata['tissue']==tissue]
            meta_sub = meta_sub[meta_sub['train_val_test']==type]
            grouped.append([type, tissue, ','.join(meta_sub['cell line'].tolist()),
                            meta_sub['label'].tolist().count(-1),
                            meta_sub['label'].tolist().count(1)])

    grouped = pd.DataFrame(grouped, columns=['train_val_test', 'tissue', 'cell lines', 'sensitive', 
                                             'resistant'])
    grouped.to_csv(output_dir + '/data_split.csv', index=False)
    grouped = grouped.melt(id_vars=['train_val_test', 'tissue'], value_vars=['sensitive',
                                                                             'resistant'])
    grouped = grouped.sort_values(by='tissue', ascending=True)
    
    all_tissues_df = []
    for type in ['train', 'val', 'test']:
        meta_sub = metadata[metadata['train_val_test']==type]
        all_tissues_df.append([type, 'all_tissues', meta_sub['label'].tolist().count(-1),
                            meta_sub['label'].tolist().count(1)])
    all_tissues_df = pd.DataFrame(all_tissues_df, columns=['train_val_test', 'tissue',
                                                               'sensitive', 'resistant'])
    all_tissues_df = all_tissues_df.melt(id_vars=['train_val_test', 'tissue'], 
                                         value_vars=['sensitive', 'resistant'])
    grouped = pd.concat([all_tissues_df, grouped])
    
    plot_split(grouped, output_dir)
    plot_split_tissue(grouped, output_dir, tissue='breast')
    
    return X_train_, y_train_, X_val_, y_val_, X_test, y_test, pearson_train, metadata

def select_features(
    data_dir, X_train_, X_val_, X_test, pearson_train, feature_selection, 
    drug_genes_filename=None, cosmic_genes_filename=None):
    '''
    Performs feature selection.
    '''
    
    if feature_selection == 'drug':
        X_train_, genes = drug_genes(data_dir, X_train_, drug_genes_filename)
        X_val_, genes = drug_genes(data_dir, X_val_, drug_genes_filename)
        X_test, genes = drug_genes(data_dir, X_test, drug_genes_filename)
    elif feature_selection == 'drug_cosmic':
        X_train_ = drug_cosmic_genes(
            data_dir=data_dir, df=X_train_,
            drug_genes_filename=drug_genes_filename,
            cosmic_genes_filename=cosmic_genes_filename)
        X_val_ = drug_cosmic_genes(
            data_dir=data_dir, df=X_val_,
            drug_genes_filename=drug_genes_filename,
            cosmic_genes_filename=cosmic_genes_filename)
        X_test = drug_cosmic_genes(
            data_dir=data_dir, df=X_test,
            drug_genes_filename=drug_genes_filename,
            cosmic_genes_filename=cosmic_genes_filename)
    elif feature_selection == 'pearson':
        X_train_, X_val_, X_test = pearson(X_train_, X_val_, X_test, pearson_train)
    
    return X_train_, X_val_, X_test

def scale_and_transform(X_train_, X_val_, X_test, min_samples=10):
    '''
    Scales and normalizes the training,
    validation and testing datasets.
    '''
    keep = (X_train_ > 0).sum(axis=0) >= min_samples
    X_train_, X_val_, X_test = X_train_.loc[:, keep], X_val_.loc[:, keep], X_test.loc[:, keep]

    scaler = StandardScaler()
    X_train_ = scaler.fit_transform(X_train_)
    X_val_ = scaler.transform(X_val_)
    X_test = scaler.transform(X_test)
    
    return X_train_, X_val_, X_test

def ros_run(X_train_, y_train_):
    '''
    Performs random oversampling on the training dataset only.
    '''
    
    ros = RandomOverSampler(random_state=0)
    X_train_, y_train_ = ros.fit_resample(X_train_, y_train_)
    return X_train_, y_train_