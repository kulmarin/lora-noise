import pandas as pd

df = pd.read_pickle('../../data/NoisyAG-News.pkl')
print(len(df), 'rows')
print(df.columns.tolist())

chosen_cols = [ 'label', 'gt',  'text' ]
df1 = df.rename(columns={'human_best_label': 'label', 'ground_truth': 'gt'})
df1[chosen_cols].to_csv(r'noise_best.csv', header=None, index=None, sep=' ', mode='a')

df3 = df.rename(columns={'human_middle_label': 'label', 'ground_truth': 'gt'})
df3[chosen_cols].to_csv(r'noise_middle.csv', header=None, index=None, sep=' ', mode='a')


df2 = df.rename(columns={'human_worst_label': 'label', 'ground_truth': 'gt'})
df2[chosen_cols].to_csv(r'noise_worst.csv', header=None, index=None, sep=' ', mode='a')


