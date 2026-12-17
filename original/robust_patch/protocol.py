"""Fixed before measuring the reference-first questions."""
PROMPTS=('source','source_rev','test','test_rev')
ROLES=('ab','ba')
METHODS={
'robust':'IG candidates · measured minimum',
'mean':'IG candidates · measured mean',
'measured_two':'Two original sets · measured minimum',
'predicted_pool':'IG candidates · predicted minimum',
'max_min':'Original Max-Min IG',
'sum_ig':'Original Sum IG',
'ig_joint':'Combined IG · direct top 8',
'ig_ab':'AB-only IG',
'ig_ba':'BA-only IG',
'uniform':'Equal probabilities for both IG sets',
'grad_robust':'Gradient × Δ candidates · measured minimum',
'grad_max_min':'Gradient × Δ · best of two by prediction',
'grad_joint':'Gradient × Δ · combined top 8',
'feature':'Feature change · top 8 by L2 norm',
'random':'Uniform sample of 8 positions · 10 draws',
'random_search':'Random search with equal candidate count',
'matched_search':'Permutation within feature-change strata · equal candidate count',
'oracle':'IG candidates · post hoc upper bound',
}
THRESHOLDS=(.001,.01,.05,.10,.20,.30,.50)
SAMPLES=20000
SEED=4710
# Primary metric: condition-wise minimum over all four *signed* test effects,
# averaged equally over conditions in pair, then over pairs. No threshold.
PRIMARY=('robust','mean')
