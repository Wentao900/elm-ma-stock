| target_view     | run                  | model               |        ic |   rank_ic |   direction_acc |       mcc |   sharpe |   ls_alpha_sharpe |   decile_spread_mean |   n_test |
|:----------------|:---------------------|:--------------------|----------:|----------:|----------------:|----------:|---------:|------------------:|---------------------:|---------:|
| native_abnormal | elm_ma_original      | elm_ma_original     | 0.0516874 | 0.0531507 |        0.535732 | 0.0649073 | 3.92712  |         1.46709   |           0.00602881 |     4029 |
| native_abnormal | elm_ma_local_causal  | elm_ma_local_causal | 0.0364863 | 0.0359367 |        0.533733 | 0.0599553 | 3.77708  |         0.297294  |           0.00273088 |     4029 |
| native_abnormal | lightgbm_abnormal_s1 | lightgbm_abnormal   | 0.0460372 | 0.0480002 |        0.507074 | 0.0135797 | 0.834995 |         0.368244  |           0.0029524  |     4029 |
| native_abnormal | lightgbm_abnormal_s2 | lightgbm_abnormal   | 0.0500089 | 0.0434291 |        0.518491 | 0.0355463 | 0.851308 |         0.499098  |           0.00332717 |     4029 |
| native_abnormal | lightgbm_abnormal_s3 | lightgbm_abnormal   | 0.055011  | 0.0527002 |        0.512038 | 0.0233616 | 0.891733 |         0.20296   |           0.00253987 |     4029 |
| native_abnormal | xgboost_abnormal_s1  | xgboost_abnormal_s1 | 0.0588722 | 0.0469919 |        0.511045 | 0.0215776 | 0.566855 |        -0.0808003 |           0.00177595 |     4029 |
| native_abnormal | xgboost_abnormal_s2  | xgboost_abnormal_s2 | 0.0709924 | 0.0611342 |        0.512782 | 0.0244641 | 1.25538  |         1.66823   |           0.00600568 |     4029 |
| native_abnormal | xgboost_abnormal_s3  | xgboost_abnormal_s3 | 0.0890027 | 0.0774176 |        0.521966 | 0.0426041 | 2.3757   |         2.45804   |           0.00887358 |     4029 |
| raw_return      | elm_ma_original      | elm_ma_original     | 0.0516874 | 0.0531507 |        0.535732 | 0.0649073 | 3.92712  |         1.46709   |           0.00602881 |     4029 |
| raw_return      | elm_ma_local_causal  | elm_ma_local_causal | 0.0364863 | 0.0359367 |        0.533733 | 0.0599553 | 3.77708  |         0.297294  |           0.00273088 |     4029 |
| raw_return      | lightgbm_abnormal_s1 | lightgbm_abnormal   | 0.0460372 | 0.0480002 |        0.506997 | 0.0149117 | 1.48638  |         0.319913  |           0.00277873 |     4029 |
| raw_return      | lightgbm_abnormal_s2 | lightgbm_abnormal   | 0.0500089 | 0.0434291 |        0.518741 | 0.0400173 | 0.797306 |         0.45209   |           0.00313145 |     4029 |
| raw_return      | lightgbm_abnormal_s3 | lightgbm_abnormal   | 0.055011  | 0.0527002 |        0.513743 | 0.0286548 | 0.881126 |         0.155968  |           0.00239047 |     4029 |
| raw_return      | xgboost_abnormal_s1  | xgboost_abnormal_s1 | 0.0588722 | 0.0469919 |        0.525987 | 0.0528488 | 1.03597  |        -0.12588   |           0.00167148 |     4029 |
| raw_return      | xgboost_abnormal_s2  | xgboost_abnormal_s2 | 0.0709924 | 0.0611342 |        0.509245 | 0.0203746 | 0.738285 |         1.61617   |           0.00565241 |     4029 |
| raw_return      | xgboost_abnormal_s3  | xgboost_abnormal_s3 | 0.0890027 | 0.0774176 |        0.528736 | 0.0599223 | 1.46137  |         2.41334   |           0.0083516  |     4029 |