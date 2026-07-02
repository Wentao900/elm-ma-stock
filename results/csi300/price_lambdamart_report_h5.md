# CSI300 Price LambdaMART Backbone

## Purged walk-forward RankIC
| split               | model                          |   n_rows |   n_days |   model_rankic_mean |   base_rankic_mean |   delta_rankic_mean |    nw_t |       nw_p |   bootstrap_ci_low |   bootstrap_ci_high |      sign_p |     perm_p |      fdr_p |
|:--------------------|:-------------------------------|---------:|---------:|--------------------:|-------------------:|--------------------:|--------:|-----------:|-------------------:|--------------------:|------------:|-----------:|-----------:|
| purged_walk_forward | price_lambdamart_alpha158_like |   181147 |      604 |           0.0448322 |                nan |           0.0448322 | 3.15821 | 0.00166674 |          0.0178178 |           0.0788518 | 1.37552e-07 | 0.00199601 | 0.00166674 |

## Frozen 2024 RankIC
| split       | model                          |   n_rows |   n_days |   model_rankic_mean |   base_rankic_mean |   delta_rankic_mean |    nw_t |       nw_p |   bootstrap_ci_low |   bootstrap_ci_high |      sign_p |     perm_p |      fdr_p |
|:------------|:-------------------------------|---------:|---------:|--------------------:|-------------------:|--------------------:|--------:|-----------:|-------------------:|--------------------:|------------:|-----------:|-----------:|
| frozen_2024 | price_lambdamart_alpha158_like |    71042 |      237 |            0.059912 |                nan |            0.059912 | 2.61544 | 0.00948559 |          0.0141344 |            0.106568 | 8.95355e-05 | 0.00199601 | 0.00948559 |

## Portfolio
| model                          |   cost_bps |   n_days |   gross_return |   net_return |     sharpe |   max_drawdown |   hit_rate |
|:-------------------------------|-----------:|---------:|---------------:|-------------:|-----------:|---------------:|-----------:|
| price_lambdamart_alpha158_like |          0 |      604 |        1.81188 |     1.81188  |  1.24839   |       0.579333 |   0.57947  |
| price_lambdamart_alpha158_like |         10 |      604 |        1.81188 |    -0.159453 |  0.0335507 |       0.613751 |   0.541391 |
| price_lambdamart_alpha158_like |         50 |      604 |        1.81188 |    -0.99345  | -4.82582   |       0.994224 |   0.379139 |