#!/usr/bin/env bash
set -euo pipefail

DATASET="csi300"
MODE="full"                     # smoke | full
START_FROM="post_llm"           # all | prepare | fetch | llm | post_llm
RUN_ID=""
RUN_LLM="0"
FAST_LLM="0"
WORKERS="16"
BATCH_SIZE="2000"
MAX_ROWS=""
MAX_SYMBOLS=""
HORIZON="5"
HORIZONS="1,3,5,10"
SEEDS="1"
LIMIT="200"
OUTPUT_SUFFIX="smoke"
CHUNK_SIZE="0"
RESUME="0"
SKIP_EXISTING="0"
RUN_ABLATION="1"
RUN_ROLLING="0"
RUN_PORTFOLIO="1"
SKIP_NUMERIC="0"
SKIP_EMBEDDING="0"
SKIP_LAG="0"
SKIP_BACKTEST="0"
SKIP_BENCHMARK="0"
SKIP_TABLES="0"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_full_experiment.sh [options]

Recommended:
  # Full post-LLM CSI300 experiment using existing structured events
  bash scripts/run_full_experiment.sh --full

  # Quick smoke run on CSI300, h=5, 200 samples
  bash scripts/run_full_experiment.sh --smoke --limit 200

  # Start from raw data + LLM structuring
  bash scripts/run_full_experiment.sh --full --start-from all --run-llm

Options:
  --run-id ID                 fixed run id, default timestamped
  --dataset csi300|small      default csi300
  --smoke                     h=HORIZON with LIMIT and output suffix
  --full                      horizons list, default 1,3,5,10
  --start-from PHASE          all|prepare|fetch|llm|post_llm, default post_llm
  --run-llm                   run LLM structuring
  --fast-llm                  use fast LLM config where available
  --workers N                 LLM workers, default 16
  --batch-size N              LLM batch size, default 2000
  --max-rows N                cap LLM structuring rows
  --max-symbols N             cap CSI300 news symbols for debug
  --horizon N                 smoke horizon, default 5
  --horizons LIST             full horizons, comma-separated, default 1,3,5,10
  --seeds LIST                ablation/baseline seeds, comma-separated, default 1
  --limit N                   smoke multi-agent sample cap, default 200
  --output-suffix NAME        smoke suffix, default smoke
  --chunk-size N              multi-agent chunk size, default 0
  --resume                    resume chunked multi-agent outputs
  --skip-existing             skip existing model/prediction artifacts where supported
  --skip-numeric              skip numeric baselines
  --skip-embedding            skip event embeddings
  --skip-lag                  skip lag classifier
  --skip-ablation             skip core ablations
  --run-rolling               run rolling benchmark
  --skip-portfolio            skip portfolio backtest
  --skip-backtest             skip signal backtest
  --skip-benchmark            skip mini benchmark
  --skip-tables               skip table generation
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-id) RUN_ID="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --smoke) MODE="smoke"; shift ;;
    --full) MODE="full"; shift ;;
    --start-from) START_FROM="$2"; shift 2 ;;
    --run-llm) RUN_LLM="1"; shift ;;
    --fast-llm) FAST_LLM="1"; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --max-rows) MAX_ROWS="$2"; shift 2 ;;
    --max-symbols) MAX_SYMBOLS="$2"; shift 2 ;;
    --horizon) HORIZON="$2"; shift 2 ;;
    --horizons) HORIZONS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --output-suffix) OUTPUT_SUFFIX="$2"; shift 2 ;;
    --chunk-size) CHUNK_SIZE="$2"; shift 2 ;;
    --resume) RESUME="1"; shift ;;
    --skip-existing) SKIP_EXISTING="1"; shift ;;
    --skip-numeric) SKIP_NUMERIC="1"; shift ;;
    --skip-embedding) SKIP_EMBEDDING="1"; shift ;;
    --skip-lag) SKIP_LAG="1"; shift ;;
    --skip-ablation) RUN_ABLATION="0"; shift ;;
    --run-rolling) RUN_ROLLING="1"; shift ;;
    --skip-portfolio) RUN_PORTFOLIO="0"; shift ;;
    --skip-backtest) SKIP_BACKTEST="1"; shift ;;
    --skip-benchmark) SKIP_BENCHMARK="1"; shift ;;
    --skip-tables) SKIP_TABLES="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${RUN_ID}" ]]; then
  RUN_ID="${DATASET}_${MODE}_$(date +%Y%m%d_%H%M%S)"
fi

RUN_ROOT="outputs/runs/${RUN_ID}"
RUN_CONFIG_DIR="${RUN_ROOT}/configs"
RUN_DATA_DIR="${RUN_ROOT}/data"
RUN_MODEL_DIR="${RUN_ROOT}/models"
RUN_PRED_DIR="${RUN_ROOT}/predictions"
RUN_LOG_DIR="${RUN_ROOT}/agent_logs"
RUN_METRICS_DIR="${RUN_ROOT}/metrics"
RUN_TABLE_DIR="${RUN_ROOT}/tables"
RUN_BACKTEST_DIR="${RUN_ROOT}/backtest"
RUN_CACHE_DIR="${RUN_ROOT}/cache"
mkdir -p "${RUN_CONFIG_DIR}" "${RUN_DATA_DIR}" "${RUN_MODEL_DIR}" "${RUN_PRED_DIR}" \
  "${RUN_LOG_DIR}" "${RUN_METRICS_DIR}" "${RUN_TABLE_DIR}" "${RUN_BACKTEST_DIR}" "${RUN_CACHE_DIR}"

if [[ "${DATASET}" == "csi300" ]]; then
  BASE_DATA_CONFIG="configs/data_csi300.yaml"
  BASE_NEWS_CONFIG="configs/news_csi300.yaml"
  BASE_LLM_CONFIG="configs/llm_csi300.yaml"
  BASE_LLM_FAST_CONFIG="configs/llm_csi300_fast.yaml"
  BASE_MODEL_CONFIG="configs/model_csi300.yaml"
  BASE_AGENT_CONFIG="configs/agent_csi300.yaml"
  BASE_EMBED_CONFIG="configs/embedding_csi300.yaml"
  BASE_LAG_CONFIG="configs/lag_csi300.yaml"
  UNIVERSE_CONFIG="configs/universe_csi300.yaml"
  BASE_NEWS_RAW="data/raw/news_csi300/news_raw.parquet"
  BASE_EVENT_TABLE="data/processed/csi300/event_table_llm.parquet"
  BASE_PRICE_FEATURES="data/processed/price_features_csi300.parquet"
else
  BASE_DATA_CONFIG="configs/data.yaml"
  BASE_NEWS_CONFIG="configs/news.yaml"
  BASE_LLM_CONFIG="configs/llm.yaml"
  BASE_LLM_FAST_CONFIG="configs/llm.yaml"
  BASE_MODEL_CONFIG="configs/model.yaml"
  BASE_AGENT_CONFIG="configs/agent.yaml"
  BASE_EMBED_CONFIG="configs/embedding.yaml"
  BASE_LAG_CONFIG="configs/lag.yaml"
  UNIVERSE_CONFIG="configs/universe.yaml"
  BASE_NEWS_RAW="data/raw/news/news_raw.parquet"
  BASE_EVENT_TABLE="data/processed/event_table_llm.parquet"
  BASE_PRICE_FEATURES="data/processed/price_features.parquet"
fi

DATA_CONFIG="${RUN_CONFIG_DIR}/data.yaml"
NEWS_CONFIG="${RUN_CONFIG_DIR}/news.yaml"
LLM_CONFIG="${RUN_CONFIG_DIR}/llm.yaml"
LLM_FAST_CONFIG="${RUN_CONFIG_DIR}/llm_fast.yaml"
MODEL_CONFIG="${RUN_CONFIG_DIR}/model.yaml"
AGENT_CONFIG="${RUN_CONFIG_DIR}/agent.yaml"
EMBED_CONFIG="${RUN_CONFIG_DIR}/embedding.yaml"
LAG_CONFIG="${RUN_CONFIG_DIR}/lag.yaml"
BACKTEST_CONFIG="${RUN_CONFIG_DIR}/backtest.yaml"
ABLATION_CONFIG="${RUN_CONFIG_DIR}/ablation.yaml"
BENCHMARK_CONFIG="${RUN_CONFIG_DIR}/benchmark.yaml"
EVENT_TABLE="${RUN_DATA_DIR}/event_table_llm.parquet"
EVENT_RAW="${RUN_DATA_DIR}/event_table_llm_raw.parquet"
MEMORY_BANK="${RUN_DATA_DIR}/memory_bank.parquet"
EMBEDDINGS_OUT="${RUN_DATA_DIR}/event_embeddings.parquet"
EMBEDDER_OUT="${RUN_MODEL_DIR}/event_embedder.joblib"
LAG_MODEL_OUT="${RUN_MODEL_DIR}/lag_classifier.joblib"
LAG_METRICS_OUT="${RUN_METRICS_DIR}/lag_classifier_train.json"
PRICE_FEATURES="${BASE_PRICE_FEATURES}"
NEWS_RAW="${BASE_NEWS_RAW}"

python - <<PY
from pathlib import Path
import yaml

def load(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def save(obj, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)

run_pred = '${RUN_PRED_DIR}'
run_logs = '${RUN_LOG_DIR}'
run_metrics = '${RUN_METRICS_DIR}'
run_backtest = '${RUN_BACKTEST_DIR}'
run_cache = '${RUN_CACHE_DIR}'
run_model = '${RUN_MODEL_DIR}'

data = load('${BASE_DATA_CONFIG}')
data.setdefault('paths', {})['price_features'] = '${PRICE_FEATURES}'
save(data, '${DATA_CONFIG}')

news = load('${BASE_NEWS_CONFIG}')
save(news, '${NEWS_CONFIG}')

llm = load('${BASE_LLM_CONFIG}')
llm['cache_path'] = f'{run_cache}/llm_event_structured.jsonl'
llm['error_log'] = f'{run_cache}/llm_errors.jsonl'
save(llm, '${LLM_CONFIG}')

llm_fast = load('${BASE_LLM_FAST_CONFIG}')
llm_fast['cache_path'] = f'{run_cache}/llm_event_structured_fast.jsonl'
llm_fast['error_log'] = f'{run_cache}/llm_errors_fast.jsonl'
save(llm_fast, '${LLM_FAST_CONFIG}')

model = load('${BASE_MODEL_CONFIG}')
model.setdefault('paths', {})['model_dir'] = run_model
model.setdefault('paths', {})['predictions'] = f'{run_pred}/baselines'
save(model, '${MODEL_CONFIG}')

agent = load('${BASE_AGENT_CONFIG}')
agent.setdefault('paths', {})['event_table'] = '${EVENT_TABLE}'
agent.setdefault('paths', {})['memory_bank'] = '${MEMORY_BANK}'
agent.setdefault('paths', {})['predictions'] = run_pred
agent.setdefault('paths', {})['agent_logs'] = run_logs
agent.setdefault('paths', {})['event_embeddings'] = '${EMBEDDINGS_OUT}'
agent.setdefault('paths', {})['event_embedder'] = '${EMBEDDER_OUT}'
agent.setdefault('paths', {})['lag_classifier'] = '${LAG_MODEL_OUT}'
if 'numerical' in agent.get('agents', {}):
    agent['agents']['numerical']['model_path'] = f'{run_model}/lightgbm_h5_s1.joblib'
cal = agent.get('agents', {}).get('coordinator', {}).get('calibration')
if isinstance(cal, dict):
    cal['model_path'] = f'{run_model}/coordinator_calibrator_h{{horizon}}.joblib'
save(agent, '${AGENT_CONFIG}')

emb = load('${BASE_EMBED_CONFIG}')
emb.setdefault('paths', {})['event_table'] = '${EVENT_TABLE}'
emb.setdefault('paths', {})['embeddings_out'] = '${EMBEDDINGS_OUT}'
emb.setdefault('paths', {})['embedder_out'] = '${EMBEDDER_OUT}'
emb.setdefault('paths', {})['cache'] = f'{run_cache}/embedding_cache.parquet'
save(emb, '${EMBED_CONFIG}')

lag = load('${BASE_LAG_CONFIG}')
lag.setdefault('paths', {})['memory_bank'] = '${MEMORY_BANK}'
lag.setdefault('paths', {})['model_out'] = '${LAG_MODEL_OUT}'
lag.setdefault('paths', {})['metrics_out'] = '${LAG_METRICS_OUT}'
save(lag, '${LAG_CONFIG}')

bt = load('configs/backtest.yaml')
bt.setdefault('paths', {})['predictions'] = run_pred
bt.setdefault('paths', {})['backtest'] = run_backtest
bt.setdefault('paths', {})['metrics'] = run_metrics
save(bt, '${BACKTEST_CONFIG}')

ab = load('configs/ablation.yaml')
save(ab, '${ABLATION_CONFIG}')

bench = load('configs/benchmark.yaml')
bench['prediction_sets'] = [
    {'label': 'elm_ma', 'pattern': f'{run_pred}/elm_ma_h{{h}}.parquet', 'model': 'elm_ma', 'seeds': [1]},
    {'label': 'lightgbm', 'pattern': f'{run_pred}/baselines/lightgbm_h{{h}}_s{{seed}}.parquet', 'model': 'lightgbm', 'seeds': [1, 2, 3]},
    {'label': 'xgboost', 'pattern': f'{run_pred}/baselines/xgboost_h{{h}}_s{{seed}}.parquet', 'model': 'xgboost', 'seeds': [1, 2, 3]},
    {'label': 'ablation', 'pattern': f'{run_pred}/ablation/{{variant}}/elm_ma_h{{h}}.parquet', 'model': '{variant}', 'seeds': [1]},
]
bench.setdefault('paths', {})['price_features'] = '${PRICE_FEATURES}'
bench['paths']['universe_config'] = '${UNIVERSE_CONFIG}'
bench['paths']['metrics_out'] = f'{run_metrics}/mini_benchmark.json'
bench['paths']['summary_csv'] = f'{run_metrics}/mini_benchmark_summary.csv'
bench['paths']['regime_csv'] = f'{run_metrics}/mini_benchmark_regime.csv'
bench['paths']['ablation_csv'] = f'{run_metrics}/mini_benchmark_ablation.csv'
bench['paths']['decile_csv'] = f'{run_metrics}/mini_benchmark_decile.csv'
save(bench, '${BENCHMARK_CONFIG}')
PY

phase_prepare=false
phase_fetch=false
phase_llm=false
case "${START_FROM}" in
  all|prepare) phase_prepare=true; phase_fetch=true; phase_llm=true ;;
  fetch) phase_fetch=true; phase_llm=true ;;
  llm) phase_llm=true ;;
  post_llm) ;;
  *) echo "Invalid --start-from: ${START_FROM}" >&2; exit 2 ;;
esac
if [[ "${RUN_LLM}" == "0" ]]; then phase_llm=false; fi

echo "[ELM-MA] run_id=${RUN_ID}"
echo "[ELM-MA] run_root=${RUN_ROOT}"
echo "[ELM-MA] dataset=${DATASET} mode=${MODE}"

if [[ "${phase_prepare}" == true ]]; then
  echo "[phase] prepare price data"
  python scripts/00_prepare_data.py --config "${DATA_CONFIG}"
fi

if [[ "${phase_fetch}" == true ]]; then
  echo "[phase] fetch news"
  if [[ "${DATASET}" == "csi300" ]]; then
    cmd=(python scripts/00f_fetch_csi300_news.py --config "${NEWS_CONFIG}")
    if [[ -n "${MAX_SYMBOLS}" ]]; then cmd+=(--max_symbols "${MAX_SYMBOLS}"); fi
    "${cmd[@]}"
  else
    python scripts/00b_fetch_news.py --config "${NEWS_CONFIG}" --universe "${UNIVERSE_CONFIG}"
  fi
fi

if [[ "${phase_llm}" == true ]]; then
  echo "[phase] LLM event structuring"
  selected_llm="${LLM_CONFIG}"
  if [[ "${FAST_LLM}" == "1" ]]; then selected_llm="${LLM_FAST_CONFIG}"; fi
  cmd=(python scripts/01_llm_structure_events.py --input "${NEWS_RAW}" --output "${EVENT_TABLE}" --config "${selected_llm}" --cache "${RUN_CACHE_DIR}/llm_event_structured.jsonl" --resume --hybrid-rules --workers "${WORKERS}" --batch-size "${BATCH_SIZE}")
  if [[ -n "${MAX_ROWS}" ]]; then cmd+=(--max_rows "${MAX_ROWS}"); fi
  "${cmd[@]}"
elif [[ ! -f "${EVENT_TABLE}" && -f "${BASE_EVENT_TABLE}" ]]; then
  echo "[phase] copy existing structured events"
  cp "${BASE_EVENT_TABLE}" "${EVENT_TABLE}"
fi

if [[ ! -f "${EVENT_TABLE}" ]]; then
  echo "ERROR: missing event table ${EVENT_TABLE}; use --run-llm or prepare ${BASE_EVENT_TABLE}" >&2
  exit 2
fi

if [[ "${SKIP_NUMERIC}" != "1" ]]; then
  echo "[phase] train numeric baselines"
  cmd=(python scripts/02_train_numeric_baselines.py --config "${MODEL_CONFIG}" --data_config "${DATA_CONFIG}" --seeds "${SEEDS}")
  if [[ "${MODE}" == "full" ]]; then cmd+=(--horizons "${HORIZONS}"); else cmd+=(--horizons "${HORIZON}"); fi
  if [[ "${SKIP_EXISTING}" == "1" ]]; then cmd+=(--skip-existing); fi
  "${cmd[@]}"
fi

echo "[phase] calibrate structured events"
python scripts/01b_calibrate_events.py --input "${EVENT_TABLE}" --output "${EVENT_TABLE}" --backup "${EVENT_RAW}" --news "${NEWS_RAW}"

echo "[phase] build memory bank"
python scripts/03_build_memory_bank.py --config "${AGENT_CONFIG}" --data_config "${DATA_CONFIG}"

if [[ "${SKIP_EMBEDDING}" != "1" ]]; then
  echo "[phase] build event embeddings"
  python scripts/09_build_embeddings.py --config "${EMBED_CONFIG}"
fi

if [[ "${SKIP_LAG}" != "1" ]]; then
  echo "[phase] train lag classifier"
  python scripts/10_train_lag_classifier.py --config "${LAG_CONFIG}"
fi

echo "[phase] run core multi-agent"
cmd=(python scripts/05_run_multi_agent.py --config "${AGENT_CONFIG}" --data_config "${DATA_CONFIG}")
if [[ "${MODE}" == "full" ]]; then cmd+=(--horizons "${HORIZONS}"); else cmd+=(--horizon "${HORIZON}" --limit "${LIMIT}" --output-suffix "${OUTPUT_SUFFIX}"); fi
if [[ "${CHUNK_SIZE}" != "0" ]]; then cmd+=(--chunk-size "${CHUNK_SIZE}"); fi
if [[ "${RESUME}" == "1" ]]; then cmd+=(--resume); fi
if [[ "${SKIP_EXISTING}" == "1" ]]; then cmd+=(--skip-existing); fi
"${cmd[@]}"

if [[ "${RUN_ABLATION}" == "1" ]]; then
  echo "[phase] run core ablations"
  cmd=(python scripts/06_run_ablation.py --config "${ABLATION_CONFIG}" --agent_config "${AGENT_CONFIG}" --data_config "${DATA_CONFIG}" --predictions_dir "${RUN_PRED_DIR}/ablation" --agent_logs_dir "${RUN_LOG_DIR}/ablation" --seeds "${SEEDS}")
  if [[ "${MODE}" == "full" ]]; then cmd+=(--horizons "${HORIZON}"); else cmd+=(--horizons "${HORIZON}"); fi
  "${cmd[@]}"
fi

if [[ "${SKIP_BACKTEST}" != "1" ]]; then
  echo "[phase] signal backtest"
  python scripts/07_run_backtest.py --config "${BACKTEST_CONFIG}" --prediction_dir "${RUN_PRED_DIR}"
fi

if [[ "${RUN_PORTFOLIO}" == "1" ]]; then
  echo "[phase] portfolio backtest"
  pred="${RUN_PRED_DIR}/elm_ma_h${HORIZON}.parquet"
  if [[ "${MODE}" == "smoke" ]]; then pred="${RUN_PRED_DIR}/elm_ma_h${HORIZON}_${OUTPUT_SUFFIX}.parquet"; fi
  if [[ -f "${pred}" ]]; then
    python scripts/14_run_portfolio_backtest.py --config "${BACKTEST_CONFIG}" --universe "${UNIVERSE_CONFIG}" --prediction "${pred}" --name "portfolio_${RUN_ID}_h${HORIZON}" --mode long_short --allow-unknown-sector
    find outputs/metrics -maxdepth 1 -type f -name "portfolio_${RUN_ID}_h${HORIZON}*" -exec cp {} "${RUN_METRICS_DIR}/" \; || true
  else
    echo "[warn] missing portfolio prediction ${pred}"
  fi
fi

if [[ "${SKIP_BENCHMARK}" != "1" ]]; then
  echo "[phase] mini benchmark"
  python scripts/16_run_mini_benchmark.py --config "${BENCHMARK_CONFIG}" --backtest_config "${BACKTEST_CONFIG}" --horizon "${HORIZON}"
fi

if [[ "${RUN_ROLLING}" == "1" ]]; then
  echo "[phase] rolling benchmark"
  python scripts/17_run_rolling_benchmark.py --benchmark_config "${BENCHMARK_CONFIG}" --universe_config configs/benchmark_universe.yaml --backtest_config "${BACKTEST_CONFIG}"
  find outputs/metrics -maxdepth 1 -type f -name "rolling_benchmark*.json" -exec cp {} "${RUN_METRICS_DIR}/" \; || true
fi

if [[ "${SKIP_TABLES}" != "1" ]]; then
  echo "[phase] paper tables"
  python scripts/08_make_tables.py --metrics_dir "${RUN_METRICS_DIR}" --output_dir "${RUN_TABLE_DIR}" --latex
fi

echo "[ELM-MA] complete: ${RUN_ROOT}"
echo "[ELM-MA] configs:  ${RUN_CONFIG_DIR}"
echo "[ELM-MA] metrics:  ${RUN_METRICS_DIR}"
echo "[ELM-MA] tables:   ${RUN_TABLE_DIR}"
