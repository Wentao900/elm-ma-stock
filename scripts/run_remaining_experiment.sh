#!/usr/bin/env bash
set -euo pipefail

# README-aligned experiment runner with timestamped run isolation.
# Default dataset is CSI300 because the broad-cover experiment should cover a large stock universe.

DATASET="csi300"          # csi300 | small
MODE="smoke"             # smoke | full
START_FROM="post_llm"     # all | prepare | fetch | llm | post_llm
RUN_ID=""
SKIP_DATA="0"
SKIP_LLM="1"
SKIP_NUMERIC="0"
SKIP_BACKTEST="0"
SKIP_PORTFOLIO="0"
SKIP_TABLES="0"
FAST_LLM="0"
WORKERS="16"
BATCH_SIZE="2000"
MAX_ROWS=""
MAX_SYMBOLS=""
HORIZON="5"
HORIZONS="1,3,5,10"
LIMIT="100"
OUTPUT_SUFFIX="method_smoke"
CHUNK_SIZE="0"
RESUME="0"
SKIP_EXISTING="0"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_remaining_experiment.sh [options]

Default:
  Broad CSI300 smoke run with a timestamped isolated output directory:
    outputs/runs/<run_id>/

Recommended commands:
  # Verify current method on broad CSI300 data, 100 samples only
  bash scripts/run_remaining_experiment.sh

  # Full CSI300 post-LLM experiment over horizons 1,3,5,10
  bash scripts/run_remaining_experiment.sh --full

  # Include data preparation and LLM structuring from the beginning
  bash scripts/run_remaining_experiment.sh --full --start-from all --run-llm

  # Small default-universe smoke run
  bash scripts/run_remaining_experiment.sh --dataset small

Options:
  --run-id ID                 use a fixed run id instead of timestamp
  --dataset csi300|small       default csi300; csi300 is the broad-cover dataset
  --smoke                      run one horizon with --limit, default
  --full                       run horizons list, default 1,3,5,10
  --start-from PHASE           all|prepare|fetch|llm|post_llm, default post_llm
  --skip-data                  skip prepare/fetch even if start-from includes them
  --run-llm                    run LLM structuring phase
  --skip-llm                   skip LLM structuring phase, default
  --fast-llm                   use CSI300 fast LLM config when running LLM
  --workers N                  LLM workers, default 16
  --batch-size N               LLM batch size, default 2000
  --max-rows N                 cap LLM rows for debug
  --max-symbols N              cap CSI300 news fetch symbols for debug
  --horizon N                  smoke horizon, default 5
  --horizons LIST              full horizons, default 1,3,5,10
  --limit N                    smoke limit, default 100
  --output-suffix NAME         smoke output suffix, default method_smoke
  --chunk-size N               multi-agent chunk size, default 0
  --resume                     enable resume within this run directory
  --skip-existing              skip existing artifacts within this run directory
  --skip-numeric               skip numeric baseline training
  --skip-backtest              skip simple backtest
  --skip-portfolio             skip portfolio backtest
  --skip-tables                skip paper table generation
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-id) RUN_ID="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --smoke) MODE="smoke"; shift ;;
    --full) MODE="full"; shift ;;
    --start-from) START_FROM="$2"; shift 2 ;;
    --skip-data) SKIP_DATA="1"; shift ;;
    --run-llm) SKIP_LLM="0"; shift ;;
    --skip-llm) SKIP_LLM="1"; shift ;;
    --fast-llm) FAST_LLM="1"; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --max-rows) MAX_ROWS="$2"; shift 2 ;;
    --max-symbols) MAX_SYMBOLS="$2"; shift 2 ;;
    --horizon) HORIZON="$2"; shift 2 ;;
    --horizons) HORIZONS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --output-suffix) OUTPUT_SUFFIX="$2"; shift 2 ;;
    --chunk-size) CHUNK_SIZE="$2"; shift 2 ;;
    --resume) RESUME="1"; shift ;;
    --skip-existing) SKIP_EXISTING="1"; shift ;;
    --skip-numeric) SKIP_NUMERIC="1"; shift ;;
    --skip-backtest) SKIP_BACKTEST="1"; shift ;;
    --skip-portfolio) SKIP_PORTFOLIO="1"; shift ;;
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
RUN_MODEL_DIR="${RUN_ROOT}/models"
RUN_PRED_DIR="${RUN_ROOT}/predictions"
RUN_AGENT_LOG_DIR="${RUN_ROOT}/agent_logs"
RUN_METRICS_DIR="${RUN_ROOT}/metrics"
RUN_TABLE_DIR="${RUN_ROOT}/tables"
RUN_BACKTEST_DIR="${RUN_ROOT}/backtest"
RUN_CACHE_DIR="${RUN_ROOT}/cache"
RUN_DATA_DIR="${RUN_ROOT}/data"
mkdir -p "${RUN_CONFIG_DIR}" "${RUN_MODEL_DIR}" "${RUN_PRED_DIR}" "${RUN_AGENT_LOG_DIR}" \
  "${RUN_METRICS_DIR}" "${RUN_TABLE_DIR}" "${RUN_BACKTEST_DIR}" "${RUN_CACHE_DIR}" "${RUN_DATA_DIR}"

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
  BASE_EVENT_TABLE="data/processed/csi300/event_table_llm.parquet"
  BASE_NEWS_RAW="data/raw/news_csi300/news_raw.parquet"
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
  BASE_EVENT_TABLE="data/processed/event_table_llm.parquet"
  BASE_NEWS_RAW="data/raw/news/news_raw.parquet"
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
EVENT_TABLE="${RUN_DATA_DIR}/event_table_llm.parquet"
EVENT_RAW="${RUN_DATA_DIR}/event_table_llm_raw.parquet"
MEMORY_BANK="${RUN_DATA_DIR}/memory_bank.parquet"
EMBEDDINGS_OUT="${RUN_DATA_DIR}/event_embeddings.parquet"
EMBEDDER_OUT="${RUN_MODEL_DIR}/event_embedder.joblib"
LAG_MODEL_OUT="${RUN_MODEL_DIR}/lag_classifier.joblib"
LAG_METRICS_OUT="${RUN_METRICS_DIR}/lag_classifier_train.json"
NEWS_RAW="${BASE_NEWS_RAW}"
PRICE_FEATURES="${BASE_PRICE_FEATURES}"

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

run_root = '${RUN_ROOT}'
run_cache = '${RUN_CACHE_DIR}'
run_model = '${RUN_MODEL_DIR}'
run_pred = '${RUN_PRED_DIR}'
run_logs = '${RUN_AGENT_LOG_DIR}'
run_metrics = '${RUN_METRICS_DIR}'
run_backtest = '${RUN_BACKTEST_DIR}'
run_tables = '${RUN_TABLE_DIR}'
run_data = '${RUN_DATA_DIR}'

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
for key in ('numerical',):
    if key in agent.get('agents', {}):
        agent['agents'][key]['model_path'] = f'{run_model}/lightgbm_h5_s1.joblib'
coord = agent.get('agents', {}).get('coordinator', {})
cal = coord.get('calibration')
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
PY

if [[ ! -f "${EVENT_TABLE}" ]]; then
  if [[ -f "${BASE_EVENT_TABLE}" && "${START_FROM}" == "post_llm" ]]; then
    cp "${BASE_EVENT_TABLE}" "${EVENT_TABLE}"
  fi
fi

echo "[ELM-MA] run_id=${RUN_ID}"
echo "[ELM-MA] run_root=${RUN_ROOT}"
echo "[ELM-MA] dataset=${DATASET} mode=${MODE} start_from=${START_FROM}"
echo "[ELM-MA] generated configs under ${RUN_CONFIG_DIR}"

run_prepare=false
run_fetch=false
run_llm=false
case "${START_FROM}" in
  all) run_prepare=true; run_fetch=true; run_llm=true ;;
  prepare) run_prepare=true; run_fetch=true; run_llm=true ;;
  fetch) run_fetch=true; run_llm=true ;;
  llm) run_llm=true ;;
  post_llm) ;;
  *) echo "Invalid --start-from: ${START_FROM}" >&2; exit 2 ;;
esac

if [[ "${SKIP_DATA}" == "1" ]]; then
  run_prepare=false
  run_fetch=false
fi
if [[ "${SKIP_LLM}" == "1" ]]; then
  run_llm=false
fi

if [[ "${run_prepare}" == true ]]; then
  echo "[phase] Preparing price data"
  python scripts/00_prepare_data.py --config "${DATA_CONFIG}"
fi

if [[ "${run_fetch}" == true ]]; then
  echo "[phase] Fetching news / announcements"
  if [[ "${DATASET}" == "csi300" ]]; then
    fetch_cmd=(python scripts/00f_fetch_csi300_news.py --config "${NEWS_CONFIG}")
    if [[ -n "${MAX_SYMBOLS}" ]]; then
      fetch_cmd+=(--max_symbols "${MAX_SYMBOLS}")
    fi
    "${fetch_cmd[@]}"
  else
    python scripts/00b_fetch_news.py --config "${NEWS_CONFIG}" --universe "${UNIVERSE_CONFIG}"
  fi
fi

if [[ "${run_llm}" == true ]]; then
  echo "[phase] Structuring events with LLM"
  selected_llm_config="${LLM_CONFIG}"
  if [[ "${FAST_LLM}" == "1" ]]; then
    selected_llm_config="${LLM_FAST_CONFIG}"
  fi
  llm_cmd=(python scripts/01_llm_structure_events.py --input "${NEWS_RAW}" --output "${EVENT_TABLE}" --config "${selected_llm_config}" --resume --hybrid-rules)
  llm_cmd+=(--cache "${RUN_CACHE_DIR}/llm_event_structured.jsonl")
  if [[ -n "${WORKERS}" ]]; then llm_cmd+=(--workers "${WORKERS}"); fi
  if [[ -n "${BATCH_SIZE}" ]]; then llm_cmd+=(--batch-size "${BATCH_SIZE}"); fi
  if [[ -n "${MAX_ROWS}" ]]; then llm_cmd+=(--max_rows "${MAX_ROWS}"); fi
  "${llm_cmd[@]}"
fi

if [[ ! -f "${EVENT_TABLE}" ]]; then
  echo "ERROR: missing event table ${EVENT_TABLE}. Run with --start-from llm --run-llm or prepare it first." >&2
  exit 2
fi

if [[ "${SKIP_NUMERIC}" != "1" ]]; then
  echo "[phase] Training numeric baselines"
  numeric_cmd=(python scripts/02_train_numeric_baselines.py --config "${MODEL_CONFIG}" --data_config "${DATA_CONFIG}")
  if [[ "${MODE}" == "full" ]]; then
    numeric_cmd+=(--horizons "${HORIZONS}")
  else
    numeric_cmd+=(--horizons "${HORIZON}")
  fi
  if [[ "${SKIP_EXISTING}" == "1" ]]; then numeric_cmd+=(--skip-existing); fi
  "${numeric_cmd[@]}"
fi

echo "[phase] Calibrating structured events"
python scripts/01b_calibrate_events.py --input "${EVENT_TABLE}" --output "${EVENT_TABLE}" --backup "${EVENT_RAW}" --news "${NEWS_RAW}"

echo "[phase] Building Event-Lag Memory bank"
python scripts/03_build_memory_bank.py --config "${AGENT_CONFIG}" --data_config "${DATA_CONFIG}"

echo "[phase] Building event embeddings"
python scripts/09_build_embeddings.py --config "${EMBED_CONFIG}"

echo "[phase] Training lag classifier"
python scripts/10_train_lag_classifier.py --config "${LAG_CONFIG}"

echo "[phase] Running multi-agent inference"
multi_cmd=(python scripts/05_run_multi_agent.py --config "${AGENT_CONFIG}" --data_config "${DATA_CONFIG}")
if [[ "${MODE}" == "full" ]]; then
  multi_cmd+=(--horizons "${HORIZONS}")
else
  multi_cmd+=(--horizon "${HORIZON}" --limit "${LIMIT}" --output-suffix "${OUTPUT_SUFFIX}")
fi
if [[ "${CHUNK_SIZE}" != "0" ]]; then multi_cmd+=(--chunk-size "${CHUNK_SIZE}"); fi
if [[ "${RESUME}" == "1" ]]; then multi_cmd+=(--resume); fi
if [[ "${SKIP_EXISTING}" == "1" ]]; then multi_cmd+=(--skip-existing); fi
"${multi_cmd[@]}"

if [[ "${SKIP_BACKTEST}" != "1" ]]; then
  echo "[phase] Running signal backtest"
  python scripts/07_run_backtest.py --config "${BACKTEST_CONFIG}" --prediction_dir "${RUN_PRED_DIR}"
fi

if [[ "${SKIP_PORTFOLIO}" != "1" ]]; then
  echo "[phase] Running portfolio backtest"
  portfolio_pred="${RUN_PRED_DIR}/elm_ma_h${HORIZON}.parquet"
  if [[ "${MODE}" == "smoke" ]]; then
    portfolio_pred="${RUN_PRED_DIR}/elm_ma_h${HORIZON}_${OUTPUT_SUFFIX}.parquet"
  fi
  if [[ -f "${portfolio_pred}" ]]; then
    python scripts/14_run_portfolio_backtest.py \
      --config "${BACKTEST_CONFIG}" \
      --universe "${UNIVERSE_CONFIG}" \
      --prediction "${portfolio_pred}" \
      --mode long_short \
      --allow-unknown-sector
    if [[ -d outputs/metrics ]]; then
      find outputs/metrics -maxdepth 1 -type f -newer "${RUN_CONFIG_DIR}/agent.yaml" -exec cp {} "${RUN_METRICS_DIR}/" \; || true
    fi
  else
    echo "[warn] skip portfolio backtest: missing ${portfolio_pred}"
  fi
fi

if [[ "${SKIP_TABLES}" != "1" ]]; then
  echo "[phase] Generating paper tables from this run metrics only"
  python scripts/08_make_tables.py --metrics_dir "${RUN_METRICS_DIR}" --output_dir "${RUN_TABLE_DIR}" --latex
fi

echo "[ELM-MA] experiment complete."
echo "[ELM-MA] isolated outputs: ${RUN_ROOT}"
