"""Настройки эксперимента. Изменения для новых серий сохраняются в итоговом JSON."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT_PDFS = ROOT / 'data' / 'pdfs'
HUMAN_GOLD = ROOT / 'data' / 'gold.json'
OUTPUT = ROOT / 'output_bf16'
OLLAMA_URL = 'http://127.0.0.1:11434'

MODELS = {
    'proposer': 'qwen3.5:4b-bf16',
    'critic': 'phi4-mini:3.8b-fp16',
    'referee': 'gemma4:e4b-it-bf16',
}

OPTIONS = {
    'temperature': 0,
    'seed': 42,
    'think': False,
    'num_ctx': 4096,

    'role_num_ctx': {
        'proposer_chunk': 6144,
        'proposer_merge': 6144,
        'proposer_final': 6144,
        'proposer_defense': 6144,
        'critic': 6144,
        'referee': 4096,
    },

    'role_num_predict': {
        'proposer_chunk': 1100,
        'proposer_merge': 1800,
        'proposer_final': 1800,
        'proposer_defense': 2200,
        'critic': 1600,
        'referee': 1700,
    },

    'repeat_recovery_temperature': 0.2,
    'repeat_recovery_penalty': 1.16,
    'repeat_recovery_last_n': 128,

    'debate_context_chars': 3300,
    'global_context_chars': 3100,
    'judge_context_chars': 1800,

    'num_predict': 2048,
    'retry_num_predict': 2600,

    'chunk_chars': 5500,
    'overlap_chars': 350,
    'include_references': False,

    'max_rounds': 3,
    'stop_score': 8,
    'max_candidates_per_chunk': 3,
    'max_problems_per_paper': 7,

    'sample_interval_seconds': 1.0,
    'keep_alive': '5m',
    'reset_between_papers': True,

    'retries': 3,
    'timeout_seconds': 600,
}

REPEATS = 3

# Порог семантического сопоставления с человеческим эталоном.
SIMILARITY_THRESHOLD = 0.70

# Многоязычная модель эмбеддингов.
EMBEDDING_MODEL = 'bge-m3'
EVALUATION_MATCHER = 'semantic'

# Исключённые из экспериментального корпуса публикации.
EXCLUDED_PAPER_IDS = set()