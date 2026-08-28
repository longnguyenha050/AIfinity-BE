# Constant definitions for AIC 2026

DEFAULT_TOP_K_RETRIEVAL = 100
# The preliminary scoring uses Top-1/5/20/50/100. Keep a 100-item pool so
# submission generation can populate every evaluated prefix.
DEFAULT_TOP_K_FUSION = 100
DEFAULT_TOP_K_RERANK = 100
DEFAULT_TOP_K_VLM = 20
DEFAULT_TOP_K_QA = 3

RRF_K_CONSTANT = 60
