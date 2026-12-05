"""Target verify startup log signatures shared by the launcher and reviewer."""
import re

# POSIX EREs passed via awk -v: use bracket expressions for literal brackets
# so awk cannot consume their backslashes while parsing the variable value.
LOG_PREFIX = r"^([[][^]]+[]] +)?"
WARMUP_MESSAGE = LOG_PREFIX + r"[[]SR CudaGraph[]] Target verify graph warmup"
GEOMETRY_MESSAGE = LOG_PREFIX + r"tree slot-gather graph buffers:"

PY_LOG_PREFIX = r"^(\[[^]]+\] +)?"
CONFIG = re.compile(PY_LOG_PREFIX + r"server_args=ServerArgs[(]")
GRAPH_OPERATION = r"[Gg]raph[. ](update|replay)"
FAILURE = r"(^|[^a-zA-Z0-9_])([Ff]ail(ed|ure)?|[Ee]rror|[Ss]kipp(ed|ing))($|[^a-zA-Z0-9_])"
GRAPH_ERRORS = (r"[Gg]raph missing for warmup|NpuGraphPreparationError|"
                r"[Cc]apture (cuda|npu) graph failed|Scheduler hit an exception|"
                r"Traceback [(]most recent call last[)]|"
                rf"{GRAPH_OPERATION}.*{FAILURE}|{FAILURE}.*{GRAPH_OPERATION}")
WARMUP_LOG = rf"{GEOMETRY_MESSAGE}|{WARMUP_MESSAGE}|{GRAPH_ERRORS}"

WARMUP_ACTIVITY = re.compile(PY_LOG_PREFIX + r"\[SR CudaGraph\] Target verify graph warmup")
ERROR = re.compile(GRAPH_ERRORS)
WARMUP_COMPLETE = re.compile(r"^\[[^]]*\bTP0\] \[SR CudaGraph\] Target verify graph warmup complete\. "
                             r"baked=(\d+) tree=(\d+) elapsed_ms=(\d+(?:\.\d+)?)$")
S_CAP = re.compile(r"^\[[^]]*\bTP([01])\] tree slot-gather graph buffers:.*"
                   r"\bs_cap=(\d+) buckets=(\[[^\]]*\])")


def startup_error(line):
    if CONFIG.match(line):
        return False
    return bool(ERROR.search(line) or (WARMUP_ACTIVITY.match(line) and not WARMUP_COMPLETE.match(line)))
