"""Logging setup helpers.

This module prepares a timestamped log filename and ensures the
`logs/` directory exists under the current working directory. It
exposes `LOG_FILE` and `LOG_FILE_PATH` for other modules to use when
configuring Python's `logging` module or when writing logs directly.

Note: The original implementation builds `logs_path` including the
filename and then joins the filename again to form `LOG_FILE_PATH`.
That results in a duplicated filename in the path (e.g.
`.../logs/2025-12-25_12-00-00.log/2025-12-25_12-00-00.log`). The
behaviour is preserved here but a future change could set
`LOG_FILE_PATH = logs_path` to avoid duplication.
"""
import logging
import os
from datetime import datetime

# Timestamped filename for the log, e.g. "2025-12-25_12-00-00.log".
LOG_FILE = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"

# Directory to hold log files (under current working directory).
logs_dir = os.path.join(os.getcwd(), "logs")

# Ensure the logs directory exists.
os.makedirs(logs_dir, exist_ok=True)

# Full path to the log file (safe: no duplicated filename in path).
LOG_FILE_PATH = os.path.join(logs_dir, LOG_FILE)

logging.basicConfig(
    filename=LOG_FILE_PATH, 
    format='[%(asctime)s] %(levelname)s - %(message)s',
    level=logging.INFO,
    filemode='a'
)  # Append mode
 