import logging
import os

def setup_logger(log_dir, log_filename="training.log"):
    """
    Sets up a logger that writes to both the console and a log file.
    Args:
        log_dir (str): Directory where the log file will be saved.
        log_filename (str): Name of the log file.
    Returns:
        logger (logging.Logger): Configured logger instance.
    """
    os.makedirs(log_dir, exist_ok=True)  # Ensure log directory exists
    log_path = os.path.join(log_dir, log_filename)

    # Create logger
    logger = logging.getLogger("TrainingLogger")
    logger.setLevel(logging.INFO)

    # File handler (saves to file)
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.INFO)

    # Console handler (prints to console)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Formatter for both handlers
    formatter = logging.Formatter("%(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # Add handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
